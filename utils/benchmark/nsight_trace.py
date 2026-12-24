#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION.
# SPDX-License-Identifier: Apache-2.0
"""Time a Vulkan workload at verified clocks or profile its median PathTracer marker with Nsight Graphics MCP."""

import ctypes
import json
import os
import subprocess
import time
from concurrent.futures import ThreadPoolExecutor, wait
from contextlib import contextmanager
from pathlib import Path

from techniques import RendererMCP, launch_command, measure, parse_args, timing_report, window


@contextmanager
def gpu_clocks():
    """Read-only NVML telemetry. Fail closed if GPU 0 might be the wrong device."""
    lib = ctypes.CDLL("nvml.dll" if os.name == "nt" else "libnvidia-ml.so.1")

    def check(code):
        if code:
            raise RuntimeError(f"NVML clock monitoring failed with status {code}")

    check(lib.nvmlInit_v2())
    try:
        count = ctypes.c_uint()
        check(lib.nvmlDeviceGetCount_v2(ctypes.byref(count)))
        if count.value != 1:
            raise RuntimeError("Fixed-clock measurement requires one visible NVIDIA GPU")
        device = ctypes.c_void_p()
        check(lib.nvmlDeviceGetHandleByIndex_v2(0, ctypes.byref(device)))

        def mhz(domain):
            value = ctypes.c_uint()
            check(lib.nvmlDeviceGetClockInfo(device, domain, ctypes.byref(value)))
            return value.value

        yield lambda: (mhz(0), mhz(2))  # NVML_CLOCK_GRAPHICS, NVML_CLOCK_MEM
    finally:
        lib.nvmlShutdown()


class ClockCheckedRenderer:
    """Check every GPU timing request, including the second window for photon rendering."""

    def __init__(self, client, read_clocks, expected):
        self.client = client
        self.read_clocks = read_clocks
        self.expected = tuple(expected)

    def call(self, name, **kwargs):
        if name != "vk_gltf_measure":
            return self.client.call(name, **kwargs)
        rejected = []
        with ThreadPoolExecutor(max_workers=1) as pool:
            for attempt in range(5):
                samples = [self.read_clocks()]
                request = pool.submit(self.client.call, name, **kwargs)
                while not wait([request], timeout=0.020).done:
                    samples.append(self.read_clocks())
                samples.append(self.read_clocks())
                result = json.loads(request.result())
                if all(s == self.expected for s in samples):
                    result.update(clocks_mhz=self.expected, polls=len(samples), rejected_clocks_mhz=rejected)
                    return json.dumps(result)
                # Memory can still be ramping after pipeline compilation or a mode switch.
                rejected.append(sorted(set(samples)))
                print(f"Discarding {kwargs['timer']} window at {rejected[-1]} MHz", flush=True)
                # On laptops the CPU and GPU can share a power budget. Give the
                # graphics clock time to recover after a shader compilation burst.
                if attempt < 4 and any(s[0] != self.expected[0] for s in samples):
                    time.sleep(2)
        raise RuntimeError(f"Could not maintain {self.expected} MHz for a full timing window")


class Nsight:
    """Nsight Graphics native stdio profile. Each request carries the protocol metadata."""

    def __init__(self, process):
        self.process = process
        self.serial = 0
        self.rpc("server/discover")

    def rpc(self, method, **params):
        self.serial += 1
        params["_meta"] = {
            "io.modelcontextprotocol/protocolVersion": "2026-07-28",
            "io.modelcontextprotocol/clientInfo": {"name": "vk-gltf-benchmark", "version": "1"},
            "io.modelcontextprotocol/clientCapabilities": {},
        }
        request = dict(jsonrpc="2.0", method=method, params=params, id=self.serial)
        print(json.dumps(request), file=self.process.stdin, flush=True)
        for line in self.process.stdout:
            response = json.loads(line)
            if response.get("id") != self.serial:
                continue
            if "error" in response:
                raise RuntimeError(response["error"])
            return response["result"]
        raise RuntimeError("Nsight MCP closed its output before replying")

    def call(self, operation, **arguments):
        result = self.rpc("tools/call", name="gpu_trace." + operation, arguments=arguments)
        if result.get("isError") or "structuredContent" not in result:
            raise RuntimeError(f"{operation} failed: {result.get('content')}")
        return result["structuredContent"]


def run_session(nsight, args, command, port, out):
    profile = args.fixed_clocks is None
    config = dict(trigger={"type": "manual"}, limit_submits=args.submits, duration_ms=800,
                  architectures=[dict(architecture=args.architecture, real_time_shader_profiler=profile)])
    if profile:
        config["architectures"][0]["pc_samples_per_pm_interval_per_sm"] = 4
    nsight.call("launch_session", mode="launch", executable=command[0], arguments=command[1:],
                working_dir=str(out), output_dir=str(out), hide_console=True,
                trace_configuration=config, timeout_ms=45000)
    try:
        # The target is owned by Nsight. Wait for actual GPU samples before triggering capture.
        client = RendererMCP(nsight.process, port)
        if not profile:
            # GPU Trace holds base clocks during the manual session. Keep collection idle so
            # neither shader sampling nor trace serialization is part of the timing run.
            timer = "Path Trace (RQ)" if args.mode in (None, "RQ") else "Path Trace (RTX)"
            client.call("vk_gltf_measure", timer=timer, frames=15, warmup=25)
            with gpu_clocks() as read:
                checked = ClockCheckedRenderer(client, read, args.fixed_clocks)
                windows = measure(checked, args, only=args.mode)
            report = timing_report(command, args, windows)
            report.update(fixed_clocks_mhz=args.fixed_clocks, architecture=args.architecture)
            (out / "timing.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            return None
        window(client, args, args.mode)
        result = nsight.call("collect_trace")
        path = Path(result["path"])
        if not path.is_file() or not path.stat().st_size:
            raise RuntimeError(f"Missing GPU trace at {path}")
        return path
    finally:
        nsight.call("close_session")


def inspect_trace(nsight, path):
    trace = nsight.call("open_trace", path=str(path))
    tid = trace["trace_id"]
    device = trace["trace_info"]["main_device_index"]
    events = nsight.call("get_timeline_events", trace_id=tid, query="markers",
                         device_index=device, queue_index=0, limit=500)
    ranges = [m["time_range"] for m in events["records"]
              if m["name"] == "PathTracer::onRender" and m["time_range"]["duration_ns"] > 0]
    if not ranges:
        raise RuntimeError("No PathTracer::onRender markers on the main device's first queue")
    ranges.sort(key=lambda r: r["duration_ns"])
    selected = ranges[len(ranges) // 2]
    region = dict(type="time_range", start_ns=selected["start_ns"], end_ns=selected["end_ns"])
    metrics = {}
    catalog = nsight.call("get_metric_catalog", trace_id=tid, query="metrics", limit=500)
    for metric in catalog["records"]:
        if metric["name"] not in {"Active Threads Per Warp", "SM Throughput", "RTCORE Throughput",
                                  "GPC Frequency", "L2 Throughput", "VRAM Throughput", "CS SM Warp Occupancy"}:
            continue
        sub = metric["sub_metrics"][0]
        # 2027.1 omits has_samples. Query the value unless the server explicitly reports no samples.
        if sub.get("has_samples", True):
            data = nsight.call("get_metric_data", trace_id=tid, query="value", metric_index=metric["metric_index"],
                               sub_metric_index=0, range_selector=region)
            metrics[metric["name"]] = dict(value=data["value"], unit=data["value_type"], counter=sub["full_id"])
    profile = nsight.call("get_shader_profile", trace_id=tid, query="hotspots_global",
                          device_index=device, range_selector=region, limit=15)
    if not profile.get("available") or not profile["records"]:
        raise RuntimeError("No shader samples. Check the GPU architecture and profiler configuration.")
    # Stall type indices differ between Nsight releases. Use this trace's catalog.
    stall_names = {}
    if any(record["performance"].get("stall_reasons") for record in profile["records"]):
        catalog = nsight.call("get_shader_catalog", trace_id=tid, query="stall_reason_types", device_index=device)
        stall_names = {item["type_index"]: item["name"] for item in catalog["records"]}
    hotspots = []
    for record in profile["records"]:
        source = record["source_location"]
        stalls = record["performance"].get("stall_reasons") or []
        hotspots.append(dict(shader=record["shader_index"], scopes=[f["name"] for f in record["function_scopes"]],
                             file=source.get("file_name"), line=source.get("line_number"),
                             percent=record["performance"]["percent_of_total"],
                             stall_percent_of_scope={stall_names[s["type_index"]]: s["percent_of_scope"] for s in stalls}))
    return dict(trace=str(path), markers=len(ranges), selected=selected, metrics=metrics, hotspots=hotspots,
                samples=profile["sample_summary"], warnings=trace["trace_info"]["warning_count"])


def main():
    args = parse_args(profile_description=__doc__)
    out = args.out.resolve()
    out.mkdir(parents=True)
    command, port = launch_command(args, args.mode or "RQ")
    command.extend(["--output", str(out / "last.jpg")])
    ngfx = args.ngfx.resolve(strict=True)
    server = [str(ngfx), "--profile", "native", "--transport", "stdio", "--tool-discovery", "flat-detailed"]
    with subprocess.Popen(server, cwd=ngfx.parent, stdin=subprocess.PIPE, stdout=subprocess.PIPE,
                          text=True, encoding="utf-8") as process:
        try:
            nsight = Nsight(process)
            path = run_session(nsight, args, command, port, out)
            if path is None:
                return
            print(f"Captured {path}", flush=True)
            report = inspect_trace(nsight, path)
            report.update(command=command, mode=args.mode, architecture=args.architecture,
                          warmup=args.warmup, frames=args.frames, submits=args.submits)
            (out / "profile.json").write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
            print(f"Profiled {report['markers']} markers, see {out / 'profile.json'}")
        finally:
            process.stdin.close()
            try:
                process.wait(timeout=10)
            except subprocess.TimeoutExpired:
                process.kill()


if __name__ == "__main__":
    main()
