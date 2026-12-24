#!/usr/bin/env python3
# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION.
# SPDX-License-Identifier: Apache-2.0
"""Compare GPU pass times for ray query, ray tracing and ray tracing with SER via renderer MCP."""

import argparse
import http.client
import json
import math
import socket
import statistics
import subprocess
import tempfile
import time
from pathlib import Path

from benchmark_paths import find_executable, project_root


class RendererMCP:
    """Small client for the local nvmcp Streamable HTTP endpoint."""

    def __init__(self, process, port):
        self.port = port
        self.headers = {"Content-Type": "application/json", "Accept": "application/json, text/event-stream"}
        self.serial = 0
        deadline = time.monotonic() + 90
        while process.poll() is None:
            try:
                hello = self.rpc("initialize", protocolVersion="2025-03-26", capabilities={},
                                 clientInfo={"name": "techniques", "version": "1"})
                if hello["serverInfo"]["name"] != "vk_gltf_renderer":
                    raise RuntimeError("Unexpected MCP server")
                self.headers["MCP-Protocol-Version"] = hello["protocolVersion"]
                self.rpc("notifications/initialized")
                return
            except ConnectionRefusedError:
                if time.monotonic() > deadline:
                    break
                time.sleep(0.2)
        raise RuntimeError("Renderer MCP did not start. Check the renderer log and NVPRO2_ENABLE_nvmcp.")

    def rpc(self, method, **params):
        self.serial += 1
        request = dict(jsonrpc="2.0", method=method, params=params)
        if not method.startswith("notifications/"):
            request["id"] = self.serial
        connection = http.client.HTTPConnection("127.0.0.1", self.port, timeout=180)
        try:
            connection.request("POST", "/mcp", json.dumps(request), self.headers)
            response = connection.getresponse()
            if response.status >= 300:
                raise RuntimeError(response.status, response.read())
            if session := response.getheader("Mcp-Session-Id"):
                self.headers["Mcp-Session-Id"] = session
            if "id" not in request:
                return
            if "text/event-stream" in response.getheader("Content-Type", ""):
                for line in response:
                    if line.startswith(b"data:") and line[5:].strip():
                        reply = json.loads(line[5:])
                        if reply.get("id") == self.serial:
                            break
                else:
                    raise RuntimeError("MCP stream ended without a reply")
            else:
                reply = json.load(response)
            if "error" in reply:
                raise RuntimeError(reply["error"])
            return reply["result"]
        finally:
            connection.close()

    def call(self, name, **arguments):
        result = self.rpc("tools/call", name=name, arguments=arguments)
        if result.get("isError"):
            raise RuntimeError(result["content"])
        return result["content"][0]["text"]


MODES = {"RQ": (0, False), "RTX": (1, False), "RTX+SER": (1, True)}


def window(client, args, name):
    technique, ser = MODES[name]
    timer = "Path Trace (RTX)" if technique else "Path Trace (RQ)"
    sample = json.loads(client.call("vk_gltf_measure", timer=timer, warmup=args.warmup, frames=args.frames))
    # The renderer clamps unsupported options on the render thread after the write.
    expected = dict(ptTechnique=technique, ptUseSER=ser, ptOptimalShader=True, ptSamples=args.spp,
                    ptAdaptiveSampling=False, ptMaxDepth=args.depth, ptCaustics=args.caustics,
                    ptShadowTransmission=args.shadow_transmission, envSystem=2 if args.no_env else 1)
    if not args.no_env:
        expected["hdrIntensity"] = args.intensity
    config = json.loads(client.call("nvpro_get_parameters", names=list(expected)))
    actual = {p["name"]: p["value"] for p in config["parameters"]}
    if "hdrIntensity" in actual and math.isclose(actual["hdrIntensity"], args.intensity, rel_tol=1e-6):
        expected["hdrIntensity"] = actual["hdrIntensity"]
    if actual != expected or sample["samples"] != args.frames or not sample["median"] > 0:
        raise RuntimeError(f"Invalid {name} window, got {actual} and {sample}")
    if args.caustics:
        # Photon generation is a sibling of Path Trace. Measure the enclosing pass separately.
        timers = json.loads(client.call("vk_gltf_list_timers"))["timers"]
        if "Caustics" not in timers:
            raise RuntimeError(f"Missing photon pass in {timers}")
        parent = next((t for t in timers if t.endswith("GltfRenderer::onRender") or t == "onRender"), None)
        if not parent:
            raise RuntimeError(f"Missing renderer timer in {timers}")
        render = json.loads(client.call("vk_gltf_measure", timer=parent, warmup=1, frames=args.frames))
        if render["samples"] != args.frames or not render["median"] > 0:
            raise RuntimeError(f"Invalid render window: {render}")
        sample["render"] = render
    return sample


def measure(client, args, only=None):
    results = {name: [] for name in MODES if only is None or name == only}
    # Each mode occupies each position once. A fresh warmup follows every switch.
    for order in (("RQ", "RTX+SER", "RTX"), ("RTX", "RQ", "RTX+SER"), ("RTX+SER", "RTX", "RQ")):
        for name in order:
            if name not in results:
                continue
            technique, ser = MODES[name]
            client.call("nvpro_set_parameters", values=dict(ptTechnique=technique, ptUseSER=ser))
            sample = window(client, args, name)
            results[name].append(sample)
            print(f"{name:8} {sample['median']:.4f} ms", flush=True)
    return results


def parse_args(profile_description=None):
    parser = argparse.ArgumentParser(description=profile_description or __doc__)
    parser.add_argument("scene", type=Path)
    parser.add_argument("--exe", type=Path, default=find_executable())
    parser.add_argument("--hdr", type=Path, default=project_root() / "resources/std_env.hdr")
    parser.add_argument("--intensity", type=float, default=1.0)
    parser.add_argument("--no-env", action="store_true")
    parser.add_argument("--camera", type=int, help="Embedded glTF camera index")
    parser.add_argument("--caustics", action="store_true")
    parser.add_argument("--no-shadow-transmission", dest="shadow_transmission", action="store_false")
    parser.add_argument("--size", type=int, nargs=2, default=(1280, 720))
    parser.add_argument("--spp", type=int, default=2)
    parser.add_argument("--depth", type=int, default=8)
    parser.add_argument("--frames", type=int, default=120)
    parser.add_argument("--warmup", type=int, default=165)
    if profile_description:
        parser.add_argument("--ngfx", required=True, type=Path, help="Path to ngfx-mcp")
        parser.add_argument("--out", required=True, type=Path, help="New capture directory")
        parser.add_argument("--mode", choices=MODES, help="Capture a trace or restrict fixed-clock timing to one mode")
        parser.add_argument("--fixed-clocks", type=int, nargs=2, metavar=("GPU_MHZ", "MEM_MHZ"),
                            help="Time under Nsight's session lock, checking both frequencies")
        parser.add_argument("--architecture", default="Ada", help="Nsight GPU architecture name")
        parser.add_argument("--submits", type=int, default=25, help="Maximum queue submissions in the GPU trace")
    else:
        parser.add_argument("--json", type=Path, help="Save the launch command and every timing window")
    args = parser.parse_args()
    if profile_description and not (args.mode or args.fixed_clocks):
        parser.error("Choose --mode to capture a trace or --fixed-clocks to benchmark")
    if profile_description and args.fixed_clocks and min(args.fixed_clocks) <= 0:
        parser.error("Expected clocks must be positive MHz")
    if not (1 <= args.spp <= 100 and 1 <= args.depth <= 100 and 1 <= args.frames <= 10000 and 1 <= args.warmup <= 10000):
        parser.error("Use positive sample counts and depth up to 100, and positive window lengths up to 10000")
    if min(args.size) < 1:
        parser.error("Image dimensions must be positive")
    if profile_description and args.submits < 1:
        parser.error("The trace needs at least one submit")
    if args.camera is not None and args.camera < 0:
        parser.error("Camera indices start at zero")
    for path in [args.exe, args.scene] + ([] if args.no_env else [args.hdr]):
        if not path or not path.is_file():
            parser.error(f"Missing input or renderer executable: {path}")
    return args


def launch_command(args, mode="RQ"):
    technique, ser = MODES[mode]
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        port = sock.getsockname()[1]
    command = [str(args.exe.resolve()), "--headless", "--frames", "0", "--mcp", "--mcpPort", str(port),
               "--size", *map(str, args.size), "--scenefile", str(args.scene.resolve()),
               "--ptCaustics", str(int(args.caustics)), "--ptShadowTransmission", str(int(args.shadow_transmission)),
               "--ptSamples", str(args.spp), "--ptMaxDepth", str(args.depth), "--ptSeed", "0",
               "--ptAdaptiveSampling", "0", "--ptMaxSamples", "1000000", "--ptOptimalShader", "1",
               "--ptTechnique", str(technique), "--ptUseSER", str(int(ser)), "--vsync", "0", "--animPlay", "0",
               "--dlssEnable", "0", "--oidnEnable", "0", "--optixEnable", "0"]
    if args.camera is not None:
        command.extend(["--gltfCamera", str(args.camera)])
    if args.caustics:
        command.extend(["--ptCausticPhotonsAuto", "1", "--ptCausticGather", "1", "--ptCausticGatherRadius", "4"])
    if args.no_env:
        command.extend(["--envSystem", "2"])
    else:
        command.extend(["--hdrfile", str(args.hdr.resolve()), "--envSystem", "1", "--hdrIntensity", str(args.intensity)])
    return command, port


def timing_report(command, args, windows):
    medians = {k: statistics.median(w["median"] for w in rows) for k, rows in windows.items()}
    for name in sorted(medians, key=medians.get):
        print(f"{name:8} median {medians[name]:.4f} ms")
    report = dict(command=command, warmup=args.warmup, median_ms=medians, windows=windows)
    if args.caustics:
        render = {k: statistics.median(w["render"]["median"] for w in rows) for k, rows in windows.items()}
        report["render_median_ms"] = render
        for name in sorted(render, key=render.get):
            print(f"{name:8} render including photons {render[name]:.4f} ms")
    return report


def main():
    args = parse_args()
    command, port = launch_command(args)
    with tempfile.TemporaryDirectory() as temp, tempfile.TemporaryFile() as log:
        process = subprocess.Popen(command + ["--output", str(Path(temp) / "last.jpg")], stdout=log, stderr=log)
        try:
            client = RendererMCP(process, port)
            windows = measure(client, args)
            client.call("nvpro_shutdown")
            if process.wait(timeout=30):
                raise RuntimeError("Renderer exited with an error")
        except Exception:
            log.seek(0)
            print(log.read()[-2000:].decode(errors="replace"))
            raise
        finally:
            if process.poll() is None:
                process.kill()
                process.wait()
        log.seek(0)
        output = log.read()
        if b"HEADLESS_SUMMARY" not in output or b"error compiling gltf_pathtrace.slang" in output.lower():
            raise RuntimeError("Incomplete render or failed shader specialization")
    report = timing_report(command, args, windows)
    if args.json:
        args.json.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
