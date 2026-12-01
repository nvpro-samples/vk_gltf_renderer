#!/usr/bin/env python3
"""Compare builds against their OWN independently seeded references.

Needs numpy, Pillow, scikit-image and matplotlib. Run --dry-run to inspect the
scene/camera/environment plan; see README.md for methodology and examples.
"""
from __future__ import annotations

import argparse
import csv
import hashlib
import html
import json
import math
import re
import shlex
import subprocess
import time
from pathlib import Path

import numpy as np
import yaml
from PIL import Image
from skimage.metrics import structural_similarity

from benchmark_paths import project_root
from benchmark_results import parse_headless_summary


def fingerprint(path: Path) -> dict:
    with path.open("rb") as stream:
        digest = hashlib.file_digest(stream, "sha256").hexdigest()
    return {"path": str(path), "bytes": path.stat().st_size, "sha256": digest}


def scene_settings(scene: Path, width: int, height: int | None) -> dict:
    model = json.loads(scene.read_text(encoding="utf-8-sig"))
    cameras = model.get("cameras", [])
    if not cameras or not any(n.get("camera") == 0 for n in model.get("nodes", [])):
        raise ValueError(f"{scene}: needs an instantiated camera 0")
    camera = cameras[0]
    aspect = camera.get("perspective", {}).get("aspectRatio")
    if camera["type"] == "orthographic":
        ortho = camera["orthographic"]
        aspect = ortho["xmag"] / ortho["ymag"]
    # These research scenes keep the source film resolution in conversion.yaml.
    conversion = scene.parent / "conversion.yaml"
    source = yaml.safe_load(conversion.read_text(encoding="utf-8")) if conversion.is_file() else {}
    resolution = source.get("render", {}).get("resolution")
    if aspect is None and resolution:
        aspect = resolution[0] / resolution[1]
    aspect = float(aspect or (16 / 9))
    if not math.isfinite(aspect) or aspect <= 0:
        raise ValueError(f"{scene}: invalid aspect ratio {aspect}")
    stem = re.sub(r"_(extended|core)$", "", scene.stem)
    environments = [p for p in (scene.parent / f"{stem}_environment.hdr",
                                scene.parent / f"{stem}_environment.exr") if p.is_file()]
    intensity = 1.0
    for light in source.get("light_mappings", []):
        environment = light.get("environment_map")
        if isinstance(environment, dict) and environment.get("uri"):
            path = (scene.parent / environment["uri"]).resolve()
            if not path.is_file():
                raise ValueError(f"{scene}: declared environment does not exist: {path}")
            environments = [path]
            intensity = float(environment.get("intensity_scale", 1))
            break
    return {"scene": str(scene), "width": width, "height": height or max(8, round(width / aspect)),
            "camera": 0, "hdr": str(environments[0]) if environments else None,
            "hdr_intensity": intensity}


def render_command(exe: Path, setting: dict, output: Path, spp: int, seed: int,
                   oidn: bool, args: argparse.Namespace, half_reference: bool = False,
                   extra: list[str] = ()) -> list[str]:
    command = [str(exe), "--headless", "--size", str(setting["width"]), str(setting["height"]),
               "--scenefile", setting["scene"], "--gltfCamera", "0", "--frames", "0",
               "--renderSystem", "0", "--ptMaxSamples", str(spp), "--ptSamples", str(args.batch_spp),
               "--ptAdaptiveSampling", "0", "--ptSeed", str(seed), "--ptMaxDepth", str(args.depth),
               "--ptTechnique", "1", "--ptUseSER", "1", "--ptOptimalShader", "1",
               "--ptCaustics", "0", "--ptShadowTransmission", "1", "--animPlay", "0",
               "--dlssEnable", "0", "--optixEnable", "0", "--optixAutoDenoiseEnabled", "0",
               "--oidnEnable", str(int(oidn)), "--oidnAutoDenoiseEnabled", str(int(oidn)),
               "--oidnAutoDenoiseSpp", "32", "--oidnQuality", "2", "--oidnGuides", "2",
               "--tmMethod", "4", "--tmActive", "1", "--tmAutoExposure", "0",
               "--tmExposure", str(args.exposure), "--tmDither", "0", "--tmVignette", "0",
               "--output", str(output)]
    if setting["hdr"]:
        command += ["--envSystem", "1", "--hdrfile", setting["hdr"], "--hdrIntensity", str(setting["hdr_intensity"])]
    else:
        # Do not add the renderer's default procedural sun to authored lighting.
        command += ["--envSystem", "2"]
    if half_reference:
        command += ["--outputSamples", f"{spp // 2},{spp}"]
    return command + list(extra)


def run_capture(command: list[str], identity: dict, args: argparse.Namespace) -> dict:
    output = Path(command[command.index("--output") + 1])
    metadata = output.with_suffix(".json")
    expected = {"command": command, "identity": identity}
    if metadata.exists() and output.exists() and not args.rerun:
        previous = json.loads(metadata.read_text(encoding="utf-8"))
        if previous.get("request") != expected:
            raise ValueError(f"Stale capture: {output}. Use a new --output-dir or --rerun.")
        return previous | {"resumed": True}
    if args.analyze_only:
        raise ValueError(f"Missing completed capture: {output}")
    output.parent.mkdir(parents=True, exist_ok=True)
    log = output.with_suffix(".log")
    # A failed rerun must not leave its predecessor looking like a completed run.
    metadata.unlink(missing_ok=True)
    started = time.perf_counter()
    with log.open("w", encoding="utf-8") as stream:
        process = subprocess.run(command, cwd=Path(command[0]).parent, stdout=stream,
                                 stderr=subprocess.STDOUT, timeout=args.timeout, check=False)
    elapsed = time.perf_counter() - started
    log_text = log.read_text(encoding="utf-8", errors="replace")
    if process.returncode or not output.is_file():
        raise RuntimeError(f"Render failed ({process.returncode}): {log}")
    summary = parse_headless_summary(log_text)
    spp = int(command[command.index("--ptMaxSamples") + 1])
    if not summary or int(float(summary.get("effective_spp", -1))) != spp:
        raise RuntimeError(f"Capture did not reach exactly {spp} SPP: {log}")
    if "--oidnEnable" in command and command[command.index("--oidnEnable") + 1] == "1":
        # Also denoise halfway: its timestamps resolve before the cap, so this
        # confirms the network actually ran instead of silently saving raw output.
        if not re.search(r"DENOISER_TIMING oidn gpu_ms=(?!0\.000)\d", log_text):
            raise RuntimeError(f"No OIDN denoise confirmation: {log}")
    rate = float(summary.get("spp_per_sec", 0))
    result = {"request": expected, "summary": summary, "process_seconds": elapsed, "resumed": False,
              "estimated_accumulation_seconds": spp / rate if rate > 0 else None,
              "render_seconds": float(summary["total_wall_ms"]) / 1000,
              "image": str(output), "log": str(log)}
    metadata.write_text(json.dumps(result, indent=2), encoding="utf-8")
    return result


def read_rgb(path: Path) -> np.ndarray:
    with Image.open(path) as image:
        return np.asarray(image.convert("RGB"), dtype=np.float64) / 255


def image_error(image: np.ndarray, reference: np.ndarray) -> dict:
    if image.shape != reference.shape:
        raise ValueError(f"Image sizes differ: {image.shape} vs {reference.shape}")
    if not np.isfinite(image).all() or not np.isfinite(reference).all():
        raise ValueError("Non-finite image data")
    mse = float(np.mean(np.square(image - reference)))
    return {"rmse": math.sqrt(mse), "mae": float(np.mean(np.abs(image - reference))),
            "psnr_db": -10 * math.log10(mse) if mse else None,
            "ssim": float(structural_similarity(image, reference, channel_axis=2, data_range=1))}


def write_report(out: Path, rows: list[dict], references: list[dict], failures: list[dict]) -> None:
    """Regenerate after each scene so interrupted runs retain usable results."""
    (out / "results.json").write_text(json.dumps({"metrics": rows, "references": references,
                                                  "failures": failures}, indent=2), encoding="utf-8")
    if rows:
        with (out / "results.csv").open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt
    parts = ["<!doctype html><meta charset='utf-8'><title>Renderer convergence</title>",
             "<style>body{font:16px system-ui;max-width:1200px;margin:2em auto}"
             "table{border-collapse:collapse}td,th{padding:.4em;border:1px solid #ccc}"
             "img{max-width:100%}.previews{display:grid;grid-template-columns:repeat(auto-fit,minmax(280px,1fr));gap:1rem}"
             ".preview{margin:0}.preview img{display:block;width:100%;height:auto}"
             ".preview figcaption{padding:.5em 0}</style><h1>Renderer convergence</h1>",
             "<p>Each build is compared with its own independent-seed reference. Errors are on "
             "fixed-exposure AgX PNG RGB values in [0,1], including 8-bit quantization; no per-image "
             "tone fitting. These measure convergence to each build's appearance, not physical accuracy. "
             "The time plot estimates accumulation time from post-warmup headless throughput; "
             "it does not isolate GPU shading. Single-frame captures have no measured throughput "
             "and are omitted from that plot. Actual loop time (warmup included) and full process "
             "time (startup and loading included) are also in the CSV.</p>",
             "<p>The difference between the nested half/full reference images indicates the noise floor; "
             "it is not subtracted from the metrics. OIDN uses High quality with albedo and normal guides "
             "and the same seed as the raw 64 SPP render. It denoises halfway and at 64 SPP, "
             "so its cost includes both invocations.</p>"]
    for scene in sorted({r["scene"] for r in rows}):
        selected = [r for r in rows if r["scene"] == scene]
        figure, axes = plt.subplots(1, 2, figsize=(11, 4), layout="constrained")
        for build, color in (("release", "tab:blue"), ("branch", "tab:orange")):
            raw = sorted((r for r in selected if r["build"] == build and r["mode"] == "raw"), key=lambda r: r["spp"])
            for axis, key in zip(axes, ("spp", "estimated_accumulation_seconds")):
                plottable = [r for r in raw if r[key] is not None and r[key] > 0]
                if plottable:
                    axis.loglog([r[key] for r in plottable], [max(r["rmse"], 1e-8) for r in plottable], "o-", color=color, label=build)
                for row in selected:
                    if row["build"] == build and row["mode"] == "oidn" and row[key] is not None:
                        axis.scatter(row[key], max(row["rmse"], 1e-8), marker="*", s=140, color=color, label=f"{build} OIDN 64")
                floor = next((r["half_full_rmse"] for r in references if r["scene"] == scene and r["build"] == build), None)
                if floor and floor > 0:
                    axis.axhline(floor, color=color, linestyle=":", alpha=.5)
                axis.set_xlabel("SPP" if key == "spp" else "Estimated accumulation seconds (post-warmup)")
                axis.set_ylabel("RGB RMSE")
                axis.grid(True, which="both", alpha=.2)
        axes[0].legend(fontsize=8)
        figure.suptitle(scene)
        chart = out / f"{scene}_convergence.png"
        figure.savefig(chart, dpi=140)
        plt.close(figure)
        parts.append(f"<h2>{html.escape(scene)}</h2><img src='{chart.name}'>")
        oidn_previews = [row for build in ("release", "branch") for row in selected
                         if row["build"] == build and row["mode"] == "oidn" and row["spp"] == 64]
        if oidn_previews:
            parts.append("<h3>OIDN at 64 SPP</h3><div class='previews'>")
            for row in oidn_previews:
                image = html.escape(Path(row["image"]).relative_to(out).as_posix())
                label = html.escape(f"{row['build']} — OIDN, 64 SPP")
                parts.append(f"<figure class='preview'><a href='{image}'>"
                             f"<img src='{image}' alt='{label}' loading='lazy'></a>"
                             f"<figcaption><strong>{label}</strong><br>"
                             f"RMSE {row['rmse']:.6f} · SSIM {row['ssim']:.5f}"
                             "</figcaption></figure>")
            parts.append("</div>")
        parts.append("<table><tr><th>Build</th><th>Mode</th><th>SPP</th><th>Loop seconds</th><th>RMSE</th><th>SSIM</th><th>Image</th></tr>")
        for row in selected:
            image = Path(row["image"]).relative_to(out).as_posix()
            parts.append(f"<tr><td>{row['build']}</td><td>{row['mode']}</td><td>{row['spp']}</td>"
                         f"<td>{row['render_seconds']:.3f}</td><td>{row['rmse']:.6f}</td>"
                         f"<td>{row['ssim']:.5f}</td><td><a href='{html.escape(image)}'>capture</a></td></tr>")
        parts.append("</table>")
        for ref in (r for r in references if r["scene"] == scene):
            image = Path(ref["image"]).relative_to(out).as_posix()
            parts.append(f"<p>{ref['build']}: <a href='{html.escape(image)}'>{ref['spp']} SPP reference</a>; "
                         f"half/full RMSE {ref['half_full_rmse']:.6f}.</p>")
    if failures:
        parts.append("<h2>Failures</h2><pre>" + html.escape(json.dumps(failures, indent=2)) + "</pre>")
    (out / "report.html").write_text("\n".join(parts), encoding="utf-8")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--release-exe", type=Path, default=Path.home() / "Downloads/vk_gltf_renderer-2026.11.3-windows-x64/vk_gltf_renderer-2026.11.3-windows-x64/vk_gltf_renderer.exe")
    parser.add_argument("--branch-exe", type=Path, default=project_root() / "_bin/Release/vk_gltf_renderer.exe")
    parser.add_argument("--release-args", default="", help='extra renderer arguments for the release build only, e.g. --release-args="--ptFireflyClamp 10"')
    parser.add_argument("--branch-args", default="", help='extra renderer arguments for the branch build only, e.g. --branch-args="--ptFireflyClamp -1"')
    parser.add_argument("--scenes-root", type=Path, default=Path("C:/src/work/gltf-research-scenes"))
    parser.add_argument("--scene-pattern", default="**/*_extended.gltf", help="glob relative to scenes-root")
    parser.add_argument("--scene-filter", default="", help="substring of the relative scene path")
    parser.add_argument("--output-dir", type=Path, default=Path(__file__).parent / "output/convergence")
    parser.add_argument("--width", type=int, default=512)
    parser.add_argument("--height", type=int, help="default: preserve source aspect ratio")
    parser.add_argument("--reference-spp", type=int, default=16000)
    parser.add_argument("--checkpoints", type=int, nargs="+", default=[1, 4, 16, 64, 256, 1024, 4096])
    parser.add_argument("--batch-spp", type=int, default=1)
    parser.add_argument("--depth", type=int, default=15)
    parser.add_argument("--exposure", type=float, default=1)
    parser.add_argument("--timeout", type=float, default=3600, help="seconds per renderer invocation")
    parser.add_argument("--dry-run", action="store_true")
    parser.add_argument("--analyze-only", action="store_true")
    parser.add_argument("--report-only", action="store_true", help="rebuild HTML, CSV and plots from saved results.json without checking scenes or renderers")
    parser.add_argument("--rerun", action="store_true", help="replace existing captures instead of resuming")
    parser.add_argument("--resume", action="store_true", help="clear the output directory's PAUSE marker and continue")
    parser.add_argument("--pause-after-scene", action="store_true", help="finish one unfinished scene (both builds), then pause and exit")
    args = parser.parse_args()
    if args.reference_spp < 128 or args.reference_spp % 2 or args.width < 8 or (args.height is not None and args.height < 8) or args.batch_spp < 1:
        parser.error("reference-spp must be even and >=128; dimensions >=8; batch-spp >=1")
    checkpoints = sorted(set(args.checkpoints + [64]))
    if not checkpoints or checkpoints[0] < 1 or checkpoints[-1] >= args.reference_spp:
        parser.error("checkpoints must be positive and below reference-spp")
    out = args.output_dir.resolve()
    if args.report_only:
        results = out / "results.json"
        if not results.is_file():
            parser.error(f"saved results not found: {results}")
        saved = json.loads(results.read_text(encoding="utf-8"))
        write_report(out, saved["metrics"], saved["references"], saved.get("failures", []))
        print(f"Report rebuilt from saved results: {out / 'report.html'}")
        return 0
    pause_file = out / "PAUSE"
    if args.resume and not args.dry_run and not args.analyze_only:
        pause_file.unlink(missing_ok=True)
    if pause_file.exists() and not args.dry_run and not args.analyze_only:
        print(f"Paused. Run with --resume when ready: {pause_file}")
        return 0
    scenes = sorted(p.resolve() for p in args.scenes_root.glob(args.scene_pattern)
                    if args.scene_filter in str(p.relative_to(args.scenes_root)))
    if not scenes:
        parser.error("no scenes matched; check --scenes-root and --scene-pattern")
    builds = {"release": args.release_exe.resolve(), "branch": args.branch_exe.resolve()}
    extras = {"release": shlex.split(args.release_args), "branch": shlex.split(args.branch_args)}
    for exe in builds.values():
        if not exe.is_file():
            parser.error(f"executable missing: {exe}")
    settings = [scene_settings(s, args.width, args.height) for s in scenes]
    if args.dry_run:
        print(json.dumps({"builds": {k: str(v) for k, v in builds.items()}, "scenes": settings,
                          "reference_spp": args.reference_spp, "checkpoints": checkpoints,
                          "oidn_spp": 64, "output": str(out)}, indent=2))
        return 0
    out.mkdir(parents=True, exist_ok=True)
    identities = {name: fingerprint(exe) for name, exe in builds.items()}
    # The branch compiles shaders at runtime; invalidate cached captures after a source edit.
    shader_hash = hashlib.sha256()
    for shader in sorted((project_root() / "shaders").rglob("*")):
        if shader.is_file():
            shader_hash.update(str(shader.relative_to(project_root())).encode())
            shader_hash.update(shader.read_bytes())
    identities["branch"]["shader_tree_sha256"] = shader_hash.hexdigest()
    plan = {"settings": settings, "builds": identities, "arguments": vars(args) | {"output_dir": str(out)}}
    (out / "plan.json").write_text(json.dumps(plan, indent=2, default=str), encoding="utf-8")
    previous_results = out / "results.json"
    saved = json.loads(previous_results.read_text(encoding="utf-8")) if previous_results.exists() else {}
    rows, references, failures = (saved.get(key, []) for key in ("metrics", "references", "failures"))
    for index, setting in enumerate(settings):
        if pause_file.exists() and not args.analyze_only:
            print(f"Paused before the next scene. Run with --resume to continue: {pause_file}", flush=True)
            break
        scene_rendered = False
        scene = Path(setting["scene"])
        # Include the relative path to keep same-named files in different folders distinct.
        name = re.sub(r"[^\w.-]+", "_", str(scene.relative_to(args.scenes_root.resolve()).with_suffix("")))
        # Rebuild only this scene's entries; filtered or paused runs retain the others.
        rows = [row for row in rows if row["scene"] != name]
        references = [ref for ref in references if ref["scene"] != name]
        failures = [failure for failure in failures if failure["scene"] != name]
        for build, exe in builds.items():
            print(f"[{index + 1}/{len(settings)}] {name}: {build}", flush=True)
            directory = out / name / build
            identity = {"build": identities[build], "scene": fingerprint(scene),
                        "environment": fingerprint(Path(setting["hdr"])) if setting["hdr"] else None}
            try:
                ref_path = directory / "reference.png"
                reference_run = run_capture(render_command(exe, setting, ref_path, args.reference_spp, 1, False, args, True, extras[build]), identity, args)
                scene_rendered |= not reference_run.get("resumed", False)
                reference = read_rgb(ref_path)
                if np.ptp(reference) < 1 / 255:
                    raise RuntimeError(f"Constant reference; inspect scene lighting before benchmarking: {ref_path}")
                half = ref_path.with_name(f"reference_{args.reference_spp // 2}spp.png")
                floor = image_error(read_rgb(half), reference)
                references.append({"scene": name, "build": build, "spp": args.reference_spp,
                                   "half_full_rmse": floor["rmse"], "image": str(ref_path),
                                   "render_seconds": reference_run["render_seconds"]})
                for spp, oidn in [(s, False) for s in checkpoints] + [(64, True)]:
                    mode = "oidn" if oidn else "raw"
                    print(f"  {mode} {spp} SPP", flush=True)
                    image = directory / f"{mode}_{spp}spp.png"
                    run = run_capture(render_command(exe, setting, image, spp, 0, oidn, args, False, extras[build]), identity, args)
                    scene_rendered |= not run.get("resumed", False)
                    row = {"scene": name, "build": build, "mode": mode, "spp": spp,
                           "width": setting["width"], "height": setting["height"],
                           "render_seconds": run["render_seconds"], "process_seconds": run["process_seconds"],
                           "estimated_accumulation_seconds": run.get("estimated_accumulation_seconds"),
                           **image_error(read_rgb(image), reference), "image": str(image)}
                    rows.append(row)
                    print(f"    RMSE {row['rmse']:.6f}, SSIM {row['ssim']:.5f}, {row['render_seconds']:.3f}s", flush=True)
            except (RuntimeError, ValueError, OSError, subprocess.TimeoutExpired) as error:
                failures.append({"scene": name, "build": build, "error": str(error)})
                print(f"  FAILED: {error}", flush=True)
            write_report(out, rows, references, failures)
        if args.pause_after_scene and scene_rendered and not args.analyze_only:
            pause_file.write_text("Paused after a scene. Run convergence.py --resume to continue.\n", encoding="utf-8")
            print("Paused after this scene. Completed captures are saved.", flush=True)
            break
    print(f"Report: {out / 'report.html'}", flush=True)
    return int(bool(failures))


if __name__ == "__main__":
    raise SystemExit(main())
