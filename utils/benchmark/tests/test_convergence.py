from __future__ import annotations

import json
import sys
import tempfile
import unittest
from argparse import Namespace
from pathlib import Path
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from convergence import image_error, main, run_capture, scene_settings


class ConvergenceTests(unittest.TestCase):
    def test_report_only_needs_no_renderers_and_preserves_pause(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            saved = {"metrics": [], "references": [], "failures": []}
            (root / "results.json").write_text(json.dumps(saved), encoding="utf-8")
            pause = root / "PAUSE"
            pause.write_text("Keep paused", encoding="utf-8")
            argv = ["convergence.py", "--report-only", "--output-dir", str(root),
                    "--scenes-root", str(root / "missing-scenes"),
                    "--release-exe", str(root / "missing-release.exe"),
                    "--branch-exe", str(root / "missing-branch.exe")]
            with patch("sys.argv", argv), patch("convergence.write_report") as report, \
                    patch("convergence.subprocess.run") as render:
                self.assertEqual(main(), 0)
                report.assert_called_once_with(root.resolve(), [], [], [])
                render.assert_not_called()
            self.assertEqual(pause.read_text(encoding="utf-8"), "Keep paused")

    def test_capture_rejects_wrong_sample_count_and_missing_oidn(self):
        with tempfile.TemporaryDirectory() as directory:
            image = Path(directory) / "capture.png"
            args = Namespace(rerun=False, analyze_only=False, timeout=1)
            command = [str(Path(directory) / "renderer.exe"), "--output", str(image),
                       "--ptMaxSamples", "64", "--oidnEnable", "1"]

            def fake_run(command, **kwargs):
                image.touch()
                kwargs["stdout"].write('BENCHMARK_JSON {"schema":1,"type":"headless_summary",'
                                       '"effective_spp":32,"total_wall_ms":100}\n')
                return Namespace(returncode=0)

            with patch("convergence.subprocess.run", side_effect=fake_run):
                with self.assertRaisesRegex(RuntimeError, "exactly 64"):
                    run_capture(command, {}, args)
            self.assertFalse(image.with_suffix(".json").exists())

            def raw_fallback(command, **kwargs):
                image.touch()
                kwargs["stdout"].write('BENCHMARK_JSON {"schema":1,"type":"headless_summary",'
                                       '"effective_spp":64,"total_wall_ms":100}\n')
                return Namespace(returncode=0)

            with patch("convergence.subprocess.run", side_effect=raw_fallback):
                with self.assertRaisesRegex(RuntimeError, "No OIDN"):
                    run_capture(command, {}, args)
            self.assertFalse(image.with_suffix(".json").exists())

    def test_resume_rejects_different_reference_seed(self):
        with tempfile.TemporaryDirectory() as directory:
            image = Path(directory) / "capture.png"
            image.touch()
            image.with_suffix(".json").write_text(json.dumps({"request": {
                "command": ["renderer", "--output", str(image), "--ptSeed", "0"], "identity": {}}}))
            args = Namespace(rerun=False, analyze_only=True)
            with self.assertRaisesRegex(ValueError, "Stale capture"):
                run_capture(["renderer", "--output", str(image), "--ptSeed", "1"], {}, args)

    def test_known_error_and_identity(self):
        reference = np.full((16, 16, 3), 0.5)
        same = image_error(reference, reference)
        self.assertEqual(same["rmse"], 0)
        self.assertEqual(same["ssim"], 1)
        self.assertIsNone(same["psnr_db"])
        shifted = image_error(reference + 0.1, reference)
        self.assertAlmostEqual(shifted["rmse"], 0.1)
        self.assertAlmostEqual(shifted["mae"], 0.1)
        self.assertAlmostEqual(shifted["psnr_db"], 20)

    def test_reject_mismatched_or_nonfinite_images(self):
        reference = np.zeros((16, 16, 3))
        with self.assertRaises(ValueError):
            image_error(reference[:8], reference)
        with self.assertRaises(ValueError):
            image_error(reference + np.nan, reference)

    def test_source_resolution_and_environment(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            scene = root / "room_extended.gltf"
            scene.write_text(json.dumps({"cameras": [{"type": "perspective", "perspective": {}}],
                                         "nodes": [{"camera": 0}]}))
            (root / "conversion.yaml").write_text("render:\n  resolution: [1280, 720]\n")
            hdr = root / "room_environment.hdr"
            hdr.touch()
            settings = scene_settings(scene, 512, None)
            self.assertEqual((settings["width"], settings["height"]), (512, 288))
            self.assertEqual(settings["hdr"], str(hdr))
            self.assertEqual(scene_settings(scene, 512, 400)["height"], 400)

    def test_camera_aspect_and_missing_camera(self):
        with tempfile.TemporaryDirectory() as directory:
            scene = Path(directory) / "scene.gltf"
            scene.write_text(json.dumps({"cameras": [{"type": "perspective", "perspective": {"aspectRatio": 2}}],
                                         "nodes": [{"camera": 0}]}))
            self.assertEqual(scene_settings(scene, 512, None)["height"], 256)
            scene.write_text("{}")
            with self.assertRaises(ValueError):
                scene_settings(scene, 512, None)

    def test_shared_environment_uri_and_intensity(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            gltf = root / "room" / "gltf"
            gltf.mkdir(parents=True)
            common = root / "common"
            common.mkdir()
            hdr = common / "shared.hdr"
            hdr.touch()
            scene = gltf / "room_extended.gltf"
            scene.write_text(json.dumps({"cameras": [{"type": "perspective", "perspective": {}}],
                                         "nodes": [{"camera": 0}]}))
            (gltf / "conversion.yaml").write_text(
                'light_mappings:\n  - environment_map:\n      uri: "../../common/shared.hdr"\n      intensity_scale: 13.0\n')
            settings = scene_settings(scene, 512, None)
            self.assertEqual(settings["hdr"], str(hdr.resolve()))
            self.assertEqual(settings["hdr_intensity"], 13)
            hdr.unlink()
            with self.assertRaisesRegex(ValueError, "declared environment"):
                scene_settings(scene, 512, None)


if __name__ == "__main__":
    unittest.main()
