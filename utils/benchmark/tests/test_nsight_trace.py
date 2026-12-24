# SPDX-FileCopyrightText: Copyright (c) 2026, NVIDIA CORPORATION.
# SPDX-License-Identifier: Apache-2.0
import json
import sys
import unittest
from pathlib import Path
from unittest.mock import Mock, patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nsight_trace import ClockCheckedRenderer, inspect_trace


class TraceTests(unittest.TestCase):
    @patch("nsight_trace.time.sleep")
    def test_discards_bad_clock_windows(self, sleep):
        client = Mock()
        client.call.side_effect = [json.dumps({"median": n}) for n in (1, 2, 3)]
        expected = (1110, 8801)

        def clock():
            return [(900, 8801), (1110, 7001), expected, expected][client.call.call_count]

        checked = ClockCheckedRenderer(client, clock, expected)
        result = json.loads(checked.call("vk_gltf_measure", timer="Caustics"))
        self.assertEqual(result["median"], 3)
        self.assertEqual(len(result["rejected_clocks_mhz"]), 2)
        self.assertGreaterEqual(result["polls"], 2)
        sleep.assert_called_once_with(2)

    @patch("nsight_trace.time.sleep")
    def test_persistent_throttling_fails(self, sleep):
        client = Mock()
        client.call.return_value = "{}"
        checked = ClockCheckedRenderer(client, lambda: (900, 8801), (1110, 8801))
        with self.assertRaisesRegex(RuntimeError, "Could not maintain"):
            checked.call("vk_gltf_measure", timer="Path Trace (RQ)")
        self.assertEqual(client.call.call_count, 5)
        self.assertEqual(sleep.call_count, 4)

    def test_selects_same_median_marker_for_counters_and_shader_samples(self):
        def event(name, start, duration):
            return dict(name=name, time_range=dict(start_ns=start, end_ns=start + duration, duration_ns=duration))

        marker = "PathTracer::onRender"
        nsight = Mock()
        nsight.call.side_effect = [
            dict(trace_id="t", trace_info=dict(main_device_index=1, warning_count=0)),
            dict(records=[event("GltfRenderer::tonemap", 0, 40), event(marker, 40, 30),
                          event(marker, 70, 10), event(marker, 80, 20)]),
            dict(records=[dict(name="Active Threads Per Warp", metric_index=91,
                               sub_metrics=[dict(has_samples=True, full_id="lanes.ratio")]),
                          dict(name="L2 Throughput", metric_index=92,
                               sub_metrics=[dict(has_samples=False, full_id="l2")]),
                          dict(name="GPC Frequency", metric_index=93,
                               sub_metrics=[dict(full_id="freq")])]),
            dict(value=23.5, value_type="ratio"),
            dict(value=1110, value_type="rate"),
            dict(available=True, sample_summary=dict(total_sample_count=240),
                 records=[dict(shader_index=2, source_location=dict(line_number=123),
                               function_scopes=[dict(name="Trace")], performance=dict(
                                   percent_of_total=12.3, stall_reasons=[dict(type_index=15, percent_of_scope=76.0)]))]),
            dict(records=[dict(type_index=15, name="Long Scoreboard (RTCore)")]),
        ]
        report = inspect_trace(nsight, Path("sample.ngfx-gputrace"))
        self.assertEqual(report["markers"], 3)
        self.assertEqual(report["metrics"]["Active Threads Per Warp"]["value"], 23.5)
        self.assertEqual(report["hotspots"][0]["scopes"], ["Trace"])
        self.assertNotIn("L2 Throughput", report["metrics"])
        self.assertEqual(report["metrics"]["GPC Frequency"]["value"], 1110)
        self.assertEqual(report["hotspots"][0]["stall_percent_of_scope"], {"Long Scoreboard (RTCore)": 76.0})
        counter, frequency, profile, stalls = nsight.call.call_args_list[-4:]
        self.assertEqual(stalls.kwargs["query"], "stall_reason_types")
        self.assertEqual(frequency.kwargs["metric_index"], 93)
        self.assertEqual(counter.kwargs["metric_index"], 91)
        self.assertEqual(profile.kwargs["device_index"], 1)
        for query in (counter, frequency, profile):
            self.assertEqual(query.kwargs["range_selector"], dict(type="time_range", start_ns=80, end_ns=100))

    def test_empty_capture_is_an_error(self):
        nsight = Mock()
        nsight.call.side_effect = [dict(trace_id="t", trace_info=dict(main_device_index=0)), dict(records=[])]
        with self.assertRaisesRegex(RuntimeError, "No PathTracer"):
            inspect_trace(nsight, Path("empty.ngfx-gputrace"))
