"""Offline checks for parallel diagnostic timings and SSE accounting."""
from dataclasses import replace
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch
from threading import Barrier

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from context import Measurement, request, summarize, workload


class Context(unittest.TestCase):
    def test_prefill_accounts_for_cache_and_stragglers(self):
        a = Measurement(0, 1, 3, 5, 400, 40, 121, 2.5, False)
        b = Measurement(.1, 2, 4, 4.5, 380, 20, 91, None, True)
        values = summarize([a, b])
        self.assertEqual(values["input_per_s"], 360)
        self.assertEqual(values["output_per_s"], 70)
        self.assertEqual(values["aggregate_per_s"], 212/5)
        self.assertEqual(values["ttft_spread_s"], 1)
        self.assertEqual(values["first_s"], 1)
        self.assertEqual(values["max_uncached"], 360)
        self.assertEqual(summarize([replace(a, cached=400)])["input_per_s"], 0)
        with self.assertRaises(ValueError):
            summarize([replace(a, prompt=0, cached=0)])
        self.assertEqual(values["min_cached"], 20)
        self.assertEqual(values["min_stream_per_s"], 45)
        self.assertEqual(values["max_stream_per_s"], 60)
        self.assertEqual(values["visible"], 1)
        self.assertEqual(values["min_visible_s"], 2.5)
        self.assertEqual(values["max_visible_s"], 2.5)
        self.assertIsNone(summarize([b])["min_visible_s"])
        self.assertIsNone(summarize([b])["max_visible_s"])
        self.assertAlmostEqual(summarize([a, replace(b, first_visible=3.5)])["max_visible_s"], 3.4)
        self.assertEqual(values["at_limit"], 1)
        for bad in [replace(a, cached=401), replace(b, first=4), replace(a, output=1),
                    replace(a, first_visible=0.1), replace(a, first_visible=4.)]:
            with self.assertRaises(ValueError):
                summarize([bad])

    def test_reproducible_tasks_with_different_prefixes(self):
        jobs = [workload(7, 4, i, 0, 512) for i in range(4)]
        self.assertEqual(jobs, [workload(7, 4, i, 0, 512) for i in range(4)])
        self.assertEqual(len({j["messages"][0]["content"] for j in jobs}), 4)
        self.assertFalse(any("tools" in j for j in jobs))

    @patch("context.http.client.HTTPConnection")
    def test_stream_timing_and_privacy(self, conn):
        response = conn.return_value.getresponse.return_value
        response.status = 200
        response.getheader.return_value = "text/event-stream"
        def event(obj):
            return b"data: " + json.dumps(obj).encode() + b"\n"
        usage = {"prompt_tokens": 400, "prompt_tokens_details": {"cached_tokens": 4}, "completion_tokens": 11}
        events = [b": reading\n", event({"choices": [{"delta": {"role":"assistant"}}]}),
                  event({"choices": [{"delta":{"reasoning_content":"synthetic-marker"}}]}),
                  event({"choices": [{"delta":{"content":"visible-marker"}, "finish_reason":"stop"}]}),
                  event({"usage":usage}), b"data: [DONE]\n"]
        response.__iter__.return_value = events
        with patch("context.perf_counter", side_effect=[2, 3, 4, 5]):
            row = request(8888, {}, Barrier(1))
        self.assertEqual(row, Measurement(2, 3, 4, 5, 400, 4, 11, 4, False))
        self.assertNotIn("marker", str(row))
        response.__iter__.return_value = events[:-1]
        with self.assertRaises(RuntimeError):
            request(8888, {}, Barrier(1))
        self.assertEqual(conn.return_value.close.call_count, 2)
