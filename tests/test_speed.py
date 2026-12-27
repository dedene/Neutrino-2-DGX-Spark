"""Check aggregate speed arithmetic and the flat function format of speed.py."""
from copy import deepcopy
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from check_speed import LIMIT, SIZES, correct_calls, expected_calls, summarize


def fixture():
    reply = {"content": "ok", "tool_calls": []}
    r = dict(usage_reported=True, prompt_tokens=13, completion_tokens=7, ttft_s=2,
             decode_s=3, wall_s=5, decode_tok_s=2, reply=reply)
    w = {k: {"runs": [deepcopy(r)], "decode_tok_s": 2} for k in LIMIT}
    calls = [{"name": name, "arguments": json.dumps(args)} for name, args in expected_calls(0)]
    w["tool_call"]["runs"][0]["reply"] = dict(content="", tool_calls=calls)
    p = {k: dict(runs=[deepcopy(r)], prompt_tokens=13, ttft_s=2, prefill_tok_s=6.5) for k in SIZES}
    c = {str(n): dict(wall_s=5, runs=[deepcopy(r) for _ in range(n)],
                      aggregate_tok_s=n*7/5) for n in (1, 4)}
    return dict(reps=1, think=True, workloads=w, prefill=p, concurrency=c, weighted_decode_tok_s=2)


class Speed(unittest.TestCase):
    def test_usage_and_ttft(self):
        s = fixture()
        w = s["workloads"]["code"]
        w["runs"][0].update(completion_tokens=10, decode_s=1, decode_tok_s=9, reply={})
        w["decode_tok_s"] = 9
        s["weighted_decode_tok_s"] = (4*6+9)/(4*3+1)
        result = summarize(s)
        self.assertAlmostEqual(result["weighted"], 33/13)
        self.assertAlmostEqual(result["x4"], 28/5)
        self.assertEqual(result["empty"], 1)
        self.assertEqual(result["correct_sets"], 1)
        self.assertNotIn("reply", str(result))

    def test_prefill_reports_spread_and_preserves_kit_ratio(self):
        s = fixture()
        s["reps"] = 3
        for slot in [*s["workloads"].values(), *s["prefill"].values()]:
            slot["runs"] = [deepcopy(slot["runs"][0]) for _ in range(3)]
        rows = s["prefill"]["32000"]["runs"]
        for row, tokens, latency in zip(rows, (12, 31, 13), (2, 4, 1)):
            row.update(prompt_tokens=tokens, ttft_s=latency, wall_s=latency + 3)
        result = summarize(s)
        self.assertEqual(result["ttft_min_32000"], 1)
        self.assertEqual(result["ttft_max_32000"], 4)
        self.assertEqual(result["ttft_32000"], 2)
        self.assertEqual(result["prefill_32000"], 6.5)
        self.assertNotEqual(result["prefill_32000"], 31 / 4)

    def test_rejects_missing_or_inconsistent_measurements(self):
        for section, key, field, value in (("concurrency", "4", "aggregate_tok_s", 700),
                                            ("workloads", "code", "decode_tok_s", None),
                                            ("prefill", "32000", "ttft_s", 5),
                                            ("workloads", "prose_nl", "runs", [])):
            s = fixture()
            s[section][key][field] = value
            with self.assertRaises((ValueError, TypeError)):
                summarize(s)
        s = fixture()
        s["prefill"]["8000"]["runs"][0]["usage_reported"] = False
        with self.assertRaises(ValueError):
            summarize(s)

    def test_tool_sets_allow_order_only(self):
        reply = fixture()["workloads"]["tool_call"]["runs"][0]["reply"]
        calls = reply["tool_calls"]
        calls.reverse()
        self.assertTrue(correct_calls(reply, 0))
        self.assertFalse(correct_calls(reply, 1))
        calls.append(calls[-1])
        self.assertFalse(correct_calls(reply, 0))
        calls.pop()
        calls[-1]["arguments"] = "["
        self.assertFalse(correct_calls(reply, 0))
