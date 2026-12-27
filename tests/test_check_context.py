"""Offline checks for long-context grading. No endpoint required."""
import contextlib
import io
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from check_context import cases, compare, evaluate, grade


def event(args, name="create_event"):
    return {"id": "test", "function": {"name": name, "arguments": json.dumps(args)}}


class ContextCases(unittest.TestCase):
    def setUp(self):
        self.items = list(cases(40, 0))

    def test_paired_prompts_use_distinct_histories(self):
        self.assertEqual(self.items, list(cases(40, 0)))
        self.assertNotEqual(self.items, list(cases(40, 1)))
        self.assertEqual(len({case.question.splitlines()[0] for case in self.items}), 4)
        self.assertTrue(all(len(item.question.splitlines()) >= 43 for item in self.items))

    def test_visible_only_and_not_truncated(self):
        for case in self.items[:2]:
            ok = {"content": case.expected}
            self.assertEqual(grade(case, ok, "stop"), "ok")
            self.assertEqual(grade(case, ok, "length"), "limit")
            self.assertEqual(grade(case, {"reasoning": case.expected}, "stop"), "empty")
            self.assertEqual(grade(case, {"content": case.expected+"0"}, "stop"), "text")

    def test_fields_name_and_call_count(self):
        task = self.items[2]
        good = event(task.expected)
        for calls, expected in (([good], "ok"), ([good, good], "call_count"),
                                ([event({})], "arguments"),
                                ([event(task.expected, "other")], "wrong_tool"),
                                ([event({**task.expected, "other": 1})], "arguments"),
                                ([{"function": {"arguments": "{"}}], "invalid_call")):
            self.assertEqual(grade(task, {"tool_calls": calls}, "tool_calls"), expected)

    def test_negative_rejects_call_even_with_correct_text(self):
        case = self.items[-1]
        msg = {"content": case.expected}
        self.assertEqual(grade(case, msg, "stop"), "ok")
        msg["tool_calls"] = [event({})]
        self.assertEqual(grade(case, msg, "tool_calls"), "extra_call")

    def test_aggregate_only(self):
        class Fake:
            def __init__(self, n):
                self.n = n

            def complete(self, *args, **kwargs):
                return {"content": "not for display"}, "stop", {"prompt_tokens": self.n}

        out = io.StringIO()
        with contextlib.redirect_stdout(out):
            compare(Fake(31), Fake(31), [20], 1)
            with self.assertRaises(ValueError):
                compare(Fake(31), Fake(32), [20], 1)
        self.assertIn("prompts=4", out.getvalue())
        self.assertNotIn("not for display", out.getvalue())

    def test_one_server_runs_each_case_once_and_only_reports_counts(self):
        requests = []

        class Fake:
            def complete(self, messages, **options):
                requests.append(messages)
                return {"content": "not for display"}, "stop", {"prompt_tokens": 40 + len(requests)}

        stats = evaluate(Fake(), [10, 30], 2)
        self.assertEqual(len(requests), 16)
        self.assertEqual(stats["total"], {"text": 12, "call_count": 4})
        self.assertEqual(stats["by_task"]["calendar"], {"call_count": 4})
        self.assertEqual(stats["by_size"][0]["prompts"], 8)
        self.assertEqual(stats["by_size"][1]["min_tokens"], 49)
        self.assertEqual(stats["by_size"][1]["max_tokens"], 56)
        self.assertNotIn("not for display", json.dumps(stats))
        self.assertNotIn("NOTICE", json.dumps(stats))
