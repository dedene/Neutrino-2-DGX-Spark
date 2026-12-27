import contextlib
from io import StringIO
from dataclasses import replace
import json
from pathlib import Path
import random
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from check_cycles import first_alarm
from recovery_cases import new_cases
from recovery_report import snapshot
from recovery_trials import Result, body, choose_guard, main, retry_visible
from visible_loop import VisibleLoop


class Detection(unittest.TestCase):
    def test_fragment_boundaries_do_not_change_detection_or_retain_full_text(self):
        rng = random.Random(4242)
        intro = "".join(rng.choices("abc xyzéή", k=5000))
        for text in (intro, intro + "fietspad 🚉" * 800 + intro, "🦊" * 1024):
            raw = text.encode()
            wanted = first_alarm(raw, 4096, 512, len(raw))
            for step in (1, 39, 512, 4101, len(text)):
                detector = VisibleLoop()
                for i in range(0, len(text), step):
                    detector.feed(text[i:i + step])
                    self.assertLess(len(detector._tail), 4096)
                self.assertEqual(detector.feed(""), wanted)
        self.assertEqual(VisibleLoop().feed("🦊" * 1024), 4096)
        self.assertIsNone(VisibleLoop().feed("x" * 4095))
        self.assertIsNone(VisibleLoop().feed(("x" * 1024 + "y") * 4))


def item(text, hit=False, limit=False):
    result = Result(text, 3., 1., limit, 32768 if limit else 23, False, "none", 12, 0, 0)
    return snapshot(result, {"prompt_level_strict": int(hit), "prompt_level_loose": int(hit)})


class Retry(unittest.TestCase):
    def setUp(self):
        self.args = SimpleNamespace(seed=1234, width=4)
        self.cases = new_cases()[:3]
        self.a, self.b, self.c = [c.key for c in self.cases]
        baseline = {k: item("baseline") for k in (self.a, self.b, self.c)}
        first = {self.a: item("loop" * 1024, True), self.b: item("OK", True),
                 self.c: item("a" * 4096, False, True)}
        self.history = dict(archive=baseline, budget=first, cycle=first.copy())
        self.durations = dict(cycle=1., budget=2.)

    def test_selection_and_strict_improvement(self):
        self.assertEqual(choose_guard(self.history, self.durations), "cycle")
        self.history["cycle"][self.b] = item("cut", True, True)
        self.assertEqual(choose_guard(self.history, self.durations), "budget")
        self.history["archive"] = self.history["budget"]
        with patch("recovery_trials.run", side_effect=AssertionError):
            info = retry_visible(self.cases, self.history, self.durations, self.args)
        self.assertIsNone(info["guard_mode"])

    def test_retry_replaces_even_a_scored_hit_and_never_retries_twice(self):
        second = {self.a: item("repeated" * 512, False, True), self.c: item("success", True)}
        with patch("recovery_trials.run", return_value=(second, 3.)) as fire:
            info = retry_visible(self.cases, self.history, self.durations, self.args)
        fire.assert_called_once_with([self.cases[0], self.cases[2]], "cycle", self.args, retry=True)
        self.assertEqual(info["repeated_again"], 1)
        self.assertEqual(info["total"]["passed_finished"], 2)
        self.assertEqual(info["tokens_spent"], 32768 * 2 + 23 * 3)
        self.assertEqual(info["vs_guard"]["lost_finished"], 1)
        self.assertEqual(info["vs_guard"]["gained_finished"], 1)
        self.assertNotIn("repeatedrepeated", json.dumps(info))
        self.assertTrue(self.history["cycle"][self.a].passed)

    def test_no_alarm_skips_retry(self):
        for mode in ("budget", "cycle"):
            self.history[mode] = {k: item("ok", True) for k in (self.a, self.b, self.c)}
        with patch("recovery_trials.run", side_effect=AssertionError):
            info = retry_visible(self.cases, self.history, self.durations, self.args)
        self.assertEqual(info["requests"], 0)
        self.assertEqual(info["tokens_spent"], 69)

    def test_only_sampling_changes(self):
        for mode in ("budget", "cycle"):
            original = body(self.cases[0], mode, 1234)
            again = body(self.cases[0], mode, 1234, retry=True)
            self.assertEqual(again, dict(original, temperature=.6, repetition_penalty=1.05))
        with self.assertRaises(ValueError):
            body(self.cases[0], "server", 1234, retry=True)
        with contextlib.redirect_stderr(StringIO()), self.assertRaises(SystemExit):
            main(["--retry-visible", "--set", "new", "--modes", "server"])

    def test_comparison_finished_before_separate_retry_summary(self):
        baseline = item("baseline").grades
        cases = [replace(c, original=baseline, answer="baseline", empty=False,
                         length=23, meta={"instruction_id_list": ["test"]}) for c in self.cases]
        result = StringIO()
        runs = [(self.history[m], self.durations[m]) for m in ("budget", "cycle")]
        runs.append(({self.a: item("recover", True), self.c: item("miss")}, 7.))
        with patch("recovery_trials.load_cases", return_value=cases), \
                patch("recovery_trials.prepare_scorer"), patch("recovery_trials.score", return_value=baseline), \
                patch("recovery_trials.run", side_effect=runs) as call, contextlib.redirect_stdout(result):
            main(["fixture", "--retry-visible", "--set", "full", "--modes", "budget", "cycle"])
        self.assertEqual(call.call_count, 3)
        rows = [json.loads(row) for row in result.getvalue().splitlines()]
        self.assertEqual([row["mode"] for row in rows], ["budget", "cycle", "retry_visible"])
        self.assertEqual([row["total"]["limited"] for row in rows], [1, 1, 0])
        self.assertEqual(rows[2]["guard_mode"], "cycle")
        self.assertNotIn("looploop", result.getvalue())
