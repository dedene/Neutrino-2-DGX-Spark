from dataclasses import replace
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from recovery_cases import new_cases
from recovery_choices import by_pair, decoded, describe, diagnose, paired_delta
from recovery_report import snapshot
from recovery_trials import Result


class ByteTokens:
    encode_ordinary = staticmethod(lambda s: list(s.encode()))
    decode = staticmethod(lambda ids: bytes(ids).decode())


class HeldOutPairs(unittest.TestCase):
    def setUp(self):
        self.items = [replace(x, group=("be", "nl")[k % 2], meta={"pair": k // 2})
                      for k, x in enumerate(new_cases()[:8])]

    def rows(self, hits):
        return {case.key: snapshot(Result("answer" if k in hits else "miss", 12., None, False, 100, False, "none", 10, 0, 0),
                                   dict(prompt_level_strict=int(k in hits), prompt_level_loose=int(k in hits)))
                for k, case in enumerate(self.items)}

    def test_paired_results_and_delta_keep_both_directions(self):
        old = self.rows([0, 2, 4])
        new = self.rows([0, 1, 3, 5, 6])
        r = describe(self.items, new, old)
        self.assertEqual((r["paired"]["pairs"], r["paired"]["both"], r["paired"]["gap_pp"]), (4, 1, -25.))
        self.assertEqual(r["change"]["delta_pp"], 25.)
        self.assertEqual(r["change"]["gained"], 2)
        self.assertEqual(r["change"]["both_same_total"], 2)
        self.assertEqual(r["groups"]["be"]["vs_archive"]["first_only"], 2)
        self.assertEqual(r["groups"]["nl"]["vs_archive"]["other_only"], 3)
        self.assertNotIn("strict95", r["total"])
        self.assertNotIn("finished_strict95", r["total"])
        self.assertEqual(r["paired"]["total"]["units"], 4)
        self.assertNotIn("answer", str(r))

    def test_missing_and_duplicate_pairs_fail(self):
        old = self.rows([1, 3])
        with self.assertRaises(ValueError):
            by_pair(self.items[1:], old)
        with self.assertRaises(ValueError):
            by_pair(self.items*2, old)
        with self.assertRaises(ValueError):
            paired_delta({1: {"be": 0, "nl": 1}}, {2: {"be": 0, "nl": 1}})

    def test_alarm_before_budget_keeps_unseen_successes_separate(self):
        repeated = diagnose("ABC" * 1400, ByteTokens(), True, 0)
        self.assertEqual([repeated[k] for k in ["silent_periodic", "early", "budget", "any_silent"]], [1]*4)
        correct = diagnose("ABC" * 400, ByteTokens(), False, 1)
        self.assertEqual((correct["early_visible"], correct["early_correct"], correct["budget_correct"]), (1, 1, 0))
        one_late = diagnose("".join(chr(33+i%90) if i%127 else "!" for i in range(3072)) + "X" * 1024, ByteTokens(), False, 1)
        self.assertEqual((one_late["budget_correct"], one_late["early_correct"]), (1, 0))
        self.assertEqual(diagnose("", ByteTokens(), False, 1)["either"], 0)

    def test_visible_parts_disjoint(self):
        msg = {"content": [{"type": "text", "text": "a"}, {"type": "reasoning", "reasoning": "b"},
                           {"type": "text", "text": "c"}]}
        sample = {"output": {"choices": [{"message": msg}]}}
        self.assertEqual(decoded(sample), ("ac", "b"))
        msg["content"] = "plain"
        self.assertEqual(decoded(sample), ("plain", ""))
