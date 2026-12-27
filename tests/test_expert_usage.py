from array import array
from collections import Counter
from io import BytesIO
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from expert_usage import add_group, analyze, log_input


class ExpertUsage(unittest.TestCase):
    def test_log_input(self):
        a = log_input(4096)
        self.assertIn(b"All records are simulated.", a)
        self.assertEqual(a.count(b"GET /catalog/"), 1100)
        self.assertEqual(a, log_input(28920))
        self.assertGreater(len(log_input(131040)), len(a))

    def test_sizes_and_ceiling(self):
        counts = Counter()
        add_group(counts, {0: 32, 1: 33}, [10, 20])
        self.assertEqual(dict(counts), dict(groups=1, active=2, tiles=3, assignments=65, partial=1,
                                            payload=30, repeated=50))
        with self.assertRaises(ValueError):
            add_group(counts, {2: 1}, [10, 20])

    @patch.multiple("expert_usage", PASSES=1, TOP=2, VOCAB=1, ROWS=1)
    def test_strip_cost_and_padding(self):
        # The 33 assignments for experts 2 and 3 span a 1,024 boundary.
        # The second projection must reread all four sets of weights.
        ids = [0, 1] * 1008 + [2, 3] * 33 + [0, 1] * 15
        report = analyze(BytesIO(array("I", ids).tobytes() + bytes(4)), [([4]*4, [2]*4)], 1056, 1056)
        self.assertEqual(report["dn"]["groups"], 2)
        self.assertEqual(report["gu"]["groups"], 1)
        self.assertEqual(report["dn"]["active_per_group"], 4)
        self.assertEqual(report["dn"]["tiles"], 70)
        self.assertEqual(report["dn_if_full_chunk"]["tiles"], 68)
        self.assertEqual(report["gu"]["partial"], 4)
        self.assertEqual(report["gu"]["tiles40"], 54)
        self.assertEqual(report["dn"]["tiles40"], 0)
        self.assertAlmostEqual(report["gu"]["occupancy_pct"], 100*2112/(54*40), places=3)
        data = BytesIO(array("I", ids).tobytes() + bytes(4))
        legacy = analyze(data, [([4]*4, [2]*4)], 1056, 1056, legacy_gu=True)
        self.assertEqual(legacy["gu"]["tiles40"], 0)
        self.assertAlmostEqual(legacy["gu"]["occupancy_pct"], 100*66/68, places=3)

    @patch.multiple("expert_usage", PASSES=1, TOP=2, VOCAB=1, ROWS=1)
    def test_partial_chunk_keeps_32_entry_tiles(self):
        data = BytesIO(array("I", [0, 1] * 3072).tobytes() + bytes(4))
        result = analyze(data, [([4]*2, [2]*2)], 3072, 2048)
        self.assertEqual(result["gu"]["tiles40"], 104)
        self.assertEqual(result["gu"]["tiles"], 104 + 64)
        self.assertAlmostEqual(result["gu"]["occupancy_pct"], 100*6144/(104*40+64*32), places=3)

    @patch.multiple("expert_usage", PASSES=1, TOP=2, VOCAB=1, ROWS=1)
    def test_incomplete_sample_or_duplicate_experts(self):
        for ids, tail in (([0, 1], 0), ([0, 0], 4), ([0, 1], 8)):
            f = BytesIO(array("I", ids*128).tobytes() + bytes(tail))
            with self.assertRaises(ValueError):
                analyze(f, [([2]*2, [1]*2)], 128, 128)
