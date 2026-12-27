"""Offline checks for the binary comparison between native builds."""
import argparse
from io import BytesIO
from pathlib import Path
import sys
import tempfile
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from compare_prefill import compare, dimensions, same_bytes, source_tree


class TestPair(unittest.TestCase):
    def test_select_unambiguous_build(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp).resolve()
            with self.assertRaises(ValueError):
                source_tree(root)
            a, b = root / "source.a", root / "source.b"
            for tree in (a, b):
                for name in ("src/n2_engine.h", "build/image.o"):
                    f = tree / name
                    f.parent.mkdir(parents=True)
                    f.touch()
                if tree == a:
                    self.assertEqual(source_tree(root), a)
            with self.assertRaises(ValueError):
                source_tree(root)
            self.assertEqual(source_tree(b), b)

    def test_dimensions(self):
        self.assertEqual(dimensions("28905,4096"), (28905, 4096))
        for bad in ("40,32", "70,76", "4097,4097", "131041,256", "80,0", "16", "one,two"):
            with self.assertRaises(argparse.ArgumentTypeError):
                dimensions(bad)

    def test_region_mismatch_does_not_shift_next_region(self):
        data = bytes((1 << 20) + 56)
        a, b = BytesIO(data + b"ab"), BytesIO(b"x" + data[1:] + b"ab")
        self.assertFalse(same_bytes(a, b, len(data)))
        self.assertTrue(same_bytes(a, b, 2))

    @patch.multiple("compare_prefill", PASSES=1, TOP=1, VOCAB=1, ROWS=1)
    def test_routes_and_logits_checked_separately(self):
        data = b"12345678"
        for other, expected in ((data, (True, True)), (b"12435678", (False, True)),
                                (b"1234A678", (True, False))):
            self.assertEqual(compare([BytesIO(data), BytesIO(other)], 1), expected)
        for other in (data[:-1], data + b"x"):
            with self.assertRaises(ValueError):
                compare([BytesIO(data), BytesIO(other)], 1)
