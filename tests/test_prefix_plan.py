"""Verify cache compatibility with the production C++ code on a CPU."""
from pathlib import Path
import subprocess
import tempfile
import unittest


class TestPrefixPlan(unittest.TestCase):
    def test_checkpoints(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as out:
            binary = str(Path(out) / "check-prefix")
            subprocess.run(["c++", "-std=c++20", "-Wall", "-Wextra", "-Werror",
                            "-I", str(root / "engine"), str(root / "tests/test_prefix_plan.cpp"),
                            "-o", binary], check=True, timeout=60)
            subprocess.run([binary], check=True, timeout=10)
