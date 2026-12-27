"""Run the same C++ state machine as the server, without CUDA or model files."""
from pathlib import Path
import subprocess
import tempfile
import unittest


class TestThinkingGuard(unittest.TestCase):
    def test_decisions(self):
        root = Path(__file__).resolve().parents[1]
        with tempfile.TemporaryDirectory() as out:
            binary = str(Path(out) / "check-guard")
            subprocess.run(["c++", "-std=c++20", "-Wall", "-Wextra", "-Werror",
                            "-I", str(root / "engine"), str(root / "tests/test_thinking_guard.cpp"),
                            "-o", binary], check=True, timeout=60)
            subprocess.run([binary], check=True, timeout=10)
