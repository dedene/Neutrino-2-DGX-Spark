from pathlib import Path
import json
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from check_cache import passed, run


class Fixture:
    def __init__(self, shift=0):
        self.calls = 0
        self.shift = shift

    def complete(self, messages, **options):
        assert options["reasoning_effort"] == "medium"
        size = 40 + sum(messages[1]["content"].count(x) for x in (" red", " blue"))
        if len(messages) == 4:
            size += 23
        if size == 1024:
            size += self.shift
        cached = [0, 0, 0, 8499, 8222, 30, 0, 0, 1022, 1023][self.calls]
        self.calls += 1
        return ({"content": "test-text", "reasoning_content": "private-fixture"}, "stop",
                {"completion_tokens": 23, "prompt_tokens": size, "prompt_tokens_details": {"cached_tokens": cached}})


class CacheProbe(unittest.TestCase):
    def test_usage_and_isolation(self):
        server = Fixture()
        report = run(server)
        self.assertEqual(server.calls, 10)
        self.assertTrue(passed(report))
        for field in ("repeat_cached", "continuation_cached", "upper_repeat_cached",
                      "lower_repeat_cached", "same_threshold", "same_long", "same_short"):
            self.assertFalse(passed(dict(report, **{field: 0})))
        self.assertFalse(passed(dict(report, upper_cached=29)))
        self.assertFalse(passed(dict(report, continuation_cached=8221)))
        self.assertNotIn("private-fixture", json.dumps(report))
        self.assertNotIn("test-text", json.dumps(report))

    def test_tokenizer_drift(self):
        with self.assertRaises(ValueError):
            run(Fixture(1))
