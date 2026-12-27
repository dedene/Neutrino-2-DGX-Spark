from dataclasses import replace
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from context import Measurement, prompt_id, summarize, workload
from context_report import paired


def examples():
    for width in (1, 4):
        h = prompt_id([workload(4, width, i, 0, 512) for i in range(width)])
        for replay in (False, True):
            ms = Measurement(0., .3, 5.3, 5.31, 400, 399 if replay else 0, 512, None, True)
            group = [replace(ms, start=.0007*i, first=.3+.1*i) for i in range(width)]
            stats = summarize(group)
            yield dict(lines=4, repeat=1, replay=replay, limit=512, prompt_id=h,
                       **{k: round(v, 4) if type(v) is float else v for k, v in stats.items()})


class Reports(unittest.TestCase):
    def test_comparison(self):
        rows = list(examples())
        a, b = paired(dict(a=rows, b=rows[::-1]), [4], 1, 512).values()
        self.assertEqual(a, b)
        self.assertIsNone(a[0]["min_visible_s"])
        self.assertEqual([r["full_replays"] for r in a], [0, 1, 0, 1])
        self.assertEqual(a[-1]["requests"], 4)
        self.assertEqual(a[-1]["all_started_s"]["median"], .6)
        self.assertEqual(a[-1]["output_per_s"]["median"], 408.8)

    def test_bad_rows(self):
        rows = list(examples())
        for patch in (dict(prompt_id="wrong"), dict(output_per_s=10), dict(visible=1),
                      dict(min_prompt=500), dict(output=1), dict(replay=True),
                      dict(wall_s=float("nan")), dict(input=0), dict(limit=1024)):
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                paired(dict(first=rows, second=[dict(rows[0], **patch), *rows[1:]]), [4], 1, 512)
        with self.assertRaises(ValueError):
            paired(dict(a=rows[:-1]), [4], 1, 512)

    def test_strict_fresh_comparison_checks_warmth_and_request_identity(self):
        cold, warm, other, _ = examples()

        def compare(row):
            return paired(dict(a=[cold], b=[row]), [4], 1, 512, widths=[1], fresh_only=True)

        result = compare(cold)["a"][0]
        self.assertEqual((result["requests"], result["cached"]), (1, 0))
        with self.assertRaisesRegex(ValueError, "cached tokens"):
            compare(dict(warm, replay=False))
        with self.assertRaisesRegex(ValueError, "prompt mismatch"):
            compare(dict(cold, prompt_id=other["prompt_id"]))
        with self.assertRaisesRegex(ValueError, "unexpected group"):
            compare(other)

    def test_vendor_can_report_every_prompt_token_reused(self):
        cold, warm, *_ = examples()
        all_cached = dict(warm, cached=400, input=0, input_per_s=0, min_cached=400, max_uncached=0)
        out = paired({"vendor": [cold, all_cached]}, [4], 1, 512, widths=[1])
        self.assertEqual(out["vendor"][1]["full_replays"], 1)
        for field in (dict(cached=401), dict(max_uncached=1), dict(min_cached=399),
                      dict(input_per_s=42)):
            with self.assertRaises(ValueError):
                paired({"vendor": [cold, dict(all_cached, **field)]}, [4], 1, 512, widths=[1])

    def test_one_pass_keeps_reported_cache_and_checks_request_hash(self):
        cold, warm, *_ = examples()
        first = dict(warm, replay=False)
        out = paired({"a": [cold], "b": [first]}, [4], 1, 512, widths=[1], one_pass=True)
        self.assertEqual(out["b"][0]["cached"], 399)
        with self.assertRaises(ValueError):
            paired({"a": [first]}, [4], 1, 512, widths=[1], fresh_only=True, one_pass=True)
        for row in (warm, dict(first, prompt_id="wrong")):
            with self.assertRaises(ValueError):
                paired({"b": [row]}, [4], 1, 512, widths=[1], one_pass=True)


if __name__ == "__main__":
    unittest.main()
