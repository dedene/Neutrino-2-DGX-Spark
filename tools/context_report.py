#!/usr/bin/env python3
"""Check reproducibility of paired context.py groups.

Provide one JSONL per configuration. Only aggregate times and counts are
printed. Prefix replay is an attempted cache hit, not a guarantee of one.
"""
import argparse
from collections import defaultdict
import json
import math
from pathlib import Path
from statistics import median

from context import prompt_id, workload


def require(ok, reason):
    if not ok:
        raise ValueError(reason)


def validate(r):
    n, limit = r["n"], r["limit"]
    require(type(r["replay"]) is bool and all(type(r[k]) is int and r[k] >= 0 for k in (
        "n", "limit", "lines", "repeat", "min_prompt", "max_prompt", "cached", "input",
        "min_cached", "max_uncached", "output", "at_limit", "visible")), "invalid counts")
    require(n in (1, 4) and 16 <= limit <= 4096 and 1 <= r["repeat"] <= 50
            and 1 <= r["lines"] <= 3000, "invalid dimensions")
    total = r["input"] + r["cached"]
    require(1 <= r["min_prompt"] <= r["max_prompt"]
            and n*r["min_prompt"] <= total <= n*r["max_prompt"]
            and r["min_cached"] <= r["min_prompt"] and n*r["min_cached"] <= r["cached"]
            and r["max_uncached"] >= r["min_prompt"] - r["min_cached"]
            and r["max_uncached"] <= min(r["max_prompt"], r["input"])
            and n*r["max_uncached"] >= r["input"], "invalid input or cache counts")
    require(n < r["output"] <= n*limit and r["visible"] <= n and r["at_limit"] <= n
            and r["at_limit"]*limit + 2*(n-r["at_limit"]) <= r["output"], "invalid output counts")

    def valid(*names):
        return all(type(r[k]) in (int, float) and math.isfinite(r[k]) and r[k] >= 0 for k in names)

    require(valid("wall_s", "first_s", "all_started_s", "ttft_spread_s", "decode_span_s",
                  "min_stream_per_s", "max_stream_per_s")
            and r["first_s"] <= r["all_started_s"] <= r["wall_s"]
            and r["min_stream_per_s"] <= r["max_stream_per_s"]
            and abs(r["first_s"] + r["ttft_spread_s"] - r["all_started_s"]) <= .00016
            and r["first_s"] + r["decode_span_s"] <= r["wall_s"] + .00016, "invalid timing")
    if r["visible"]:
        require(valid("min_visible_s", "max_visible_s")
                and r["min_visible_s"] <= r["max_visible_s"] <= r["wall_s"], "invalid visible time")
    else:
        require(r["min_visible_s"] is r["max_visible_s"] is None, "missing visible count")
    for rate, span, expected in (("input_per_s", "all_started_s", r["input"]),
                                 ("output_per_s", "decode_span_s", r["output"]-n),
                                 ("aggregate_per_s", "wall_s", r["output"])):
        # Both factors in the log are rounded to the closest 0.0001.
        require(valid(rate) and abs(r[rate]*r[span] - expected) <= .000051*(1+r[rate]+r[span]),
                "inconsistent token rate")


def summarize(items):
    def stats(key):
        data = [r[key] for r in items if r[key] is not None]
        if data:
            return dict(median=median(data), low=min(data), high=max(data), count=len(data))

    totals = {k: sum(row[k] for row in items) for k in ("input", "cached", "output", "at_limit", "visible")}
    metrics = {k: stats(k) for k in ("first_s", "all_started_s", "ttft_spread_s", "min_visible_s",
               "max_visible_s", "min_stream_per_s", "max_stream_per_s", "input_per_s", "output_per_s",
               "aggregate_per_s", "decode_span_s", "wall_s")}
    return dict(groups=len(items), requests=sum(row["n"] for row in items),
                min_prompt=min(r["min_prompt"] for r in items), max_prompt=max(r["max_prompt"] for r in items),
                max_uncached=max(r["max_uncached"] for r in items),
                min_cached=min(r["min_cached"] for r in items),
                full_replays=sum(r["replay"] and r["max_uncached"] <= 1 for r in items),
                **totals, **metrics)


def paired(runs, lines, reps, limit, widths=(1, 4), fresh_only=False, one_pass=False):
    require(not (one_pass and fresh_only), "conflicting cache checks")
    states = (False,) if fresh_only or one_pass else (False, True)
    wanted = {(size, n, repeat, replay) for size in lines for n in widths
              for repeat in range(1, reps+1) for replay in states}
    require(wanted and runs, "empty comparison")
    by_prompt = {}
    out = {}
    for name, run in runs.items():
        seen, buckets = set(), defaultdict(list)
        for row in run:
            validate(row)
            if fresh_only:
                require(row["cached"] == 0, "cached tokens in fresh-only run")
            size, n, repeat, replay = key = tuple(row[k] for k in ("lines", "n", "repeat", "replay"))
            require(key in wanted and key not in seen and limit == row["limit"], "duplicate or unexpected group")
            seen.add(key)
            signature = (row["prompt_id"], row["min_prompt"], row["max_prompt"], row["input"] + row["cached"])
            if key[:3] not in by_prompt:
                group = [workload(size, n, i, repeat-1, limit) for i in range(n)]
                require(prompt_id(group) == row["prompt_id"], "unexpected input")
                by_prompt[key[:3]] = signature
            require(signature == by_prompt[key[:3]], "prompt mismatch")
            buckets[(size, n, replay)].append(row)
        require(seen == wanted, "missing groups")
        out[name] = [dict(lines=size, n=n, replay=replay, **summarize(items))
                     for (size, n, replay), items in sorted(buckets.items())]
    return out


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("logs", type=Path, nargs="+")
    parser.add_argument("--lines", type=int, nargs="+", default=[4, 948])
    parser.add_argument("--width", type=int, nargs="+", choices=(1, 4), default=[1, 4])
    kind = parser.add_mutually_exclusive_group()
    kind.add_argument("--fresh-only", action="store_true",
                      help="expect no replays and fail on any cached token")
    kind.add_argument("--one-pass", action="store_true",
                      help="compare distinct requests and retain reported cache counts, without claiming cold prefill")
    parser.add_argument("--reps", type=int, default=3)
    parser.add_argument("--limit", type=int, default=512)
    args = parser.parse_args()
    try:
        require(1 <= args.reps <= 50, "invalid repetitions")
        runs = {p.stem: list(map(json.loads, p.read_text().splitlines())) for p in args.logs}
        require(len(runs) == len(args.logs), "use distinct log names")
        report = paired(runs, args.lines, args.reps, args.limit, args.width, args.fresh_only, args.one_pass)
        print(json.dumps(report, allow_nan=False))
    except (ValueError, KeyError, TypeError, OSError, OverflowError) as error:
        parser.error(f"context comparison failed ({type(error).__name__})")


if __name__ == "__main__":
    main()
