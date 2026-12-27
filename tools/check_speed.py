"""Recalculate the kit's speed summary. Never print model text or tool arguments."""
import argparse
from collections import Counter
import json
import math
from pathlib import Path
from statistics import median

# Order within each category is fixed by the pinned speed.py workloads.
LIMIT = dict(code=512, prose_en=512, prose_nl=512, tool_call=256, long_context=384)
SIZES = ("1000", "8000", "32000")
TOOLS = (
    (("Ghent", "Antwerp"), "tomorrow", "Brussels", "Lisbon", "2026-11-14"),
    (("Leuven", "Bruges"), "today", "Amsterdam", "Rome", "2026-12-02"),
    (("Liège",), "tomorrow", "Brussels", "Berlin", "2027-01-09"),
    (("Mechelen", "Namur"), "tomorrow", "Paris", "Madrid", "2026-11-28"),
)


def expected_calls(i):
    cities, day, origin, destination, date = TOOLS[i]
    return [("get_weather", dict(city=c, day=day)) for c in cities] + [
        ("search_flights", dict(origin=origin, destination=destination, date=date))]


def correct_calls(reply, i):
    def canonical(pairs):
        return Counter((name, json.dumps(args, sort_keys=True)) for name, args in pairs)
    try:
        # speed.py assembles streamed tool deltas into flat dictionaries.
        calls = reply.get("tool_calls") or []
        return canonical((f["name"], json.loads(f["arguments"])) for f in calls) == canonical(expected_calls(i))
    except (ValueError, KeyError, TypeError):
        return False


def require(ok):
    if not ok:
        raise ValueError("invalid or incomplete speed measurement")


def check_run(r):
    require(r["usage_reported"] is True)
    for k in ("prompt_tokens", "completion_tokens"):
        require(type(r[k]) is int and r[k] > 0)
    for k in ("ttft_s", "wall_s", "decode_s"):
        require(math.isfinite(r[k]) and r[k] >= 0)
    require(0 < r["ttft_s"] <= r["wall_s"] and r["decode_s"] <= r["wall_s"])
    rate = r["decode_tok_s"]
    if r["decode_s"] and r["completion_tokens"] > 1:
        require(math.isclose(rate, (r["completion_tokens"] - 1) / r["decode_s"]))
    else:
        require(rate is None)


def summarize(s):
    n = s["reps"]
    require(type(n) is int and 1 <= n <= len(TOOLS) and type(s["think"]) is bool)
    require(set(s["workloads"]) == set(LIMIT) and set(s["prefill"]) == set(SIZES))
    require(set(s["concurrency"]) == {"1", "4"})
    values = {"thinking": s["think"], "reps": n}
    all_tasks = []
    for name, cap in LIMIT.items():
        w = s["workloads"][name]
        rows = w["runs"]
        require(len(rows) == n)
        for r in rows:
            check_run(r)
            require(r["completion_tokens"] <= cap)
            all_tasks.append((r, cap))
        rates = [r["decode_tok_s"] for r in rows if r["decode_tok_s"] is not None]
        require(math.isclose(median(rates), w["decode_tok_s"]) if rates else w["decode_tok_s"] is None)
        values[name] = w["decode_tok_s"]
    timed = [r for r, _ in all_tasks if r["decode_tok_s"]]
    require(bool(timed))
    weighted = sum(r["completion_tokens"] - 1 for r in timed) / sum(r["decode_s"] for r in timed)
    require(math.isclose(weighted, s["weighted_decode_tok_s"]))
    values.update(weighted=weighted, timed=len(timed), attempts=len(all_tasks),
                  output=sum(r["completion_tokens"] for r, _ in all_tasks),
                  at_limit=sum(r["completion_tokens"] == cap for r, cap in all_tasks),
                  empty=sum(not ((r["reply"].get("content") or "").strip() or r["reply"].get("tool_calls"))
                            for r, _ in all_tasks))
    tools = s["workloads"]["tool_call"]["runs"]
    values["calls"] = sum(len(r["reply"].get("tool_calls") or []) for r in tools)
    values["expected_calls"] = sum(len(expected_calls(i)) for i in range(n))
    values["correct_sets"] = sum(correct_calls(r["reply"], i) for i, r in enumerate(tools))
    for k in SIZES:
        slot = s["prefill"][k]
        require(len(slot["runs"]) == n)
        for r in slot["runs"]:
            check_run(r)
        tokens = median(r["prompt_tokens"] for r in slot["runs"])
        times = [r["ttft_s"] for r in slot["runs"]]
        ttft = median(times)
        require(tokens == slot["prompt_tokens"] and math.isclose(ttft, slot["ttft_s"]))
        require(math.isclose(tokens / ttft, slot["prefill_tok_s"]))
        values["prefill_" + k] = tokens / ttft
        values["prompt_" + k] = tokens
        values["ttft_" + k] = ttft
        values["ttft_min_" + k] = min(times)
        values["ttft_max_" + k] = max(times)
    for k in ("1", "4"):
        c = s["concurrency"][k]
        require(len(c["runs"]) == int(k) and c["wall_s"] > 0)
        for r in c["runs"]:
            check_run(r)
        rate = sum(r["completion_tokens"] for r in c["runs"]) / c["wall_s"]
        require(math.isclose(c["aggregate_tok_s"], rate))
        values["x" + k] = rate
        values["x" + k + "_tokens"] = sum(r["completion_tokens"] for r in c["runs"])
    return values


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--json", action="store_true")
    args = parser.parse_args()
    for i, run in enumerate(args.runs, 1):
        try:
            require(bool(json.loads((run / "done.json").read_text())["speed"]))
            values = summarize(json.loads((run / "speed.json").read_text()))
        except (ValueError, KeyError, TypeError, OSError, ZeroDivisionError, AttributeError) as err:
            parser.error(f"run {i}: invalid speed archive ({type(err).__name__})")
        summary = {k: round(v, 2) if isinstance(v, float) else v for k, v in values.items()}
        if args.json:
            print(json.dumps(summary, allow_nan=False))
        else:
            print(f"run {i}", " ".join(f"{k}={v}" for k, v in summary.items()))


if __name__ == "__main__":
    main()
