#!/usr/bin/env python3
"""Independent FlemBench validation. Read the closed r86 archive by default.

No GPU requests without explicit --mode. All raw data stay in memory.
"""
import argparse
from collections import Counter, defaultdict
import json
from pathlib import Path
import sys
from types import SimpleNamespace

from check_cycles import encoder, first_alarm, inspect_samples, suffix_start
from check_followup import check_choice, choices, grade, ratio_bounds
from check_quality import FATAL, counts, require
from compare_office import identity
from recovery_cases import Case
from recovery_report import compare, snapshot, summary, times
from recovery_trials import Result, run
from tool_matches import expand


def letter_score(case, answer):
    from inspect_ai.solver._multiple_choice import parse_answers
    state = SimpleNamespace(choices=case.meta["options"], output=SimpleNamespace(completion=answer))
    selected = parse_answers(state, False)
    hit = int(selected == {case.meta["target"]})
    return dict(prompt_level_strict=hit, prompt_level_loose=hit, unparsed=int(not selected))


def decoded(sample):
    attachments = sample.get("attachments") or {}
    parts = sample["output"]["choices"][0]["message"].get("content") or ""
    if isinstance(parts, str):
        return parts, ""
    visible = "".join(expand(p["text"], attachments) for p in parts if p["type"] == "text")
    hidden = "".join(expand(p.get("reasoning") or "", attachments)
                     for p in parts if p["type"] == "reasoning")
    return visible, hidden


def diagnose(hidden, enc, empty, hit):
    """Estimate from saved text, independently of the guard's live decisions."""
    ids = enc.encode_ordinary(hidden)
    require(enc.decode(ids) == hidden)
    alarm = first_alarm(ids, window=1024, step=128, limit=4095)
    capped = len(ids) >= 4096
    periodic = suffix_start(hidden.encode(), 4096) is not None
    return Counter(n=1, silent=int(empty), periodic=int(periodic), silent_periodic=int(empty and periodic),
                   early=int(alarm is not None), budget=int(capped), either=int(capped or alarm is not None),
                   early_visible=int(not empty and alarm is not None),
                   early_silent=int(empty and alarm is not None),
                   budget_visible=int(not empty and capped), budget_silent=int(empty and capped),
                   early_correct=int(hit and alarm is not None), budget_correct=int(hit and capped),
                   any_correct=int(hit and (capped or alarm is not None)),
                   any_silent=int(empty and (capped or alarm is not None)))


def cases_from_archive(root):
    if sys.version_info < (3, 14):
        import zipfile_zstd
    from inspect_ai.solver._multiple_choice import parse_answers
    tokenizer = encoder()
    data, targets, seen = {}, {}, set()
    observations = defaultdict(Counter)
    for sample in inspect_samples(root, "flembench"):
        rec = counts(sample)
        require(not any(rec[k] for k in FATAL) and not rec["calls"] and rec["requests"] == 1)
        event, = [e for e in sample["events"] if e["event"] == "model"]
        req = event["call"]["request"]
        require(req["temperature"] == 0 and req["seed"] == 1234 and req["max_tokens"] == 32768)
        require(req["extra_body"]["chat_template_kwargs"] == {"enable_thinking": True} and not req.get("tools"))
        user, reply = sample["messages"]
        require(user["role"] == "user" and reply["role"] == "assistant")
        prompt = expand(user["content"], sample.get("attachments") or {})
        require(isinstance(prompt, str) and sample["input"] in prompt and all(x in prompt for x in sample["choices"]))
        n = event["call"]["response"]["timings"]["prompt_tokens"]
        usage = event["output"]["usage"]
        require(n == usage["input_tokens"] + (usage.get("input_tokens_cache_read") or 0) and n > 0)

        visible, hidden = decoded(sample)
        empty = not visible.strip()
        require(bool(rec["last_empty"]) == empty)
        score, = sample["scores"].values()
        hit = int(score["value"] == "C")
        _, variety = grade("flembench", sample["metadata"], score["value"], empty)
        check_choice(sample, score, empty, targets, parse_answers)
        pair = sample["metadata"]["pair_id"]
        require((pair, variety) not in seen)
        seen.add((pair, variety))
        obs = diagnose(hidden, tokenizer, empty, hit)
        for k in ("all", variety):
            observations[k].update(obs)

        key = identity(sample, "flembench")
        timed = event["call"]["response"]["timings"]
        duration = timed["ttft_ms"]/1000 + timed["decode_tokens"]/timed["decode_tps"]
        case = Case(key, dict(prompt=prompt, pair=pair, target=targets[pair], options=sample["choices"]), n,
                    {"prompt_level_strict": hit}, visible, empty, bool(rec["last_capped"]),
                    bool(obs["periodic"]), rec["tokens"], duration, variety)
        require(key not in data and letter_score(case, visible)["prompt_level_strict"] == hit)
        data[key] = case
    require(len(data) == 788 and len(targets) == 394 and observations["be"]["n"] == observations["nl"]["n"] == 394)
    return [data[key] for key in sorted(data)], dict(observations)


def by_pair(cases, results):
    pairs = defaultdict(dict)
    for c in cases:
        row = pairs[c.meta["pair"]]
        require(c.group not in row and c.group in ("be", "nl"))
        row[c.group] = int(results[c.key].passed)
    require(all(set(x) == {"be", "nl"} for x in pairs.values()))
    return dict(pairs)


def paired_delta(before, after):
    """Use one independent unit per pair, even for the pooled change."""
    require(before.keys() == after.keys())
    diffs = [sum(after[k].values()) - sum(row.values()) for k, row in before.items()]
    p, lo, hi = ratio_bounds([(d+2, 4) for d in diffs])
    return dict(gained=sum(d > 0 for d in diffs), lost=sum(d < 0 for d in diffs),
                both_same_total=diffs.count(0), delta_pp=round(100*(2*p-1), 2),
                delta_pp95=[round(100*(2*x-1), 2) for x in (lo, hi)])


def describe(cases, results, reference=None):
    observed = reference is not None
    pairs = by_pair(cases, results)
    aggregate = summary(list(results.values()), observed)
    # The 788 rows come in pairs. Only report an interval based on 394 units.
    del aggregate["strict95"]
    del aggregate["finished_strict95"]
    data = dict(total=aggregate, paired=choices(pairs), groups={})
    if observed:
        data["change"] = paired_delta(by_pair(cases, reference), pairs)
        data["interventions"] = Counter(x.result.trigger for x in results.values())
        data["cycle_after"] = times(x.result.thinking for x in results.values() if x.result.trigger == "cycle")
    for group in ("be", "nl"):
        subset = [c for c in cases if c.group == group]
        latest = {c.key: results[c.key] for c in subset}
        info = summary(list(latest.values()), observed)
        if observed:
            earlier = {c.key: reference[c.key] for c in subset}
            info["vs_archive"] = compare(subset, earlier, latest)
        data["groups"][group] = info
    return data


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--mode", choices=["budget", "cycle"], help="also run new requests on the isolated server")
    parser.add_argument("--port", type=int, default=8894)
    args = parser.parse_args()
    args.width = 4
    args.seed = 1234
    cases, observations = cases_from_archive(args.archive)
    baseline = {}
    for c in cases:
        original = Result(c.answer, c.seconds, None, c.limited, c.length, c.loop, "none", 0, 0, 0)
        baseline[c.key] = snapshot(original, letter_score(c, c.answer))
    output = dict(archive=describe(cases, baseline), estimates=observations)
    if args.mode:
        latest, wall = run(cases, args.mode, args, scorer=letter_score)
        output.update(mode=args.mode, wall_seconds=round(wall, 2), trial=describe(cases, latest, baseline))
    print(json.dumps(output, sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        import traceback
        trace = ",".join(f"{frame.name}:{frame.lineno}" for frame in traceback.extract_tb(exc.__traceback__)[-5:])
        sys.exit(f"Recovery trial stopped ({type(exc).__name__}, {trace})")
