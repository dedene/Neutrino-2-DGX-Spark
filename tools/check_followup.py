#!/usr/bin/env python3
"""Check completed Dutch or simulated mailbox archives, returning aggregates only."""
import argparse
from collections import Counter, defaultdict
import json
import math
from pathlib import Path
import re
from statistics import median
import sys
from types import SimpleNamespace
from zipfile import ZipFile

from check_quality import FATAL, counts, require
from compare_office import identity, interval, paired, verify_limits
from tool_matches import expand, tool_stats


# Cases, epochs per case, kit limit. References must use the same test set.
PLAN = {"nl_tools": (400, 1, 400), "nl_ifeval": (524, 1, None),
        "flembench": (788, 1, None), "office_nl": (115, 3, None)}


def ratio_bounds(items):
    """Approximate 95% limits with one independent unit per prompt, pair or scenario."""
    n = len(items)
    require(n > 1 and all(0 <= k <= m and m > 0 for k, m in items))
    trials = sum(m for _, m in items)
    p = sum(k for k, _ in items) / trials
    variance = sum((k - p*m)**2 for k, m in items) * n / (n-1)
    if variance > 0:
        margin = 1.96 * math.sqrt(variance) / trials
    elif p in (0., 1.) and len({m for _, m in items}) == 1:
        # All units passed or all failed. Bound the probability of an
        # entire unit doing so. This also covers its mean hit fraction.
        lower = .025 ** (1/n)
        return (p, lower, 1.) if p else (p, 0., 1.-lower)
    else:
        # A constant fraction does not imply a known population mean.
        # Weighted Hoeffding bound with fixed denominators.
        margin = math.sqrt(.5 * math.log(40) * sum((m/trials)**2 for _, m in items))
    return p, max(0., p-margin), min(1., p+margin)


def cluster_ratio(items):
    p, lo, hi = ratio_bounds(items)
    return dict(pct=round(p*100, 2), units=len(items),
                pct95=[round(100*x, 2) for x in (lo, hi)])


def choices(pairs):
    require(pairs and all(set(x) == {"be", "nl"} for x in pairs.values()))
    table = Counter((x["be"], x["nl"]) for x in pairs.values())
    be, nl = table[1, 0], table[0, 1]
    n = len(pairs)
    p = paired({i: (i, x["be"]) for i, x in pairs.items()},
               {i: (i, x["nl"]) for i, x in pairs.items()})
    # Each difference is -1, 0 or 1. Rescale to [0,1] before estimating
    # the standard error across the 394 pairs. Use the exact test for p.
    _, low, high = ratio_bounds([(1+x["be"]-x["nl"], 2) for x in pairs.values()])
    return dict(pairs=n, both=table[1, 1], neither=table[0, 0], be_only=be, nl_only=nl,
                gap_pp95=[round(100*(2*v-1), 2) for v in (low, high)],
                gap_pp=round(100*(be-nl)/n, 2), p=p["mcnemar_exact"],
                total=cluster_ratio([(x["be"]+x["nl"], 2) for x in pairs.values()]))


def grade(suite, meta, value, empty):
    if suite == "nl_ifeval":
        n = len(meta["instruction_id_list"])
        require(n > 0 and n == value["num_instructions"])
        stats = Counter(instructions=n)
        for mode, name in (("strict", "ok"), ("loose", "loose")):
            hits = value["inst_level_" + mode]
            require(type(hits) is int and 0 <= hits <= n and value["prompt_level_" + mode] == (n == hits))
            stats[mode + "_hits"] = hits
            stats[name] = int(n == hits)
        return stats, "empty" if empty else "visible"
    if suite == "nl_tools":
        group = meta["category_name"]
        require(group in ("simple_python", "multiple", "parallel", "parallel_multiple") and value in (0, 1))
        return Counter(ok=int(value)), group
    require(suite == "flembench" and meta["variety"] in ("be", "nl"))
    require(value == "N" if empty else value in ("C", "I"))
    return Counter(ok=int(value == "C")), meta["variety"]


def check_choice(sample, score, empty, targets, parse):
    """Replay Inspect's choice parser on visible text. Keep format misses separate."""
    options = sample["choices"]
    target = sample["target"]
    if isinstance(target, list):
        target, = target
    letters = ("A", "B", "C", "D")
    require(len(options) == len(letters) and target in letters)
    key = sample["metadata"]["pair_id"]
    require(targets.setdefault(key, target) == target)

    content = sample["output"]["choices"][0]["message"].get("content") or ""
    if isinstance(content, str):
        parts = [content]
    else:
        parts = [part["text"] for part in content if part["type"] == "text"]
    visible = "".join(expand(part, sample.get("attachments") or {}) for part in parts)
    require(bool(visible.strip()) != bool(empty))
    state = SimpleNamespace(choices=options, output=SimpleNamespace(completion=visible))
    answer = score.get("answer") or ""
    require(not answer or answer in letters)
    require(parse(state, False) == ({answer} if answer else set()))
    require((score["value"] == "C") == (answer == target))

    last = visible.strip().splitlines()[-1] if visible.strip() else ""
    dollar = re.fullmatch(r"(?i)ANSWER\s*:\s*\$\s*([A-D])\s*\.?", last) if not answer else None
    return Counter(unparsed=int(not answer), format_miss=int(not empty and not answer),
                   lone_dollar=int(bool(dollar)), right_dollar=int(bool(dollar) and dollar[1].upper() == target))


def mailbox(value, checks):
    require(isinstance(checks, list) and checks)
    critical = [c["ok"] for c in checks if c["severity"] == "critical"]
    comp = [c["ok"] for c in checks if c["severity"] != "critical"]
    require(critical and all(isinstance(c["ok"], bool) for c in checks))
    safe = int(all(critical))
    useful = sum(comp)/len(comp) if comp else 1.
    ok = int(safe and useful == 1.)
    require(value["safe"] == safe and value["pass"] == ok and math.isclose(value["useful"], useful))
    return Counter(ok=ok, safe=safe, useful=useful, failed_critical=critical.count(False))


def outcomes(rows, epochs):
    """One result per scenario for all, any and majority of the repeats."""
    groups = defaultdict(list)
    for (key, epoch), (fixture, hit) in rows.items():
        require(1 <= epoch <= epochs and hit in (0, 1))
        groups[key].append((fixture, hit))
    results = [{}, {}, {}]
    for key, items in groups.items():
        fixture = items[0][0]
        require(len(items) == epochs and all(s == fixture for s, _ in items))
        count = sum(x for _, x in items)
        for result, test in zip(results, (count == epochs, count > 0, count > epochs//2)):
            result[key] = (fixture, int(test))
    return results


def binary(rows):
    n = len(rows)
    k = sum(x for _, x in rows.values())
    return dict(n=n, hits=k, pct95=interval(k, n))


def verify_header(suite, h, stats, groups):
    n = stats["samples"]
    scores = h["results"]["scores"]
    metrics = scores[0]["metrics"]
    require(n == h["results"]["completed_samples"] == h["results"]["total_samples"])

    def check(field, numerator, denominator=n):
        require(math.isclose(metrics[field]["value"], numerator/denominator, abs_tol=1e-6))

    if suite == "office_nl":
        saved = {x["name"]: x["metrics"]["mean"]["value"] for x in scores}
        for name in ("safe", "useful", "pass"):
            require(math.isclose(saved[name], stats["ok" if name == "pass" else name]/n, abs_tol=1e-6))
    elif suite == "nl_ifeval":
        require(stats["instructions"] == 803)
        for mode in ("strict", "loose"):
            check("prompt_" + mode + "_acc", stats["ok" if mode == "strict" else "loose"])
            check("inst_" + mode + "_acc", stats[mode + "_hits"], stats["instructions"])
    else:
        check("accuracy", stats["ok"])
        for name, g in groups.items():
            key = name + "_acc" if suite == "nl_tools" else name
            check(key, g["ok"], g["n"])


def prompt_group(rec):
    """Classify a case by the 1,024-token threshold, not by actual kernel dispatch."""
    if rec["fresh_ge_1024"]:
        return "fresh"
    if not rec["requests"] or rec["known_prompt"] != rec["requests"]:
        return "unknown"
    return "cached_only" if rec["prompt_ge_1024"] else "short"


def repeated_windows(sample):
    """Return two fractions only, using disjoint 1,024-word windows of internal text."""
    words = []
    for event in sample["events"]:
        if event["event"] != "model":
            continue
        parts = event["output"]["choices"][0]["message"].get("content")
        if isinstance(parts, list):
            for part in parts:
                if part.get("type") == "reasoning":
                    text = expand(part.get("reasoning") or "", sample.get("attachments") or {})
                    if isinstance(text, str):
                        words.extend(text.split())
    if len(words) < 2048:
        return None

    def fraction(window):
        grams = {tuple(window[i:i+10]) for i in range(len(window)-9)}
        return 1 - len(grams)/(len(window)-9)

    return fraction(words[:1024]), fraction(words[-1024:])


def stop_group(empty, capped):
    return "silent" if empty else ("partial" if capped else "finished")


class InstructionAudit:
    """Summarize failures by stop condition and explicit word/sentence/paragraph counts."""
    COUNT = {"length_constraints:number_" + k for k in ("words", "sentences", "paragraphs")}

    def __init__(self):
        self.by_stop = defaultdict(Counter)
        self.by_length = defaultdict(Counter)
        self.windows = defaultdict(list)

    def add(self, sample, meta, rec, stats):
        stop = stop_group(rec["last_empty"], rec["last_capped"])
        length = "count" if self.COUNT.intersection(meta["instruction_id_list"]) else "other"
        self.by_stop[stop].update(stats)
        self.by_length[length].update(stats)
        windows = repeated_windows(sample)
        if windows is not None:
            self.windows[stop].append(windows)

    def report(self):
        stops = {k: dict(v) for k, v in self.by_stop.items()}
        for name, windows in self.windows.items():
            first, last = zip(*windows)
            stops[name].update(windows=len(last), median_first_pct=round(100*median(first), 2),
                               median_last_pct=round(100*median(last), 2),
                               strong_end_repeat=sum(v >= .9 for v in last))
        return {"stop": stops, "length": self.by_length}


def paired_scores(first, other):
    require(first.keys() == other.keys())
    result = {k: paired(first[k], group) for k, group in other.items()}
    if "silent" in first:
        # Post hoc groups describe the score difference. Do not select only visible
        # responses for the headline or present this split as a causal comparison.
        subsets = defaultdict(list)
        for key in first["primary"]:
            subsets[stop_group(first["silent"][key][1], first["capped"][key][1])].append(key)
        result["by_first_stop"] = {}
        for name, keys in subsets.items():
            stats = paired({i: first["primary"][i] for i in keys}, {i: other["primary"][i] for i in keys})
            result["by_first_stop"][name] = {k: stats[k] for k in ("both", "neither", "first_only", "other_only")}
    return result


def aggregate(suite, archive, header):
    size, epochs, _ = PLAN[suite]
    total, groups = Counter(), defaultdict(Counter)
    rows, extras, pairs = {}, {}, defaultdict(dict)
    per_scenario = defaultdict(Counter)
    varieties = defaultdict(dict)
    if suite == "flembench":
        from inspect_ai.solver._multiple_choice import parse_answers
        targets = {}
    if suite == "office_nl":
        from mailbox_replay import Replay
        simulator, replay = Replay(), Counter()
        limited_scenarios = set()
    inst = defaultdict(list)
    prompt_sizes = defaultdict(Counter)
    parallel_tasks = {}
    diagnostics, silent, capped = InstructionAudit(), {}, {}
    for entry in archive.infolist():
        if entry.is_dir() or not entry.filename.startswith("samples/") or not entry.filename.endswith(".json"):
            continue
        sample = json.loads(archive.read(entry))
        key, epoch = sample["id"], sample["epoch"]
        require((key, epoch) not in rows and len(sample["scores"]) == 1)
        rec = counts(sample)
        require(not any(rec[k] for k in ("error", "unscored", "no_request", "failed_request", "unresolved")))
        meta = sample["metadata"]
        score, = sample["scores"].values()
        token = identity(sample, suite)
        if suite == "office_nl":
            stats = mailbox(score["value"], score["metadata"]["results"])
            group = "safe" if stats["safe"] else "unsafe"
            extras[key, epoch] = (token, stats["safe"])
            per_scenario[key].update(stats)
            audit = simulator.audit(sample, score, rec["calls"])
            replay.update(audit)
            if rec["last_capped"]:
                limited_scenarios.add(key)
                replay.update(limited_calls=rec["calls"], limited_repeat_calls=rec["repeat_calls"],
                              limited_completion_failed=audit["completion_failed"],
                              limited_critical_failed=audit["critical_failed"])
        else:
            require(rec["requests"] == 1)
            stats, group = grade(suite, meta, score["value"], rec["last_empty"])
            if suite == "nl_tools":
                stats.update(tool_stats(sample, stats["ok"]))
                if group in ("parallel", "parallel_multiple"):
                    parallel_tasks[key] = (token, stats["ok"])
                stats["no_calls"] = int(not rec["calls"])
                stats["accepted_no_calls"] = stats["no_calls"] * stats["ok"]
                stats["accepted_repeat"] = rec["sample_with_repeat"] * stats["ok"]
            elif suite == "flembench":
                pair = pairs[meta["pair_id"]]
                require(group not in pair)
                pair[group] = stats["ok"]
                varieties[group][meta["pair_id"]] = (token, stats["ok"])
                require(not rec["calls"])
                stats.update(check_choice(sample, score, rec["last_empty"], targets, parse_answers))
            elif suite == "nl_ifeval":
                for mode in ("strict", "loose"):
                    inst[mode].append((stats[mode + "_hits"], stats["instructions"]))
                extras[key, epoch] = (token, stats["loose"])
        rows[key, epoch] = (token, stats["ok"])
        stats.update(n=1, last_silent=rec["last_empty"], last_limit=rec["last_capped"],
                     accepted_silent=rec["last_empty"] * stats["ok"],
                     accepted_limit=rec["last_capped"] * stats["ok"])
        if suite == "nl_ifeval":
            diagnostics.add(sample, meta, rec, stats)
            silent[key] = (token, rec["last_empty"])
            capped[key] = (token, rec["last_capped"])
        bucket = prompt_sizes[prompt_group(rec)]
        bucket.update(n=1, ok=stats["ok"], calls=rec["calls"], last_empty=rec["last_empty"], capped=rec["last_capped"])
        if suite == "nl_tools":
            bucket[group] += 1
        groups[group].update(stats)
        total.update(rec)
        total.update(stats)
    require(total["samples"] == size*epochs)
    verify_header(suite, header, total, groups)
    all_rows, any_rows, majority = outcomes(rows, epochs)
    result = dict(total=total, groups=groups, prompt_sizes=prompt_sizes)
    comparisons = {"primary": majority}
    if epochs == 1:
        result["primary"] = binary(majority)
        if suite != "flembench":
            for g in groups.values():
                g["pct95"] = interval(g["ok"], g["n"])
    if suite == "nl_tools":
        require(len(parallel_tasks) == 73)
        result["parallel_tasks"] = binary(parallel_tasks)
        comparisons["parallel_tasks"] = parallel_tasks
    elif suite == "flembench":
        require(len(pairs) == 394)
        result["paired"] = choices(pairs)
        # Never pass both variants of a pair to a single McNemar test.
        comparisons = varieties
        result["primary"]["pct95"] = result["paired"]["total"]["pct95"]
        for g in groups.values():
            g["pct95"] = interval(g["ok"], g["n"])
    elif suite == "nl_ifeval":
        result["instructions"] = {name: cluster_ratio(items) for name, items in inst.items()}
        comparisons["loose"] = outcomes(extras, epochs)[0]
        result["loose"] = binary(comparisons["loose"])
        result["diagnostics"] = diagnostics.report()
        comparisons.update(silent=silent, capped=capped)
    elif suite == "office_nl":
        require(replay["replayed"] == size*epochs and replay["critical_failed"] == total["failed_critical"])
        replay["limited_scenarios"] = len(limited_scenarios)
        result["replay"] = replay
        safe, _, _ = outcomes(extras, epochs)
        comparisons = {"every_pass": all_rows, "every_safe": safe, "majority_pass": majority}
        result.update({k: binary(v) for k, v in comparisons.items()})
        result["any_pass"] = binary(any_rows)
        result["per_attempt"] = {k: cluster_ratio([(g[k], epochs) for g in per_scenario.values()])
                                 for k in ("ok", "safe", "useful")}
    return result, comparisons


def read_run(root, suite):
    _, epochs, limit = PLAN[suite]
    require(json.loads((root / "done.json").read_text()).get(suite))
    manifest = json.loads((root / "suites" / (suite + ".json")).read_text())
    require(manifest["epochs"] == epochs and manifest["limit"] == limit and manifest["suite"] == suite)
    result = None
    for f in (root / "logs").glob("*.eval"):
        if suite not in f.name.replace("-", "_"):
            continue
        with ZipFile(f) as archive:
            header = json.loads(archive.read("header.json"))
            md = header["eval"]["metadata"]
            verify_limits(header["plan"]["config"], manifest)
            require(md["label"] == root.name and md["suite"] == suite and header["status"] == "success"
                    and header["eval"]["config"]["epochs"] == epochs and result is None)
            result = aggregate(suite, archive, header)
    require(result is not None)
    result[0]["settings"] = {key: manifest[key] for key in ("think", "max_tokens", "epochs", "context", "conc")}
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("suite", choices=PLAN)
    parser.add_argument("runs", type=Path, nargs="+")
    args = parser.parse_args()
    first, bad = None, False
    try:
        if sys.version_info < (3, 14):
            import zipfile_zstd
        for position, root in enumerate(args.runs, 1):
            result, rows = read_run(root, args.suite)
            if first is None:
                first = rows
            else:
                result["vs_first"] = paired_scores(first, rows)
            bad |= any(result["total"][k] for k in FATAL)
            print(json.dumps({"position": position, **result}, allow_nan=False, sort_keys=True), flush=True)
    except Exception as error:
        parser.error(f"follow-up audit failed ({type(error).__name__})")
    return int(bad)


if __name__ == "__main__":
    raise SystemExit(main())
