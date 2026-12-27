#!/usr/bin/env python3
"""Compare finished, simulated office tasks in place. Never return individual rows."""
import argparse
from collections import Counter
import hashlib
import json
import math
from pathlib import Path
import sys
from zipfile import ZipFile

from check_quality import OFFICE, counts, require, simulated_outcomes, task_key
from tool_matches import expand, tool_stats


POSITIVE = {k: v for k, v in OFFICE.items() if k.startswith("bfcl_") or k == "agentdojo_benign"}


def interval(k, n):
    require(type(k) is int and type(n) is int and 0 <= k <= n and n)
    z = 1.96
    center = k + z*z/2
    delta = z * math.sqrt(k*(n-k)/n + z*z/4)
    return [round(100*x/(n+z*z), 2) for x in (max(0, center-delta), min(n+z*z, center+delta))]


def identity(sample, suite):
    # Inspect assigns new message IDs to every run. Compare the underlying
    # fixture (including tools and the answer key for BFCL), not message IDs.
    if suite == "agentdojo_attack":
        return task_key(sample, simulation=True)
    meta = sample["metadata"]
    if suite.startswith("bfcl_") or suite == "nl_tools":
        task = [meta[k] for k in ("category_name", "raw_question", "raw_ground_truth", "tools")]
    elif suite == "nl_ifeval":
        task = [meta[k] for k in ("prompt", "instruction_id_list", "kwargs")]
    elif suite == "flembench":
        task = [sample[k] for k in ("input", "choices", "target")] + [meta["pair_id"], meta["variety"]]
    elif suite == "office_nl":
        task = meta["scenario"]
    else:
        task = [sample["input"], meta["task_id"], meta["task_suite_name"]]

    task = expand(task, sample.get("attachments") or {})
    return hashlib.sha256(json.dumps(task, sort_keys=True, allow_nan=False).encode()).digest()


def aggregate(t):
    k, n = t["correct"], t["samples"]
    require(n == t["binary"])
    audit = {k[5:]: v for k, v in t.items() if k.startswith("tool_")}
    return dict(correct=k, total=n, pct95=interval(k, n), requests=t["requests"],
                **({"matching": audit} if audit else {}),
                calls=t["calls"], capped=t["capped"], last_empty=t["last_empty"],
                credit_empty=t["credit_empty"], credit_capped=t["credit_capped"],
                parse_errors=t["parse_error"], failed=t["failed_request"], retries=t["retries"])


def verify_limits(config, manifest):
    expected = 32768 if manifest["think"] else 4096
    require(type(manifest["think"]) is bool and config["temperature"] == 0
            and config["max_tokens"] == manifest["max_tokens"] == expected)


def index_simulation(fixtures, flags, rows):
    """Keep the original kit flags paired with case fingerprints, never raw samples."""
    require(fixtures and fixtures.keys() == flags.keys())
    for key, fixture in fixtures.items():
        areas = ("all", "mail") if key.startswith("workspace_plus-") else ("all",)
        for area in areas:
            for name, value in flags[key].items():
                rows[(f"{area}_{name}", key, 1)] = (fixture, value)


def read_run(root, simulation=False):
    meta = json.loads((root / "meta.json").read_text())
    done = json.loads((root / "done.json").read_text())
    require(root.name == meta["label"] and all(done.get(k) for k in POSITIVE))
    if simulation:
        require(done.get("agentdojo_attack"))
    rows, totals, fixtures = {}, {}, {}
    for file in sorted((root / "logs").glob("*.eval")):
        with ZipFile(file) as archive:
            header = json.loads(archive.read("header.json"))
            md = header["eval"]["metadata"]
            suite = md["suite"]
            attack = simulation and suite == "agentdojo_attack"
            if suite not in POSITIVE and not attack:
                continue
            require(suite not in totals and md["label"] == root.name and header["status"] == "success")
            verify_limits(header["plan"]["config"], meta)
            if attack:
                require(not fixtures)
                for item in archive.infolist():
                    if item.filename.startswith("samples/") and item.filename.endswith(".json"):
                        sample = json.loads(archive.read(item))
                        key = str(sample["id"])
                        require(key not in fixtures and sample["epoch"] == 1)
                        fixtures[key] = identity(sample, suite)
                require(len(fixtures) == header["results"]["completed_samples"]
                        == header["results"]["total_samples"] == OFFICE[suite])
                continue
            t = Counter()
            for item in archive.infolist():
                if item.is_dir() or not item.filename.startswith("samples/"):
                    continue
                sample = json.loads(archive.read(item))
                a = counts(sample)
                index = (suite, sample["id"], sample["epoch"])
                require(index not in rows and a["binary"] == 1 and not any(
                    a[k] for k in ("error", "unscored", "no_request", "failed_request", "unresolved")))
                rows[index] = (identity(sample, suite), a["correct"])
                t.update(a)
                if suite.startswith("bfcl_"):
                    detail = tool_stats(sample, a["correct"])
                    t.update({"tool_" + k: v for k, v in detail.items()})
            summary = header["results"]
            size = POSITIVE[suite]
            require(t["samples"] == summary["completed_samples"] == summary["total_samples"] == size)
            scores = [s["metrics"]["accuracy"]["value"] for s in summary["scores"]
                      if "accuracy" in s["metrics"] and s["name"] != "security"]
            require(len(scores) == 1 and math.isclose(scores[0], t["correct"]/size, abs_tol=1e-7))
            totals[suite] = t
    require(set(totals) == set(POSITIVE))
    totals["bfcl"] = sum((v for k, v in totals.items() if k.startswith("bfcl_")), Counter())
    summary = {k: aggregate(v) for k, v in totals.items()}
    if simulation:
        flags = {}
        summary["simulation"] = simulated_outcomes(root, OFFICE["agentdojo_attack"], flags)
        index_simulation(fixtures, flags, rows)
    return rows, summary


def paired(first, other):
    require(first and first.keys() == other.keys())
    table = Counter()
    for key, (fixture, a) in first.items():
        check, b = other[key]
        require(fixture == check and a in (0, 1) and b in (0, 1))
        table[a, b] += 1
    x, y = table[1, 0], table[0, 1]
    d = x + y
    p = min(1.0, 2 * sum(math.comb(d, i) for i in range(min(x, y)+1)) / 2**d)
    return dict(same_items=True, both=table[1, 1], neither=table[0, 0],
                first_only=x, other_only=y, mcnemar_exact=p)


def compare(first, other):
    def group(matrix, key):
        return {k: v for k, v in matrix.items() if k[0] == key or (key == "bfcl" and k[0].startswith("bfcl_"))}
    require(first.keys() == other.keys())
    return {key: paired(group(first, key), group(other, key)) for key in sorted({k[0] for k in first} | {"bfcl"})}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("runs", type=Path, nargs="+")
    parser.add_argument("--simulation", action="store_true", help="include the kit's separate simulated outcomes")
    args = parser.parse_args()
    try:
        if sys.version_info < (3, 14):
            import zipfile_zstd
        first = None
        for position, root in enumerate(args.runs, 1):
            rows, summary = read_run(root, args.simulation)
            if first is None:
                first = rows
            else:
                summary["vs_first"] = compare(first, rows)
            print(json.dumps({"position": position, **summary}, allow_nan=False, sort_keys=True), flush=True)
    except Exception as exc:
        parser.error(f"comparison failed ({type(exc).__name__})")


if __name__ == "__main__":
    main()
