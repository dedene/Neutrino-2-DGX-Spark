#!/usr/bin/env python3
"""Conditional prefill scenarios for GB10 with 16- or 64-row projection tiles.

Read a single measure_prefill mode-2 log from stdin and a matching
expert_usage.py line from --usage. The benchmark uses a random sequence,
seed 4811, no prefix reuse, FP16 cache and the default 1024-token TC gate.
CUDA events time device work. The modeled byte counts are not counters.
"""
import argparse
import json
import math
from pathlib import Path
import re
import sys

from attention_budget import model, rounded
from prefill_budget import arithmetic
from roofline import FP32_TFLOPS, kv_work, read_header

KERNEL = re.compile(r"\[kernel\] name=(\w+) launches=(\d+) us=([\d.]+)")
SUMMARY = re.compile(r"\[kernels\] n=(\d+) measured_us=([\d.]+) wall_us=([\d.]+)")
KV = ("attn_kv_batch_nf4_t16", "attn_kv_batch_nf5_t16")
SHARED_KV = ("shared_kv_nf4", "shared_kv_nf5")
DN = ("experts_32_2", "dn_strip")


def require(ok, message):
    if not ok:
        raise ValueError(message)


def parse(lines):
    kernels = {}
    total = None
    for line in lines:
        line = line.strip()
        if not line.startswith(("[kernel]", "[kernels]")):
            continue
        require(total is None, "expected one complete timing per input")
        m = KERNEL.fullmatch(line)
        if m:
            name, launches, us = m.groups()
            require(name not in kernels and int(launches) > 0 and math.isfinite(float(us)),
                    "repeated or invalid kernel")
            kernels[name] = (int(launches), float(us))
            continue
        m = SUMMARY.fullmatch(line)
        require(m, "bad kernel timing")
        n, measured, wall = m.groups()
        total = (int(n), float(measured), float(wall))
    require(kernels and total, "missing or incomplete timing")
    n, measured, wall = total
    require(0 < n <= 131072 and 0 < measured <= wall and math.isfinite(wall)
            and abs(math.fsum(us for _, us in kernels.values()) - measured) < .001,
            "inconsistent timer totals")
    return dict(n=n, measured_us=measured, wall_us=wall, kernels=kernels)


def matrix_times(kernels, steps, tensor):
    """Check the dispatch used by this build before charging its full tiles."""
    counts = {}
    us = {}
    for name, (calls, elapsed) in kernels.items():
        key = name.removeprefix("n2_")
        require(name.startswith("n2_") and key not in counts, "unexpected function name")
        counts[key] = calls
        us[key] = elapsed

    def check(keys, expected):
        require(sum(counts.get(k, 0) for k in keys) == expected, f"unexpected launches for {keys}")
        return sum(us.get(k, 0.) for k in keys)

    layers = 48 * len(steps)
    q, o = ("tc_q", "tc_o") if tensor else ("attn_q_batch_t16", "oproj_batch_t16")
    shared = 48 * sum(r["n"] >= 512 for r in steps) if any(k in counts for k in SHARED_KV) else 0
    dense = check((q,), layers) + check((o,), layers)
    dense += check(KV, layers - shared) + check(SHARED_KV, shared)
    local = ("flash_local",) if tensor else ("precise_local", "precise_window16")
    full = ("flash_full",) if tensor else ("precise_full", "precise_full16")
    # Exact sliding attention merges every 64 queries to cap its live state.
    local_groups = len(steps) if tensor else sum((r["n"] + 63)//64 for r in steps)
    attn = check(local, 40 * local_groups) + check(full, 8 * len(steps))
    strips = 48 * sum((r["n"] + 1023) // 1024 for r in steps if r["n"] >= 768)
    plain = 48 * sum(r["n"] < 768 for r in steps)
    dn = check((DN[0],), plain) + check((DN[1],), 9 * strips)
    wide = 48 * sum(r["n"] > 1024 for r in steps) if "experts_40_f" in counts else 0
    gu = check(("experts_32_f",), layers - wide) + check(("experts_40_f",), wide)
    return dict(projections=dense, attention=attn, gu=gu, dn=dn)


def estimate(cfg, profile, routes, read_gbs=228.13, copy_gbs=213.91):
    n = profile["n"]
    chunk = routes["chunk"]
    require(n == routes["n"] and 1024 <= n and 96 <= chunk <= min(n, 4096) and
            (n % chunk == 0 or n % chunk >= 96) and routes["workload"] == "random"
            and routes["mode"] in ("exact", "tensor"), "invalid workload or geometry")
    require(all(math.isfinite(x) and x > 0 for x in (read_gbs, copy_gbs)), "invalid rates")
    require((cfg["n_routed_experts"], cfg["num_experts_per_tok"], cfg["hidden_size"],
             cfg["intermediate_size"]) == (128, 8, 2304, 1152), "unexpected expert dimensions")
    steps = [dict(n=min(chunk, n-b), end=min(b+chunk, n)) for b in range(0, n, chunk)]
    tensor = routes["mode"] == "tensor"
    observed = matrix_times(profile["kernels"], steps, tensor)

    useful = arithmetic(cfg, steps, tensor)
    exp = useful.pop("experts")
    useful.update(gu=2*exp/3, dn=exp/3)
    # The Q and O projections still run on 16-token tiles. The new KV
    # dispatch uses 64 for blocks of 512 or more, even in tensor mode.
    rows = sum(rounded(r["n"], 16) for r in steps)
    projections = useful["projections"] * rows / n
    if any("n2_" + k in profile["kernels"] for k in SHARED_KV):
        extra = sum(rounded(r["n"], 64) - rounded(r["n"], 16) for r in steps if r["n"] >= 512)
        projections += kv_work(cfg) * extra / (n * FP32_TFLOPS * 1e6)
    tiled = dict(projections=projections,
                 attention=model(cfg, n, chunk, tensor,
                                 window16="n2_precise_window16" in profile["kernels"])["padded_us"])

    # A packed 576-dimensional input uses 37 uint4 vectors. GU receives
    # one vector of width 2304 per token, shared across eight assignments.
    # DN consumes a separate 1152-wide vector per assignment. Charge the
    # outputs once when written, including the 9 strips of 256 columns.
    io = dict(gu=48 * (4*37*16 + 8*1152*4), dn=48*8 * (2*37*16 + 2304*4))
    read = {}
    streams = {}
    groups = dict(gu=48*len(steps), dn=48*sum((r["n"]+1023)//1024 for r in steps))
    for k in ("gu", "dn"):
        g = routes[k]
        mb = g["unique_MB_per_token"]
        # Old profiles only used 32-row tiles. New ones can mix heights.
        wide = g.get("tiles40", 0)
        expected = k == "gu" and "n2_experts_40_f" in profile["kernels"]
        require(type(wide) is int and type(g["tiles"]) is int and 0 <= wide <= g["tiles"]
                and bool(wide) == expected, "inconsistent expert tile layout")
        if expected:
            large = sum(r["n"] for r in steps if r["n"] > 1024)
            require(40*wide >= 48*8*large and 32*(g["tiles"]-wide) >= 48*8*(n-large)
                    and (large != n or wide == g["tiles"]), "inconsistent expert tile counts")
        slots = 32*g["tiles"] + 8*wide
        fill = 48*8*n / slots if slots else 0
        require(0 < fill <= 1 and g["groups"] == groups[k] and math.isfinite(mb) and mb > 0,
                "inconsistent expert groups or payload")
        tiled[k] = useful[k] / fill
        read[k] = mb * 1000 / read_gbs
        streams[k] = read[k] + io[k] / (1000*copy_gbs)

    # Keep every other measured operation and the inter-launch residual.
    # Each matrix phase gets perfect overlap of its reads with arithmetic.
    # No overlap between phases. The read and stream scenarios assume
    # different amounts of on-chip reuse. Neither measures DRAM bytes.
    wall = profile["wall_us"]
    fixed = wall - sum(observed.values())

    def scenario(traffic):
        return fixed + sum(max(cost, traffic.get(k, 0)) for k, cost in tiled.items())

    return dict(n=n, mode=routes["mode"], chunk=chunk, wall_us=wall, fixed_us=fixed,
                residual_us=wall-profile["measured_us"], actual_us=observed, math_us=useful,
                padded_us=tiled, read_us=read, stream_us=streams,
                compute_us=scenario({}), weights_us=scenario(read), scenario_us=scenario(streams))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--usage", required=True, type=Path)
    args = parser.parse_args()
    cfg = read_header(args.checkpoint)["config"]["text_config"]
    try:
        results = estimate(cfg, parse(sys.stdin), json.loads(args.usage.read_text()))
    except (ValueError, KeyError, TypeError) as error:
        parser.error(f"timing and routing evidence do not match ({type(error).__name__})")
    print(json.dumps(results, sort_keys=True))


if __name__ == "__main__":
    main()
