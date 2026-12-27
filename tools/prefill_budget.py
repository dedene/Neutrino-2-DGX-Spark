#!/usr/bin/env python3
"""Read one measure_prefill profile from stdin and price changes in us/token.

This fits a serial, arithmetic-only model to the *measured* execution.
The model is deliberately optimistic. It ignores packing, cache and memory
traffic, masking, tile padding, nonlinearities and the final reduction.
--memory estimates expert traffic with and without L2 reuse inside strips.
The 20% experiment holds every other component fixed and makes no claim
that this saving can be achieved or that output quality is preserved.
"""
import argparse
import math
from pathlib import Path
import sys

from roofline import FP32_TFLOPS, inventory, kv_work, read_header, visits, work

COMPONENTS = {
    "projections": ("attn_qkv", "o_proj+rot"),
    "attention": ("gqa_attn",),
    "experts": ("moe_gu", "swiglu+r51", "moe_dn+red"),
}


def read_profile(lines):
    rows = []
    required = {"end", "n", "wall_us", "measured_us"}.union(*COMPONENTS.values())
    for line in lines:
        if not line.startswith("[prefill] "):
            continue
        data = {}
        for pair in line.split()[1:]:
            key, raw = pair.split("=", 1)
            if key in data:
                raise ValueError("duplicate profile field")
            data[key] = int(raw) if key in ("end", "n") else float(raw)
        if not required <= data.keys() or not all(math.isfinite(x) and x >= 0 for x in data.values()):
            raise ValueError("invalid or unprofiled input")
        if data["n"] < 1 or data["wall_us"] <= 0 or data["measured_us"] <= 0:
            raise ValueError("zero length or time")
        rows.append(data)
    if len(rows) < 2:
        raise ValueError("need a complete measure_prefill run with profiling enabled")
    total = rows.pop()
    end = 0
    for index, step in enumerate(rows):
        if step["n"] > rows[0]["n"] or (index < len(rows)-1 and step["n"] != rows[0]["n"]):
            raise ValueError("unexpected chunk widths")
        end += step["n"]
        if end != step["end"]:
            raise ValueError("missing or repeated chunk")
    if total["n"] != end or total["end"] != end:
        raise ValueError("incomplete or inconsistent profile")
    for key in required - {"n", "end"}:
        avg = sum(r[key]*r["n"] for r in rows)/end
        if abs(total[key] - avg) > .011:
            raise ValueError("profile summary disagrees with chunks")
    return rows, total


def arithmetic(cfg, steps, tensor, fp32=FP32_TFLOPS, int8=235.90, fp16=118.01, tc_min=1024):
    """Match the actual number of dense and attention rows taking each path."""
    if not all(math.isfinite(x) and x > 0 for x in (fp32, int8, fp16)) or tc_min < 0:
        raise ValueError("invalid rates or threshold")
    n = steps[-1]["end"]
    dense, attention, integer = work(cfg, n)
    # Large chunks and their last short tail use different launch thresholds.
    proj_n = sum(r["n"] for r in steps if r["n"] > 32) if tensor and n >= tc_min else 0
    attn_n = sum(r["n"] for r in steps if r["n"] > 8) if tensor and n >= tc_min else 0
    kv = kv_work(cfg)
    d_tc = (dense-kv)*proj_n/n
    a_tc = work(cfg, attn_n)[1]*attn_n/n if attn_n else 0
    return dict(projections=((dense-d_tc)/fp32+2*d_tc/fp16)/1e6,
                attention=((attention-a_tc)/fp32+2*a_tc/fp16)/1e6,
                experts=integer/(int8*1e6))


def down_bytes(header):
    """Count separate down projection tables, including repeated visits."""
    counts = visits(header["config"]["text_config"])
    return sum(item["nbytes"] * counts[int(item["name"].split(".")[0][1:])]
               for item in header["entries"]
               if item["name"].startswith("L") and item["name"].endswith((".moe.dn_pay", ".moe.dn_al")))


def expert_streams(cfg, steps, expert_bytes, bandwidth=213.91, read_bandwidth=228.13, *,
                   fused_conv=True, strip_bytes=0, reuse=False):
    """What if the large tensors each cross DRAM once per producer and consumer?

    Default GB10 prefill layout. Each packed 576-vector uses 36 int4 values
    plus one int4 for scale and bias. The grouped kernel fuses gate and up
    from 96 tokens on. Count one read each for the residual and the short
    convolution input. The fused convolution only keeps the last three
    rows for state commit. Assume its overlap reads are served by cache.

    For strips, revisit down weights every 1,024 rows. Reuse models
    an L2 hit for the eight repeated input reads and one output read.
    The initial reads and the eventual writes still count. Assume uniform
    independent routing across tokens to estimate the selected fraction.
    This is a scenario, not a measured hardware counter or a lower bound.
    """
    if not steps or any(r["n"] < 1 for r in steps) or not all(
            math.isfinite(x) and x > 0 for x in (bandwidth, read_bandwidth, expert_bytes)):
        raise ValueError("invalid shape or rate")
    h, f = cfg["hidden_size"], cfg["intermediate_size"]
    k, ne = cfg["num_experts_per_tok"], cfg["n_routed_experts"]
    if min(h, f, k) <= 0 or f % 576 or ne < k:
        raise ValueError("invalid expert layout")
    if not 0 <= strip_bytes <= expert_bytes or (strip_bytes and (not fused_conv or h != 2304)):
        raise ValueError("invalid strip settings")
    layers = sum(visits(cfg))
    tokens = sum(r["n"] for r in steps)
    unfused = sum(r["n"] for r in steps if r["n"] < 96) / tokens
    # Residual in, hidden out. Plus the sum written and read once, either
    # for the whole chunk (legacy) or only for the last three state rows.
    sizes = [r["n"] for r in steps]
    striped = [n for n in sizes if strip_bytes and n >= 768]
    share = sum(striped) / tokens
    tiles = [min(1024, n-i) for n in striped for i in range(0, n, 1024)]
    stored = sum(3 if fused_conv and n >= 96 else n for n in sizes)
    stored += sum(min(3, size) for size in tiles) - 3 * len(striped)
    stored /= tokens
    buffers = dict(gate_up=2 * layers * k * f * 4 * (1 + unfused),
                   rotated=2 * layers * k * (f // 576) * 37 * 16,
                   down=2 * layers * k * h * 4,
                   sum_residual=2 * (1 + stored) * layers * h * 4)

    def selected(n):
        return 1 - (1 - k / ne) ** n

    loads = sum(map(selected, sizes))
    extra = sum(map(selected, tiles)) - sum(map(selected, striped))
    weights = (expert_bytes * loads + strip_bytes * extra) / tokens
    if reuse:
        buffers["down"] *= 1 - share/2
    else:
        buffers["rotated"] *= 1 + share*4
    stream = sum(buffers.values()) / (bandwidth * 1000)
    read = weights / (read_bandwidth * 1000)
    return dict(buffers=buffers, weights=weights, stream_us=stream, read_us=read,
                total_us=stream + read)


def estimate(profile, costs, fraction=.2):
    if not 0 <= fraction < 1:
        raise ValueError("time saving must be in [0,1)")
    wall = profile["wall_us"]
    time = {k: sum(profile[field] for field in columns) for k, columns in COMPONENTS.items()}
    rest = wall - sum(time.values())
    if rest < 0:
        raise ValueError("profiled stages exceed wall time")
    rows = {}
    for key, actual in time.items():
        rows[key] = dict(time_us=actual, arithmetic_us=costs[key], share=actual/wall,
                         saving_us=fraction*actual, projected=1e6/(wall-fraction*actual))
    peak = sum(costs.values())
    return dict(current=1e6/wall, arithmetic=1e6/peak, fixed_rest=1e6/(rest+peak),
                rest_us=rest, stages=rows)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--mode", choices=("exact", "tensor"), required=True)
    parser.add_argument("--tc-min", type=int, default=1024)
    parser.add_argument("--fraction", type=float, default=.2)
    parser.add_argument("--fp32", type=float, default=FP32_TFLOPS)
    parser.add_argument("--fp16", type=float, default=118.01)
    parser.add_argument("--int8", type=float, default=235.90)
    parser.add_argument("--memory", action="store_true", help="model expert traffic for default prefill")
    parser.add_argument("--legacy-conv", action="store_true", help="use r24 full-buffer expert sum traffic")
    parser.add_argument("--no-strips", action="store_true", help="use r50 expert layout")
    parser.add_argument("--copy-gbps", type=float, default=213.91)
    parser.add_argument("--read-gbps", type=float, default=228.13)
    args = parser.parse_args()
    header = read_header(args.checkpoint)
    cfg = header["config"]["text_config"]
    steps, total = read_profile(sys.stdin)
    costs = arithmetic(cfg, steps, args.mode == "tensor", args.fp32, args.int8, args.fp16, args.tc_min)
    est = estimate(total, costs, args.fraction)
    print(f"{args.mode}, {total['n']} input tokens, measured {est['current']:.0f} tok/s")
    for label, item in est["stages"].items():
        print(f"  {label} {item['time_us']:.2f} us/tok ({item['share']:.1%}), "
              f"arithmetic only {item['arithmetic_us']:.2f}, "
              f"{args.fraction:.0%} less time here alone -> {item['projected']:.0f} tok/s")
    print(f"Arithmetic only {est['arithmetic']:.0f} tok/s, "
          f"with other {est['rest_us']:.2f} us/tok fixed {est['fixed_rest']:.0f} tok/s")
    if args.memory:
        expert_bytes = inventory(header)["experts"]
        strips = 0 if args.legacy_conv or args.no_strips else down_bytes(header)
        if not (args.legacy_conv or args.no_strips) and not strips:
            raise ValueError("missing down weights")
        for reuse in ((False, True) if strips and any(r["n"] >= 768 for r in steps) else (False,)):
            stream = expert_streams(cfg, steps, expert_bytes, args.copy_gbps,
                                    args.read_gbps, fused_conv=not args.legacy_conv,
                                    strip_bytes=strips, reuse=reuse)
            print("Expert DRAM scenario, MB per token, " +
                  ("with reuse inside strips" if reuse else "no reuse of intermediate buffers"))
            for label, amount in stream["buffers"].items():
                print(f"  {label} {amount/1e6:.3f}")
            print(f"  weights {stream['weights']/1e6:.3f} (one read per selected expert per group)")
            expert = max(costs["experts"], stream["total_us"])
            scenario = estimate(total, {**costs, "experts": expert})
            print(f"  buffers {stream['stream_us']:.2f} + weights {stream['read_us']:.2f} us/tok, "
                  f"max(compute, traffic) {expert:.2f} us/tok")
            print(f"  with fixed rest and other profiled stages at peak {scenario['fixed_rest']:.0f} tok/s")
        print("Scenario only. No DRAM counters, contention or unpack costs included.")


if __name__ == "__main__":
    try:
        main()
    except (ValueError, KeyError) as exc:
        raise SystemExit(f"invalid profile or model ({type(exc).__name__})") from None
