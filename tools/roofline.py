#!/usr/bin/env python3
"""Estimate traffic and arithmetic from the FV51MAC1 manifest only.

The memory model assumes each requested weight row is fetched once per
pass, with no reuse across passes. KV traffic depends on prompt length.
This is a budget for one target step. A draft can retire multiple tokens.
"""
import argparse
from collections import Counter
import json
from pathlib import Path
import re


FP32_TFLOPS = 29.16
EXACT_TILE = 16


def read_header(filename):
    with filename.open("rb") as f:
        if f.read(8) != b"FV51MAC1":
            raise ValueError("expected FV51MAC1")
        n = int.from_bytes(f.read(8), "little")
        if not 0 < n <= 1 << 20:
            raise ValueError("invalid index")
        header = json.loads(f.read(n))
    size = filename.stat().st_size
    end = n + 16
    seen = set()
    for item in sorted(header["entries"], key=lambda x: x["offset"]):
        start, length = item["offset"], item["nbytes"]
        if item["name"] in seen or not end <= start < start + length <= size:
            raise ValueError("invalid or duplicate block")
        end = start + length
        seen.add(item["name"])
    return header


def visits(cfg):
    loop = cfg["loop_config"]
    return [loop["num_passes"] if loop["core_start"] <= i < loop["core_end"] else 1
            for i in range(cfg["num_hidden_layers"])]


def inventory(header):
    cfg = header["config"]["text_config"]
    copies = visits(cfg)
    total = Counter()
    for entry in header["entries"]:
        key, size = entry["name"], entry["nbytes"]
        layer = re.match(r"(?:L|side\.layers\.)(\d+)\.", key)
        if layer:
            passes = copies[int(layer[1])]
            # Gate projections apply only on repeat visits to the core.
            if "_message_gate." in key:
                passes -= 1
            family = "experts" if ".moe." in key else "shared"
            total[family] += passes * size
        elif key.startswith("head."):
            total["head"] += size
        elif key == "router_bias":
            total["shared"] += size * sum(copies) // len(copies)
        elif key in ("side.final_input.query", "side.norm.weight", "side.message_input.query"):
            total["shared"] += size
        # The CPU reads a single embedding. The tiny lookup tables and
        # unused alternative codebooks are not streamed per token.
    if min(total[k] for k in ("shared", "experts", "head")) <= 0:
        raise ValueError("missing weight groups")
    return total


def structure(cfg):
    counts = visits(cfg)
    sliding = sum(counts[i] for i in cfg["local_layer_ids"])
    return sliding, sum(counts) - sliding


def decode(cfg, total, length, batch, gbps):
    sw, full = structure(cfg)
    window = cfg["sliding_window_size"]
    kv_bytes = (sw * min(length, window) + full * length) * cfg["num_key_value_heads"] * cfg["head_dim"] * 4
    fraction = 1 - (1 - cfg["num_experts_per_tok"] / cfg["n_routed_experts"]) ** batch
    weights = total["head"] + total["shared"] + fraction * total["experts"]
    return weights, kv_bytes * batch, gbps * 1e9 * batch / (weights + batch * kv_bytes)


def work(cfg, length):
    """Useful projection/attention FLOPs and integer expert ops per token.

    Assumes full-length prefill starting at zero. The separate Q, O-gate,
    relative embedding, K, V and O matrices all occur on every visit.
    """
    sw, full = structure(cfg)
    window = cfg["sliding_window_size"]
    hidden, dim = cfg["hidden_size"], cfg["head_dim"]
    q = dim * cfg["num_attention_heads"]
    kv = dim * cfg["num_key_value_heads"]
    m = min(window, length)
    mean_local = (m * (m + 1) / 2 + (length - m) * window) / length
    mean_global = (length + 1) / 2
    proj = (sw + full) * hidden * (3 * q + 2 * kv + cfg["d_rel"] * cfg["num_attention_heads"])
    attended = mean_local * sw + mean_global * full
    int_ops = 2 * (sw + full) * cfg["num_experts_per_tok"] * 3 * hidden * cfg["intermediate_size"]
    return 2 * proj, 4 * q * attended, int_ops


def prefill(cfg, length, clock_mhz):
    dense, attention, integer = work(cfg, length)
    fp_peak = 6144 * 2 * 1e6 * clock_mhz
    return dense + attention, integer, fp_peak / (dense + attention)


def traffic(cfg, length, group=EXACT_TILE, splits=16, *, fused=True, full_group=None, compact=False):
    """Approximate logical bytes for large tiles, before cache hits.

    The legacy reducer reads all 16 pairs of softmax scalars. With compact
    partials, only the indicated splits are stored. Use full_group for long
    global attention, ignoring the first smaller group and edge padding.
    The fused expert kernel stores one activated row.
    """
    full_group = group if full_group is None else full_group
    if min(group, full_group, splits, length) < 1 or splits > 16:
        raise ValueError("invalid shape")
    _, attn, _ = work(cfg, length)
    visits_total = sum(visits(cfg))
    dim, nh = cfg["head_dim"], cfg["num_attention_heads"]
    global_pairs = structure(cfg)[1] * (length + 1) / 2
    local_pairs = attn / (4 * dim * nh) - global_pairs
    # K and V are twice 2 bytes. Reuse across query heads and grouped rows.
    loads = local_pairs / min(group, length) + global_pairs / min(full_group, length)
    kv = loads * cfg["num_key_value_heads"] * dim * 4
    scalars = splits if compact else 16
    partials = visits_total * nh * (splits * dim + scalars * 2) * 4 * 2
    expert_rows = visits_total * cfg["num_experts_per_tok"]
    width = (1 if fused else 2) * cfg["intermediate_size"] + cfg["hidden_size"]
    intermediate = expert_rows * width * 4 * 2
    return kv, partials, intermediate


def kv_work(cfg):
    """FP32 operations per token for K and V across all layer visits."""
    return 4*sum(visits(cfg))*cfg["hidden_size"]*cfg["num_key_value_heads"]*cfg["head_dim"]


def budget(cfg, length, fp32=FP32_TFLOPS, int8=235.90, fp16=118.01):
    """Serial time (microseconds) if each operation class hit its measured peak.

    FP16 refers to MMA with FP32 accumulators. The two-term estimate models
    two passes over Q, output gate, relative bias, O, QK and PV. The
    original K and V projections still use FP32, even in tensor mode.
    It does not account for any other instructions or guarantee equal logits.
    """
    if min(length, fp32, int8, fp16) <= 0:
        raise ValueError("shape and rates must be positive")
    d, a, i = work(cfg, length)
    t = d / (fp32 * 1e6), a / (fp32 * 1e6), i / (int8 * 1e6)
    kv = kv_work(cfg)
    return t, kv / (fp32 * 1e6) + (d - kv + a) * 2 / (fp16 * 1e6) + t[2]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--lengths", nargs="+", type=int, default=[128, 2048, 7290, 28920, 131072])
    parser.add_argument("--gbps", type=float, default=273)
    parser.add_argument("--clock-mhz", type=float, default=2400, help="assumed SM clock, not a measured average")
    parser.add_argument("--calibrated", action="store_true", help="show arithmetic and traffic budgets")
    parser.add_argument("--fp32", type=float, default=FP32_TFLOPS, help="measured FP32 TFLOP/s")
    parser.add_argument("--fp16", type=float, default=118.01, help="FP16 MMA into FP32 TFLOP/s")
    parser.add_argument("--int8", type=float, default=235.90, help="INT8 MMA into INT32 TOP/s")
    parser.add_argument("--group", type=int, default=EXACT_TILE,
                        help="local queries per large exact tile (16 today, 8 on r68), distinct from N2_GROUP")
    args = parser.parse_args()
    if min(*args.lengths, args.gbps, args.clock_mhz, args.fp16, args.fp32, args.int8, args.group) <= 0:
        parser.error("lengths, bandwidth and clock must be positive")
    header = read_header(args.checkpoint)
    cfg = header["config"]["text_config"]
    total = inventory(header)
    sw, full = structure(cfg)
    print(f"blocks={len(header['entries'])} sliding={sw} full={full} bytes={dict(total)}")
    print(f"memory={args.gbps:g} GB/s FP32 estimate at {args.clock_mhz:g} MHz")
    for n in args.lengths:
        fp, integer, upper = prefill(cfg, n, args.clock_mhz)
        print(f"prefill n={n}: dense+attention {fp/1e9:.3f} GFLOP/tok, experts {integer/1e9:.3f} Gop/tok, "
              f"FP32-only ceiling {upper:.0f} tok/s (excludes experts and overhead)")
        if args.calibrated:
            times, split = budget(cfg, n, args.fp32, args.int8, args.fp16)
            print(f"  isolated peak us/tok: dense={times[0]:.1f} attention={times[1]:.1f} "
                  f"experts={times[2]:.1f}, arithmetic only {1e6/sum(times):.0f} tok/s")
            print(f"  tensor with FP32 K/V projections, arithmetic only {split:.1f} us/tok, "
                  f"{1e6/split:.0f} tok/s")
            for mode, group, parts in (("exact", args.group, 16), ("tensor", 16, 2)):
                full = 32 if mode == "tensor" else 16 if group == 8 else group
                kv, partials, intermediate = traffic(cfg, n, group, parts, full_group=full, compact=True)
                print(f"  {mode} large tiles ({group} local, {full} global), logical MB/tok: K+V/group={kv/1e6:.2f} "
                      f"partials={partials/1e6:.2f} expert intermediates={intermediate/1e6:.2f} "
                      f"(before caching, no edge padding)")
        for b in (1, 4):
            w, kv, rate = decode(cfg, total, n, b, args.gbps)
            print(f"decode n={n} x{b}: {w/1e6:.1f} MB weights + {kv/1e6:.1f} MB KV reads, "
                  f"ideal shared {rate:.1f} tok/s aggregate")


if __name__ == "__main__":
    main()
