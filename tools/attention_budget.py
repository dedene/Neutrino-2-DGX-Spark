#!/usr/bin/env python3
"""Count issued QK and PV products in Neutrino's large-prompt kernels.

One independent prefill from position zero, FP16 cache and N2_GROUP=8.
This counts padded matrix products, not a hardware performance counter.
Logical K/V loads include repeated reads from different warps. Do not
interpret these bytes as off-chip traffic or add them to the math time.
"""
import argparse
from collections import Counter
import math
from pathlib import Path

from roofline import read_header, structure, work


def rounded(n, width):
    return (n + width - 1) // width * width


def tiles(base, n, sliding, tensor, window16=True):
    """Emit (query rows, K rows, V rows, V repeats) for one KV head.

    Each KV head serves three query heads. A small final tile still
    multiplies masked positions. The 8-query path reads V once per warp.
    For the 16-query sliding path the math covers 64 positions per live row. The load
    also covers the halo and is counted separately below.
    """
    if n <= 8:
        raise ValueError("short remainder takes a decode kernel")
    if tensor:
        # flash.cuh. The two partitions have a 64-aligned boundary.
        group = 16 if sliding else 32
        for p in range(base // group * group, base + n, group):
            end = min(base + n, p + group)
            first = max(0, p - 1023) if sliding else 0
            keys = rounded(end - first, 64)
            yield group, keys, keys, 1
    elif sliding and window16 and n >= 64:
        # Each of 16 query warps shifts its own 64-key slice. Early groups
        # can have fewer than 16 live splits, even across position 1024.
        for p in range(base, base+n, 16):
            end = min(base+n, p+16)
            start = max(0, p-1023)
            for _ in range(start, min(end, start+1024), 64):
                # In a short final tile all 16 warps compute QK. Only
                # live rows compute PV. Express the latter per 16 rows.
                yield 16, 64, 4*(end-p), 1
    elif not sliding and base >= 2048 and n > 32:
        # full16.cuh. Within one tile all queries have the same split width.
        for p in range(base // 16 * 16, base + n, 16):
            end = min(base + n, p + 16)
            split = max(64, p // 16 + 1)
            for start in range(0, end, split):
                keys = rounded(min(split, end-start), 64)
                yield 16, keys, keys, 1
    else:
        # precise.cuh. Different rows in a tile can begin a split on
        # different keys. Include the halo and round each load separately.
        for p in range(base, base + n, 8):
            end = min(base + n, p + 8)
            first = max(0, p - 1023) if sliding else 0
            left = 64 if sliding else max(64, p // 16 + 1)
            right = 64 if sliding else max(64, (end + 15) // 16)
            for part in range(16):
                start = first + part * left
                shift = max(0, end - 1024) - first if sliding else part * (right - left)
                for k in range(start, min(end, start + right), 64):
                    count = min(end - k, shift + min(64, start + right - k))
                    yield 8, rounded(count, 80 if sliding else 32), rounded(count, 4), 4


def model(cfg, length, chunk, tensor, tc_min=1024, fp32=29.16, fp16=118.01, *, window16=True):
    shape = ("num_attention_heads", "num_key_value_heads", "head_dim", "sliding_window_size")
    if (tuple(cfg[k] for k in shape) != (24, 8, 128, 1024) or structure(cfg) != (40, 8)
            or not 1 <= length <= 131072 or not 8 < chunk <= 131072 or tc_min < 0
            or not all(math.isfinite(x) and x > 0 for x in (fp32, fp16))):
        raise ValueError("expected Neutrino-2 geometry, valid lengths and positive peak rates")
    active = tensor and length >= tc_min
    rows = Counter()
    for base in range(0, length, chunk):
        n = min(chunk, length - base)
        for sliding, layers in zip((True, False), structure(cfg)):
            for queries, keys, values, reads in tiles(base, n, sliding, active, window16):
                rows["qk"] += layers * queries * keys
                rows["pv"] += layers * queries * values
                window_tile = sliding and not active and queries == 16
                rows["loads"] += layers * (160 if window_tile else keys + reads * values)
    factor = 2 if active else 1  # two terms in both tensor products
    peak = fp16 if active else fp32
    useful = work(cfg, length)[1] * factor
    issued = (rows["qk"] + rows["pv"]) * (24 * 128 * 2 * factor) / length
    return dict(useful=useful, issued=issued, extra=issued/useful - 1,
                useful_us=useful/(peak*1e6), padded_us=issued/(peak*1e6),
                logical_kv_bytes=rows["loads"] * 8 * 128 * 2 / length)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("checkpoint", type=Path)
    parser.add_argument("--lengths", nargs="+", type=int, default=[8192, 28920])
    parser.add_argument("--chunk", type=int, default=4096)
    parser.add_argument("--tc-min", type=int, default=1024)
    parser.add_argument("--legacy-window", action="store_true", help="count the 8-query sliding path of r68")
    args = parser.parse_args()
    cfg = read_header(args.checkpoint)["config"]["text_config"]
    for length in args.lengths:
        for mode in ("exact", "tensor"):
            data = model(cfg, length, args.chunk, mode == "tensor", args.tc_min, window16=not args.legacy_window)
            print(f"{mode} n={length}: ideal={data['useful_us']:.2f} us/tok, "
                  f"tiled={data['padded_us']:.2f} us/tok (+{data['extra']:.2%}), "
                  f"logical KV={data['logical_kv_bytes']/1e6:.2f} MB/tok")


if __name__ == "__main__":
    main()
