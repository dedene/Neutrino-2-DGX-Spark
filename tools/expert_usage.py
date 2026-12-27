#!/usr/bin/env python3
"""Measure expert selection and 32/40-row tile occupancy on synthetic prefill.

This diagnostic runs a native, instrumented build on a free GB10. It does not
read production prompts. Bytes are logical references, not DRAM counters.
"""
import argparse
from array import array
from collections import Counter
from contextlib import ExitStack
import json
import os
from pathlib import Path
import struct
import subprocess
import sys
import tempfile

from compare_prefill import PASSES, ROWS, TOP, VOCAB, build, dimensions, probe
from context import workload
from roofline import read_header

EXPERTS = 128
HEIGHT = 32


def require(ok):
    if not ok:
        raise ValueError("unexpected model or route layout")


def code_sizes(weights):
    """Check all expert offsets before associating payload sizes with routes."""
    h = read_header(weights)
    cfg = h["config"]["text_config"]
    loop = cfg["loop_config"]
    require((cfg["n_routed_experts"], cfg["num_experts_per_tok"], cfg["num_hidden_layers"],
             cfg["hidden_size"], cfg["intermediate_size"], loop["core_start"],
             loop["core_end"], loop["num_passes"]) == (128, 8, 24, 2304, 1152, 6, 18, 3))
    table = {e["name"]: e for e in h["entries"]}
    sizes = []
    with weights.open("rb") as f:
        for i in range(24):
            prefix = f"L{i:02}.moe."
            item = table[prefix + "meta"]
            require(item["nbytes"] == EXPERTS * 16)
            f.seek(item["offset"])
            rows = list(struct.iter_unpack("<4I", f.read(item["nbytes"])))
            layer = []
            for j, kind in enumerate(("gu", "dn")):
                pay = table[prefix + kind + "_pay"]["nbytes"]
                require(table[prefix + kind + "_al"]["nbytes"] == EXPERTS * 2304 * 2)
                width = 72 * (4 if j == 0 else 2) * 576
                blocks = []
                for row in rows:
                    rate = row[j]
                    require(4 <= rate <= 8)
                    blocks.append((row[j + 2], width * rate))
                end = 0
                for pos, size in sorted(blocks):
                    require(pos == end)
                    end += size
                require(end == pay and len(blocks) == EXPERTS)
                layer.append([size + 2304 * 2 for _, size in blocks])
            sizes.append(layer)
    # The core runs as three sequences of twelve, not twelve triplets.
    return sizes[:6] + sizes[6:18] * 3 + sizes[18:]


def add_group(totals, frequencies, sizes, height=HEIGHT):
    require(height in (32, 40))
    require(frequencies and min(frequencies) >= 0 and max(frequencies) < len(sizes))
    totals["groups"] += 1
    totals["active"] += len(frequencies)
    for expert, count in frequencies.items():
        segments = (count + height - 1) // height
        if height == 40:
            totals["tiles40"] += segments
        totals["assignments"] += count
        totals["tiles"] += segments
        totals["payload"] += sizes[expert]
        totals["repeated"] += sizes[expert] * segments
        totals["partial"] += int(bool(count % height))


def summarize(totals, n):
    require(totals["assignments"] == n * PASSES * TOP)
    # Every wide tile holds eight more entries. The final chunk can
    # still use 32-entry tiles, even in a long prompt.
    slots = HEIGHT*totals["tiles"] + 8*totals["tiles40"]
    return dict(groups=totals["groups"], tiles40=totals["tiles40"], active_per_group=round(totals["active"]/totals["groups"], 3),
                tiles=totals["tiles"], partial=totals["partial"],
                tiles_per_active=round(totals["tiles"]/totals["active"], 4),
                occupancy_pct=round(100*totals["assignments"]/slots, 3),
                unique_MB_per_token=round(totals["payload"]/(n*1e6), 5),
                tiled_MB_per_token=round(totals["repeated"]/(n*1e6), 5))


def analyze(stream, sizes, n, chunk, *, legacy_gu=False):
    require(len(sizes) == PASSES and array("I").itemsize == 4 and sys.byteorder == "little")
    gu, dn, whole = Counter(), Counter(), Counter()
    for start in range(0, n, chunk):
        count = min(n - start, chunk)
        if count < 96:
            raise ValueError("partial blocks under 96 rows do not use MMA")
        for up, down in sizes:
            data = array("I")
            data.frombytes(stream.read(count * TOP * 4))
            require(len(data) == count * TOP)
            for i in range(0, len(data), TOP):
                require(len(set(data[i:i+TOP])) == TOP)
            hist = Counter(data)
            add_group(gu, hist, up, 40 if count > 1024 and not legacy_gu else HEIGHT)
            add_group(whole, hist, down)
            for offset in range(0, len(data), 1024 * TOP):
                add_group(dn, Counter(data[offset:offset + 1024 * TOP]), down)
    # Skip the fixed suffix logits without exposing them.
    end = stream.tell()
    require(stream.seek(0, os.SEEK_END) - end == ROWS * VOCAB * 4)
    return {name: summarize(group, n) for name, group in
            (("gu", gu), ("dn", dn), ("dn_if_full_chunk", whole))}


def log_input(n):
    """Use exactly one seeded synthetic prefix, independent of the block size."""
    messages = workload(max(1100, (n + 32 + 27) // 28), 1, 0, 0, 512)["messages"]
    return "\n".join(message["content"] for message in messages).encode("utf-8")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("root", type=Path)
    parser.add_argument("--case", type=dimensions, action="append", metavar="LENGTH,CHUNK")
    parser.add_argument("--mode", choices=("exact", "tensor"), default="tensor")
    parser.add_argument("--workload", choices=("random", "logs"), default="random",
                        help="for logs, place tokenizer.json alongside the weights")
    parser.add_argument("--legacy-gu", action="store_true", help="use 32 rows for all gate/up groups through r82")
    args = parser.parse_args()
    if not hasattr(os, "memfd_create"):
        parser.error("Linux with memfd_create is required")
    try:
        cases = args.case or [(4096, 4096), (28920, 4096)]
        if any(chunk < 96 or 0 < n % chunk < 96 or (args.mode == "tensor" and n < 1024)
               for n, chunk in cases):
            parser.error("all blocks must have 96+ tokens and tensor prompts at least 1,024")
        sizes = code_sizes(args.weights)
        with tempfile.TemporaryDirectory() as tmp:
            binary = Path(tmp) / "probe"
            build(args.root, binary)
            for n, chunk in cases:
                with ExitStack() as stack:
                    logs = log_input(n) if args.workload == "logs" else None
                    stream = probe(stack, binary, args.weights, 3 if args.mode == "tensor" else 0,
                                   n, chunk, synthetic_logs=logs)
                    report = analyze(stream, sizes, n, chunk, legacy_gu=args.legacy_gu)
                    print(json.dumps(dict(n=n, chunk=chunk, mode=args.mode, workload=args.workload, **report)), flush=True)
    except subprocess.CalledProcessError as error:
        parser.error(f"{Path(error.cmd[0]).name} exited with code {error.returncode}")
    except Exception as error:
        parser.error(f"failed to account for expert work ({type(error).__name__})")


if __name__ == "__main__":
    main()
