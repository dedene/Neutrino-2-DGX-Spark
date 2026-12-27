#!/usr/bin/env python3
"""Compare two native Neutrino builds on the same synthetic tokens on Linux.

Use the output directories from tools/build.sh. Builds must expose the same
engine API and use this recipe's reference weights. No service is started.
"""
import argparse
from contextlib import ExitStack
from pathlib import Path
import os
import subprocess
import tempfile

PROBE = Path(__file__).with_name("probe_prefill.cpp").resolve()
PASSES, TOP, VOCAB, ROWS = 48, 8, 200058, 33
DEFAULTS = ((1381, 256), (4439, 1023), (8359, 4096), (28905, 4096))


def dimensions(value):
    try:
        n, chunk = map(int, value.split(","))
        if 64 <= n <= 131040 and 32 <= chunk <= min(n, 4096):
            return n, chunk
    except ValueError:
        pass
    raise argparse.ArgumentTypeError("expected length,chunk with length 64..131040 and chunk 32..min(length,4096)")


def source_tree(root):
    root = root.resolve()
    options = [root] if (root / "src/n2_engine.h").is_file() else root.glob("source.*")
    valid = [p for p in options if (p / "src/n2_engine.h").is_file()
             and (p / "build/image.o").is_file()]
    if len(valid) != 1:
        raise ValueError(f"{root} needs one native build, or select its source.* subdirectory")
    return valid[0]


def build(root, binary):
    subprocess.run(["g++", "-std=c++20", "-O2", "-pthread", "-Isrc", "-Ibuild",
                    str(PROBE), "build/image.o", "-ldl", "-o", str(binary)],
                   cwd=source_tree(root), check=True)


def same_bytes(a, b, count):
    """Compare one region and advance both streams even on a mismatch."""
    equal = True
    while count:
        size = min(count, 1 << 20)
        left, right = a.read(size), b.read(size)
        if len(left) != size or len(right) != size:
            raise ValueError("incomplete sample")
        equal &= left == right
        count -= size
    return equal


def compare(files, n):
    routes = same_bytes(*files, n * PASSES * TOP * 4)
    logits = same_bytes(*files, ROWS * VOCAB * 4)
    if any(f.read(1) for f in files):
        raise ValueError("unexpected data at end of sample")
    return routes, logits


def probe(stack, binary, weights, mode, n, chunk, *, synthetic_logs=None):
    env = dict(os.environ, N2_PREFILL="tensor", N2_GROUP="8", N2_MMA="32")
    fd = os.memfd_create("neutrino-probe")
    f = stack.enter_context(os.fdopen(fd, "w+b"))
    args = [binary, weights, str(n), str(chunk), str(mode), str(fd)]
    if synthetic_logs is not None:
        args.append(weights.with_name("tokenizer.json"))
    subprocess.run(args, input=synthetic_logs,
                   pass_fds=(fd,), env=env, stdout=subprocess.DEVNULL,
                   stderr=subprocess.DEVNULL, check=True, timeout=600)
    f.seek(0)
    return f


def run(weights, binaries, mode, n, chunk):
    with ExitStack() as stack:
        streams = [probe(stack, binary, weights, mode, n, chunk) for binary in binaries]
        return compare(streams, n)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("weights", type=Path)
    parser.add_argument("reference", type=Path)
    parser.add_argument("candidate", type=Path)
    parser.add_argument("--case", type=dimensions, action="append", metavar="LENGTH,CHUNK")
    parser.add_argument("--mode", type=int, choices=range(4), default=3,
                        help="0 exact, 1 mixed projections, 2 mixed attention, 3 both")
    args = parser.parse_args()
    if not hasattr(os, "memfd_create"):
        parser.error("Linux with memfd_create is required")
    if not args.weights.is_file():
        parser.error("missing model file")
    try:
        with tempfile.TemporaryDirectory() as tmp:
            binaries = [Path(tmp) / s for s in ("reference", "candidate")]
            for root, binary in zip((args.reference, args.candidate), binaries):
                build(root, binary)
            for n, chunk in args.case or DEFAULTS:
                routes, logits = run(args.weights, binaries, args.mode, n, chunk)
                print(f"n={n} chunk={chunk} mode={args.mode} ordered_routes={n*PASSES} "
                      f"match={routes} logits={ROWS*VOCAB} match={logits}", flush=True)
                if not (routes and logits):
                    return 1
        return 0
    except subprocess.CalledProcessError as err:
        parser.error(f"{Path(err.cmd[0]).name} exited with code {err.returncode}")
    except subprocess.TimeoutExpired:
        parser.error("probe timed out")
    except (OSError, ValueError) as err:
        parser.error(str(err))


if __name__ == "__main__":
    raise SystemExit(main())
