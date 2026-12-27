"""Inspect the public Neutrino-2 server checkpoint without loading a runtime."""
import argparse
import hashlib
import json
import re
import zlib
from collections import Counter

SHA = "6829da9862772172c0b299a882e1529d4fbdf615f32700a428912c63bdeac7be"


def inspect(stream, header_only=False):
    prefix = stream.read(44)
    size = int.from_bytes(prefix[8:12], "little")
    if prefix[:8] != b"FERMV510" or not 0 < size <= 1_000_000:
        raise ValueError("Invalid FERMV510 prefix")
    compressed = stream.read(size)
    if hashlib.sha256(compressed).digest() != prefix[12:]:
        raise ValueError("Index checksum mismatch")
    index = json.loads(zlib.decompress(compressed))
    offset = index["header_bytes"]
    if index["format"] != "fermion_v51_wire_v1" or not stream.tell() <= offset <= 2**24:
        raise ValueError("Unsupported format or header size")
    total = hashlib.sha256(prefix + compressed)
    if not header_only:
        total.update(stream.read(offset - stream.tell()))
    traffic = Counter()
    checked = 0
    for desc, length, digest in index["entries"]:
        group, name = desc[:2]
        if not 0 <= length <= 2**28:
            raise ValueError("Invalid block length")
        if length and not header_only:
            block = stream.read(length)
            if len(block) != length or hashlib.sha256(block).hexdigest() != digest:
                raise ValueError(f"Bad block at {offset}: {group}/{name}")
            total.update(block)
            checked += 1
        offset += length
        match = re.match(r"L(\d+)", group) or re.match(r"layers\.(\d+)\.", name)
        passes = 3 if match and 6 <= int(match[1]) <= 17 else 1
        category = "experts" if re.fullmatch(r"L\d+", group) else group.split(".")[-1]
        if match and category != "experts":
            category = "shared"
        traffic[category] += passes * length
    if offset != index["total_bytes"]:
        raise ValueError("Inconsistent size")
    if not header_only and (stream.read(1) or total.hexdigest() != SHA):
        raise ValueError("Checkpoint mismatch")
    print(len(index["entries"]), "entries,", checked, "verified blocks,", offset, "bytes")
    print(dict(traffic))
    for batch in (1, 4):
        fraction = 1 - (1 - 8 / 128) ** batch
        volume = traffic["shared"] + traffic["head"] + traffic["experts"] * fraction
        print(f"x{batch}: {volume/1e9:.3f} GB/step, {273e9*batch/volume:.1f} tok/s aggregate")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("file", type=argparse.FileType("rb"))
    parser.add_argument("--header-only", action="store_true")
    args = parser.parse_args()
    inspect(args.file, args.header_only)
