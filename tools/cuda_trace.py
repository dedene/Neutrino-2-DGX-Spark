"""Convert kernel durations from an isolated Nsight Systems prefill capture.

Pass the SQLite export and stdout of measure_prefill in mode 3. This reads
only the kernel events, names and aggregate wall time of one synthetic run.
"""
import argparse
import math
from pathlib import Path
import re
import sqlite3


def durations(db, output):
    values = re.findall(r"^\[prefill\] end=(\d+) n=(\d+) wall_us=([\d.]+)\b", output, re.M)
    if len(values) != 1:
        raise ValueError("one prefill summary required")
    end, length, wall = values[0]
    n, wall = int(length), float(wall)
    if end != length or not 1 <= n <= 131072 or not math.isfinite(wall) or wall <= 0:
        raise ValueError("invalid run dimensions")
    query = """
    SELECT s.value, COUNT(*), SUM(k.end-k.start), MIN(k.start), MAX(k.end),
           MIN(k.streamId), MAX(k.streamId)
    FROM CUPTI_ACTIVITY_KIND_KERNEL AS k LEFT JOIN StringIds AS s ON k.shortName=s.id
    GROUP BY s.value ORDER BY s.value
    """
    rows = db.execute(query).fetchall()
    if not rows or len({stream for r in rows for stream in r[5:]}) != 1:
        raise ValueError("expected kernels from one CUDA stream")
    total = sum(row[2] for row in rows)
    span = max(row[4] for row in rows) - min(row[3] for row in rows)
    if not 0 < total <= span <= (wall+.01)*n*1000:
        raise ValueError("trace exceeds probe window")
    for name, calls, ns, *_ in rows:
        if not (isinstance(name, str) and re.fullmatch(r"n2_[a-zA-Z0-9_]+", name) and calls and ns > 0):
            raise ValueError("unexpected kernel record")
        yield f"[kernel] name={name} launches={calls} us={ns/(n*1000):.5f}"
    yield f"[kernels] n={n} measured_us={total/(n*1000):.3f} wall_us={wall:.3f}"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("database", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    db = sqlite3.connect(args.database.resolve().as_uri() + "?mode=ro&immutable=1", uri=True)
    try:
        print("\n".join(durations(db, args.output.read_text())))
    finally:
        db.close()


if __name__ == "__main__":
    main()
