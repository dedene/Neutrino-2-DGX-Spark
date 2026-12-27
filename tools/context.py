"""Check how parallel streams handle the same short and long synthetic tasks.

This is a diagnostic next to the standard kit. Outputs contain only aggregate
numbers, no generated text. Each group starts on a barrier. The prefill and
decode spans can overlap when one request starts generating before its peers.
With --replay each group is sent a second time without a new prefix. Check
the actual cache hits and TTFT spread before treating this as warm decode.
The first streamed delta may include thinking and contain multiple tokens.
Time the first nonblank user-visible text separately for streams with any.
"""
from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import closing
from dataclasses import dataclass
import hashlib
import http.client
import json
from random import Random
from threading import Barrier
from time import perf_counter

LANG = ("Python", "TypeScript", "Rust", "Go")


def workload(n, width, lane, repeat, limit):
    # Identical on all builds for a paired comparison. Each stream has its
    # own synthetic input, including a unique beginning for the prefix cache.
    seed = ((n * 8 + width) * 4 + lane) * 100 + repeat
    rng = Random(seed)
    trace = f"Sample {rng.getrandbits(64):016x}. All records are simulated."
    lines = [f"2026-10-{rng.randrange(1,29):02}T{rng.randrange(24):02}:{rng.randrange(60):02}:"
             f"{rng.randrange(60):02}Z worker-{rng.randrange(64):02} GET /catalog/{rng.randrange(1000000)} "
             f"-> {rng.choice((200,200,200,404,409,500,503))} in {rng.randrange(2,1900)} ms"
             for _ in range(n)]
    question = (f"Write a {LANG[lane]} program that reads log lines in this format and reports the count "
                "and fraction of failures per worker. Include error handling, example usage and tests "
                "for 5 edge cases. Keep it self-contained.\n" + "\n".join(lines))
    return dict(model="neutrino-2", temperature=0, seed=seed, reasoning_effort="medium", max_tokens=limit,
                messages=[dict(role="system", content=trace), dict(role="user", content=question)],
                stream=True, stream_options={"include_usage": True})


@dataclass(frozen=True)
class Measurement:
    start: float
    first: float
    last: float
    end: float
    prompt: int
    cached: int
    output: int
    first_visible: float | None
    limited: bool


def request(port, body, ready):
    data = json.dumps(body).encode()
    client = http.client.HTTPConnection("127.0.0.1", port, timeout=1800)
    try:
        ready.wait(timeout=15)
        start = perf_counter()
        client.request("POST", "/v1/chat/completions", data, {"Content-Type": "application/json"})
        stream = client.getresponse()
        if stream.status != 200 or "text/event-stream" not in stream.getheader("Content-Type", ""):
            raise RuntimeError(f"unexpected streaming response, status {stream.status}")
        first = last = usage = stop = None
        first_visible = None
        for line in stream:
            if not line.startswith(b"data:"):
                continue
            if line.strip() == b"data: [DONE]":
                break
            event = json.loads(line[5:])
            usage = event.get("usage") or usage
            for choice in event.get("choices", []):
                delta = choice.get("delta", {})
                stop = choice.get("finish_reason") or stop
                if delta.get("content") or delta.get("reasoning_content") or delta.get("reasoning"):
                    last = perf_counter()
                    first = first or last
                    if first_visible is None and (delta.get("content") or "").strip():
                        first_visible = last
        else:
            raise RuntimeError("no DONE event")
        if not (first and last > first and usage and stop in ("stop", "length")):
            raise RuntimeError("incomplete or empty stream")
        return Measurement(start, first, last, perf_counter(), usage["prompt_tokens"],
                           usage["prompt_tokens_details"]["cached_tokens"],
                           usage["completion_tokens"], first_visible, stop == "length")
    finally:
        client.close()


def summarize(group):
    # A replay can leave the last token to be processed (our build), or
    # the runtime may count the whole prompt as reused (Fermion 0.3.42).
    if not group or any(not (0 < r.prompt and 0 <= r.cached <= r.prompt and 1 < r.output
                             and r.start < r.first < r.last <= r.end
                             and (r.first_visible is None or r.first <= r.first_visible <= r.last)) for r in group):
        raise ValueError("invalid or missing measurements")
    n = len(group)
    start, end = min(r.start for r in group), max(r.end for r in group)
    first, ready = min(r.first for r in group), max(r.first for r in group)
    last = max(r.last for r in group)
    total = sum(r.output for r in group)
    cold = sum(r.prompt-r.cached for r in group)
    prefill = ready-start
    decode = last-first
    per_stream = [(r.output-1)/(r.last-r.first) for r in group]
    visible = [r.first_visible-r.start for r in group if r.first_visible is not None]
    return dict(n=n, min_prompt=min(r.prompt for r in group), max_prompt=max(r.prompt for r in group),
                input=cold, cached=sum(r.cached for r in group), output=total, all_started_s=prefill,
                first_s=first-start, ttft_spread_s=ready-first, decode_span_s=decode, wall_s=end-start,
                min_cached=min(r.cached for r in group), max_uncached=max(r.prompt-r.cached for r in group),
                min_stream_per_s=min(per_stream), max_stream_per_s=max(per_stream),
                input_per_s=cold/prefill, output_per_s=(total-n)/decode, aggregate_per_s=total/(end-start),
                visible=len(visible), at_limit=sum(r.limited for r in group),
                min_visible_s=min(visible, default=None), max_visible_s=max(visible, default=None))


def prompt_id(bodies):
    """Match the ordered group across servers without saving the prompts."""
    raw = json.dumps(bodies, sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    return hashlib.sha256(raw).hexdigest()


def run(port, n, width, index, limit):
    ready = Barrier(width)
    bodies = [workload(n, width, i, index, limit) for i in range(width)]
    with ThreadPoolExecutor(width) as pool:
        row = summarize(list(pool.map(lambda body: request(port, body, ready), bodies)))
    return dict(prompt_id=prompt_id(bodies), limit=limit, **row)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8888)
    parser.add_argument("--lines", type=int, nargs="+", default=[4, 800])
    parser.add_argument("--width", type=int, nargs="+", choices=(1, 4), default=[1, 4])
    parser.add_argument("--reps", type=int, default=1)
    parser.add_argument("--limit", type=int, default=512)
    parser.add_argument("--replay", action="store_true", help="repeat each group once to measure prefix reuse")
    args = parser.parse_args()
    if not (0 < args.port < 65536 and 1 <= args.reps <= 50 and 16 <= args.limit <= 4096
            and min(args.lines) >= 1 and max(args.lines) <= 3000):
        parser.error("port, limit, repetitions or line count outside bounds")
    with closing(http.client.HTTPConnection("127.0.0.1", args.port, timeout=10)) as client:
        client.request("GET", "/health")
        response = client.getresponse()
        if response.status != 200 or json.load(response).get("model") != "neutrino-2":
            parser.error("expected a healthy Neutrino-2 server")
    for n in args.lines:
        for i in range(args.reps):
            for width in args.width:
                for replay in range(1+args.replay):
                    data = run(args.port, n, width, i, args.limit)
                    result = {k: round(v, 4) if isinstance(v, float) else v for k, v in data.items()}
                    print(json.dumps({"lines": n, "repeat": i+1, "replay": bool(replay), **result}), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        raise SystemExit(f"context diagnostic failed ({type(exc).__name__})") from None
