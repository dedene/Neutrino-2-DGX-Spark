#!/usr/bin/env python3
"""Probe prefix reuse on a fresh four-slot GB10 server, without logging any text."""
import argparse
import json

from check import Server, user
from compare import validate_url


def require(value):
    if not value:
        raise ValueError("unexpected reply or cache counter")


def prompt(header, units):
    return [{"role": "system", "content": header},
            user("Synthetic data." + " red" * units + " End. Return the number 41 plus 8.")]


def query(server, messages):
    message, stop, usage = server.complete(messages, temperature=0, seed=1234, max_tokens=64,
                                           repetition_penalty=1, reasoning_effort="medium")
    total = usage["prompt_tokens"]
    cached = usage["prompt_tokens_details"]["cached_tokens"]
    require(stop in ("length", "stop") and not message.get("tool_calls"))
    require(0 <= cached < total and 0 < usage["completion_tokens"] <= 64)
    # Compare in memory, including private content if present. Never return
    # this tuple from the report or print it on failure.
    return total, cached, (message, stop, usage["completion_tokens"])


def run(server):
    header = "Cache check. Treat all data as fictional."
    # Each extra " red" adds one token with the pinned tokenizer. Validate
    # the actual prompt length from each response, including the template.
    base = query(server, prompt(header, 8))[0] - 8
    require(0 < base < 256)
    small = prompt(header, 1023 - base)
    exact_edge = prompt(header, 1024 - base)
    big = prompt("Continuation check. All data are fictional. Do not call tools.", 8500 - base)
    short = [big[0], user("Return the number 41 plus 8.")]
    continuation = big + [{"role": "assistant", "content": "49"}, user("Now add three.")]
    # Report only counts and equality checks. The two headers have different lengths.
    before = query(server, big)
    between = query(server, short)
    repeated = query(server, big)
    extended = query(server, continuation)
    header_only = query(server, [big[0], user("Independent task." + " blue" * 1400)])
    require(header_only[0] > 1024)
    lower = query(server, small)
    upper = query(server, exact_edge)
    again = query(server, small)
    last = query(server, exact_edge)
    require(8192 < before[0] < 9000 and between[0] < 1024 and extended[0] > before[0])
    require(lower[0] == again[0] == 1023 and upper[0] == last[0] == 1024)
    def same(a, b):
        return a[0] == b[0] and a[2] == b[2]
    return dict(long=before[0], first_cached=before[1], short_cached=between[1],
                repeat_cached=repeated[1], continuation_cached=extended[1],
                system_cached=header_only[1],
                lower=lower[0], upper=upper[0], upper_cached=upper[1],
                lower_repeat_cached=again[1], upper_repeat_cached=last[1],
                same_long=same(before, repeated), same_short=same(lower, again),
                same_threshold=same(upper, last))


def passed(r):
    return (r["same_long"] and r["same_short"] and r["same_threshold"]
            and r["first_cached"] == r["short_cached"] == r["upper_cached"] == 0
            and r["repeat_cached"] == r["long"] - 1
            and 0 < r["system_cached"] < 256
            and r["continuation_cached"] == 8192 + r["system_cached"] < r["long"] - 1
            and r["lower_repeat_cached"] == 1022 and r["upper_repeat_cached"] == 1023)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("url", type=validate_url)
    args = parser.parse_args()
    try:
        results = run(Server(args.url, "neutrino-2"))
        print(json.dumps(results, sort_keys=True))
        raise SystemExit(0 if passed(results) else 1)
    except Exception as exc:
        raise SystemExit(f"cache check failed ({type(exc).__name__})") from None
