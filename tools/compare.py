#!/usr/bin/env python3
"""Compare two local OpenAI chat endpoints, without printing their replies.

Run on the Mac with the official FP16 server and an SSH tunnel to the GB10.
Also useful to catch regressions against the same CUDA build without a draft.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
import json
import re
from urllib.parse import urlparse

from check import ASK, EVENT, Server, user, visible, thinking

# Notice differences in ordinary language and code, not just one-token answers.
CASES = (
    ("Reply with the number only. What is 17 times 23?", "391"),
    ("What is the capital of Belgium? Answer in one word.", "Brussels"),
    ("Wat is de hoofdstad van Frankrijk? Geef alleen de stad.", "Parijs"),
    ("List the first ten primes as a comma-separated list. Nothing else.", "29"),
    ("Write the first twelve positive powers of two as a JSON list.", "4096"),
    ("Convert 0x8B to decimal. Only the result please.", "139"),
    ("Translate to Dutch. The train leaves tomorrow at eight.", "trein"),
    ("Rewrite this as a polite invitation in Dutch: Kom woensdag om 14 uur.", "woensdag"),
    ("Write a Python function called square(n) that returns n squared. No explanation.", "square"),
    ("Write a SQL query giving the number of users per country for table users.", "group by"),
    ("Vertel in twee zinnen waarom de lucht blauw is.", "blauw"),
    ("Write the first four lines of a poem about a lighthouse in the rain.", None),
)


def power_list(text):
    """Report exact values and format separately from the legacy substring check."""
    wrapped = re.fullmatch(r"```(?:json)?\s*(.*?)\s*```", text.strip(), re.DOTALL | re.I)
    try:
        values = json.loads(wrapped[1] if wrapped else text)
    except ValueError:
        return "not_json"
    if isinstance(values, list) and all(type(v) is int for v in values):
        for start in (1, 2):
            if values == [start << k for k in range(12)]:
                return f"{'fenced' if wrapped else 'json'}_from_{start}"
    return "wrong_values"


def validate_url(url):
    p = urlparse(url)
    if p.scheme != "http" or p.hostname not in ("127.0.0.1", "localhost", "::1"):
        raise ValueError("use a loopback URL or a local SSH tunnel")
    return url


def compare(reference, candidate, parallel=1, strict=False):
    items = [(p, "none", False) for p, _ in CASES] + [
        (f"What is {i} times {i+1}? Reply with only the result.", "medium", False)
        for i in [13, 17, 26, 34]
    ] + [(ASK, "medium", True), ("Schedule a demo on 2027-07-12 titled Summer Demo.", "low", True)]

    def one(srv, item):
        prompt, effort, tools = item
        kwargs = dict(tools=[EVENT], tool_choice="auto") if tools else {}
        msg, stop, usage = srv.complete([user(prompt)], temperature=0, repetition_penalty=1,
            max_tokens=1024 if effort != "none" else 128, reasoning_effort=effort, **kwargs)
        calls = [(t["function"]["name"], json.loads(t["function"]["arguments"])) for t in (msg.get("tool_calls") or [])]
        return visible(msg), calls, stop, usage["prompt_tokens"], usage["completion_tokens"], thinking(msg)

    with ThreadPoolExecutor(parallel) as pool:
        a = list(pool.map(lambda item: one(reference, item), items))
        b = list(pool.map(lambda item: one(candidate, item), items))
    valid = True
    for name, lo, hi in (("plain", 0, len(CASES)), ("medium", len(CASES), len(CASES)+4),
                         ("tools", len(CASES)+4, len(items))):
        rows = list(zip(a[lo:hi], b[lo:hi]))
        same = sum(x[:2] == y[:2] and bool(x[0] or x[1]) for x, y in rows)
        exact = sum(x == y for x, y in rows)
        prompt = sum(x[3] == y[3] for x, y in rows)
        print(f"{name} n={len(rows)} same_visible_and_calls={same} same_prompt_length={prompt} "
              f"same_including_usage_stop_and_thinking_flag={exact} "
              f"empty={sum(not (y[0] or y[1]) for _, y in rows)} "
              f"limited={sum(y[2]=='length' for _, y in rows)}")
        valid &= same == exact == len(rows) if strict else all(y[0] or y[1] for _, y in rows)
    checks = [(i, s.lower()) for i, (_, s) in enumerate(CASES) if s]
    for label, responses in (("reference", a), ("candidate", b)):
        # A substring is a diagnostic only (e.g. powers of two can start at 1).
        missed = [i + 1 for i, s in checks if s not in re.sub(r"\s+", " ", responses[i][0]).lower()]
        math = sum(str(n * (n + 1)) == responses[len(CASES) + i][0] for i, n in enumerate((13, 17, 26, 34)))
        print(f"{label} expected_substring={len(checks)-len(missed)}/{len(checks)} missed={missed} "
              f"exact_arithmetic={math}/4 powers={power_list(responses[4][0])}")
        valid &= all(row[1] and row[2] == "tool_calls" for row in responses[-2:])
    return valid


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("reference", type=validate_url)
    ap.add_argument("candidate", type=validate_url)
    ap.add_argument("--strict", action="store_true", help="require same visible replies, parsed calls and counters")
    ap.add_argument("--parallel", type=int, default=1, choices=range(1, 5))
    args = ap.parse_args()
    raise SystemExit(0 if compare(Server(args.reference, "neutrino-2"),
                                  Server(args.candidate, "neutrino-2"), args.parallel, args.strict) else 1)
