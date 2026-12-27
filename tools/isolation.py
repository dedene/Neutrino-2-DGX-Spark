#!/usr/bin/env python3
"""Check a concurrent server against a serial reference without logging content.

Synthetic chat, sampled text, tool calls and distinct long prefixes. The
reference is queried serially even if both endpoints expose four slots.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
import random
import threading
import time

from check import ASK, EVENT, Server, thinking, user
from compare import validate_url


@dataclass(frozen=True)
class Case:
    text: str
    tokens: int
    seed: int
    sample: bool = False
    tools: bool = False
    effort: str = "none"


def cases(long):
    waves = []
    for r in range(2):
        waves.append([Case(f"Test {r}. List {13+i*5} examples of {topic}, numbered, with a description each.",
                           [37, 61, 93, 132][i], 20200 + i + 71*r, sample=bool(r))
                      for i, topic in enumerate(("trees", "birds", "towns in Belgium", "musical instruments"))])
    waves.append([Case(ASK, 256, 1, tools=True, effort="medium"),
                  Case("Add a calendar event titled Lunch on 2027-12-01.", 256, 2, tools=True, effort="low"),
                  Case("Write the first ten rows of Pascal's triangle.", 512, 3, effort="medium"),
                  Case("Tell a short story in Dutch about a ship.", 127, 4, sample=True)])
    if long:
        rng = random.Random(511)
        prefixes = ["".join(f"{rng.randrange(10**6)} {rng.randrange(10**6)}\n" for _ in range(n))
                    for n in (172, 173, 1382, 1383)]
        # Exercise matching conversation prefixes in pairs immediately beyond
        # the 1K and 8K boundaries. A cache miss is permitted.
        for n in (0, 1):
            waves.append([Case(f"Fictional data for team {i}:\n{prefix}\nEnd of file. "
                               f"Write a Python function stats_{i}_{n} to compute column averages."
                               " Include a docstring and two unit tests.", 8 if not n else 192,
                               31100+i+7*n, sample=bool(n)) for i, prefix in enumerate(prefixes)])
        # A long tensor prompt must not change the result of a short prompt
        # with the same system message. Compare to the cold reference below.
        waves.append(waves[0])
    return waves


def answer(srv, c):
    options = dict(tools=[EVENT], tool_choice="auto") if c.tools else {}
    msg, stop, usage = srv.complete([user(c.text)], seed=c.seed, max_tokens=c.tokens,
                                    temperature=.6 if c.sample else 0, top_p=.95, top_k=64,
                                    repetition_penalty=1.03 if c.sample else 1,
                                    reasoning_effort=c.effort, **options)
    calls = [(t["function"]["name"], json.loads(t["function"]["arguments"]))
             for t in (msg.get("tool_calls") or [])]
    return (msg.get("content") or "", calls, stop, usage["prompt_tokens"],
            usage["completion_tokens"], thinking(msg))


def props(srv):
    with srv.request("/props") as handle:
        return json.load(handle)


def run(ref, test, long, require_batches):
    ok = True
    stats = props(test)
    if stats.get("total_slots", 0) < 4:
        raise RuntimeError("four slots required")
    with ThreadPoolExecutor(max_workers=4) as pool:
        first = None
        for i, items in enumerate(cases(long)):
            expected = [answer(ref, c) for c in items]
            if i == 0:
                first = expected
            elif i == 5 and expected != first:
                raise RuntimeError("serial result changed after long inputs")
            barrier = threading.Barrier(4, timeout=30)

            def synced(c):
                barrier.wait()
                return answer(test, c)

            start = time.monotonic()
            actual = list(pool.map(synced, items))
            elapsed = time.monotonic() - start
            after = props(test)
            same = sum(a == b for a, b in zip(expected, actual))
            valid = sum(bool(a[0] or a[1] or (a[-1] and a[2] == "length"))
                        and (not c.tools or (a[1] and a[2] == "tool_calls")) is True
                        and (c.effort != "none" or not a[-1]) for a, c in zip(actual, items))
            batches, seq, rows = (after.get(f, 0) - stats.get(f, 0) for f in ("batches", "sequences", "rows"))
            print(f"wave={i} input={[a[3] for a in actual]} valid={valid}/4 equal={same}/4 "
                  f"batches={batches} sequences={seq} rows={rows} elapsed={elapsed:.2f}s", flush=True)
            ok &= same == valid == 4 and after["peak"] >= 4
            if i in (3, 4):
                ok &= min(a[3] for a in actual) > 1024 and sum(a[3] > 8192 for a in actual) == 2
            if require_batches and i in (0, 1, 4):
                ok &= batches >= 4 and 2*batches <= seq <= 4*batches and seq <= rows <= 8*seq
            stats = after
    return ok


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=validate_url)
    parser.add_argument("candidate", type=validate_url)
    parser.add_argument("--long", action="store_true")
    parser.add_argument("--require-batches", action="store_true")
    args = parser.parse_args()
    try:
        passed = run(Server(args.reference, "neutrino-2"), Server(args.candidate, "neutrino-2"),
                     args.long, args.require_batches)
    except Exception as exc:
        print(f"test error: {type(exc).__name__}")
        passed = False
    raise SystemExit(0 if passed else 1)
