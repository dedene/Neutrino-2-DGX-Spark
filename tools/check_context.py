#!/usr/bin/env python3
"""Test quality on synthetic contexts. No tools are executed.

One URL tests one server, so builds can run at different times on one GPU.
Two URLs compare prefill kernels directly and require matching token counts.
Only aggregate counts go to stdout.
"""
import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import json
import random

from check import EVENT, Server, user, visible
from compare import validate_url


@dataclass(frozen=True)
class Case:
    task: str
    question: str
    expected: object


def cases(rows, rep):
    """Use a fresh prefix on every request to avoid hidden prompt reuse."""
    for kind in ("lookup", "sum", "calendar", "no_tool"):
        rng = random.Random(f"neutrino-2/{rows}/{rep}/{kind}")
        shift = [0.12, 0.51, 0.87][rep % 3]
        data = [f"2026-10-08T{rng.randrange(24):02}:{rng.randrange(60):02}:{rng.randrange(60):02}Z "
                f"worker-{rng.randrange(64):02} GET /api/v2/orders/{rng.randrange(10**6)} -> "
                f"200 in {rng.randrange(2, 900)} ms" for _ in range(rows)]
        date = f"2027-{rng.randrange(1,13):02}-{rng.randrange(1,29):02}"
        title = f"Planning {rng.randrange(100,1000)}"
        if kind == "lookup":
            expected = str(rng.randrange(10**7, 10**8))
            marker = f"NOTICE sample number for tonight is {expected}"
            question = "What is tonight's sample number? Reply with the number only."
        elif kind == "sum":
            x, y = rng.randrange(20, 90), rng.randrange(20, 90)
            expected = str(x+y)
            marker = f"NOTICE unit count for Antwerp is {x}"
            data.insert(int(rows*(1-shift)), f"NOTICE unit count for Bruges is {y}")
            question = "How many units do Antwerp and Bruges have together? Reply with the integer only."
        else:
            marker = f"NOTICE meeting date {date}, exact title \"{title}\""
            if kind == "calendar":
                expected = dict(date=date, title=title)
                question = "Use the calendar tool to schedule the meeting from the NOTICE with its exact title and date."
            else:
                expected = date
                question = "Read the meeting date from the NOTICE. Reply only with YYYY-MM-DD. Do not book anything."
        data.insert(int(rows*shift), marker)
        yield Case(kind, "\n".join(data)+"\n\n"+question, expected)


def grade(case, reply, stop):
    calls = reply.get("tool_calls") or []
    if stop == "length":
        return "limit"
    if not calls and not visible(reply):
        return "empty"
    if case.task != "calendar":
        if calls:
            return "extra_call"
        return "ok" if stop == "stop" and visible(reply) == case.expected else "text"
    if stop != "tool_calls" or len(calls) != 1:
        return "call_count"
    try:
        fn = calls[0]["function"]
        args = json.loads(fn["arguments"])
        if not calls[0].get("id") or fn["name"] != "create_event":
            return "wrong_tool"
    except (ValueError, KeyError, TypeError, IndexError):
        return "invalid_call"
    return "ok" if args == case.expected else "arguments"


def run(server, case):
    options = dict(temperature=0, repetition_penalty=1, reasoning_effort="medium", max_tokens=2048)
    if case.task in ("calendar", "no_tool"):
        options.update(tools=[EVENT], tool_choice="auto")
    msg, stop, usage = server.complete([user(case.question)], **options)
    return grade(case, msg, stop), usage["prompt_tokens"]


def evaluate(server, rows, reps):
    total, by_task, by_size = Counter(), defaultdict(Counter), []
    for n in rows:
        counts, lengths = Counter(), []
        for rep in range(reps):
            for case in cases(n, rep):
                outcome, length = run(server, case)
                counts[outcome] += 1
                by_task[case.task][outcome] += 1
                lengths.append(length)
        total.update(counts)
        by_size.append(dict(rows=n, prompts=len(lengths), min_tokens=min(lengths),
                            max_tokens=max(lengths), results=counts))
    return dict(total=total, by_task=by_task, by_size=by_size)


def compare(first, second, rows, reps):
    stats = Counter()
    for n in rows:
        counts = {name: Counter() for name in ("reference", "candidate")}
        lengths = []
        for rep in range(reps):
            for case in cases(n, rep):
                a, length = run(first, case)
                b, other = run(second, case)
                if length != other:
                    raise ValueError("unpaired token counts")
                lengths.append(length)
                counts["reference"][a] += 1
                counts["candidate"][b] += 1
                stats[case.task, a, b] += 1
        print(f"rows={n} prompts={len(lengths)} tokens={min(lengths)}..{max(lengths)} "
              + " ".join(f"{key}={dict(value)}" for key, value in counts.items()), flush=True)
    for (task, a, b), count in sorted(stats.items()):
        print(f"{task} reference={a} candidate={b} count={count}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("reference", type=validate_url)
    parser.add_argument("candidate", type=validate_url, nargs="?", help="optional second server for paired checks")
    parser.add_argument("--rows", nargs="+", type=int, default=[36, 228, 808])
    parser.add_argument("--reps", type=int, choices=range(1, 21), default=3)
    args = parser.parse_args()
    if not all(1 <= n <= 3000 for n in args.rows):
        parser.error("rows must be in 1..3000")
    try:
        reference = Server(args.reference, "neutrino-2")
        if args.candidate:
            compare(reference, Server(args.candidate, "neutrino-2"), args.rows, args.reps)
        else:
            print(json.dumps(evaluate(reference, args.rows, args.reps), sort_keys=True))
    except (ValueError, KeyError, TypeError, IndexError, OSError) as exc:
        raise SystemExit("incomplete sample: " + type(exc).__name__) from None


if __name__ == "__main__":
    main()
