"""Buffer one plain local reply. Drop exact visible loops and retry at most once.

No tool calls, output logging, grading-based decisions or retry on transport
errors. Intentional long repetition can trip this detector. The standard
benchmark client never takes this path. Use ask() only for synthetic prompts.
"""
import argparse
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
import json
from pathlib import Path
from time import perf_counter
from types import SimpleNamespace

from check_quality import require
from recovery_cases import load_cases, new_cases, prepare_scorer, score
from recovery_report import times
from recovery_trials import VisibleRepeat, request
from visible_loop import VisibleLoop


@dataclass(frozen=True, repr=False)
class Reply:
    text: str | None
    alarms: tuple[int, ...]
    elapsed: float
    limited: bool


def ask(prompt, *, port=8888, mode="cycle"):
    """Return a finished text or None, never a partial answer from a cancelled stream."""
    require(isinstance(prompt, str) and prompt.strip())
    require(mode in ("budget", "cycle") and type(port) is int and 0 < port < 65536)
    return guarded(SimpleNamespace(prompt=prompt, prompt_tokens=0), port, mode)


def guarded(case, port, mode):
    start = perf_counter()
    alarms = []
    for retry in (False, True):
        try:
            result = request(port, case, mode, 1234, retry=retry, abort_repeat=True)
        except VisibleRepeat as alarm:
            alarms.append(alarm.args[0])
            continue
        text = result.text if result.text.strip() and not result.limited else None
        return Reply(text, tuple(alarms), perf_counter()-start, result.limited)
    return Reply(None, tuple(alarms), perf_counter()-start, False)


def check(cases, mode, port):
    # Keep the scorer, which uses global seeds, out of the request workers.
    start = perf_counter()
    with ThreadPoolExecutor(max_workers=4) as pool:
        replies = list(pool.map(lambda c: guarded(c, port, mode), cases))
    elapsed = perf_counter() - start
    passed = sum(score(case, reply.text)["prompt_level_strict"]
                 for case, reply in zip(cases, replies) if reply.text)
    return dict(n=len(cases), mode=mode, seed=1234, width=4, passed_finished=passed,
                retried=sum(bool(r.alarms) for r in replies),
                cancelled_twice=sum(len(r.alarms) == 2 for r in replies),
                finished=sum(bool(r.text) for r in replies), limited=sum(r.limited for r in replies),
                seconds=times(r.elapsed for r in replies), first_alarm_bytes=times(
                    r.alarms[0] for r in replies if r.alarms), wall_seconds=round(elapsed, 2))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--port", type=int, default=8888)
    parser.add_argument("--mode", choices=["budget", "cycle"], required=True)
    parser.add_argument("--archive", type=Path, help="restrict to ten previously repeating r86 prompts")
    args = parser.parse_args()
    require(0 < args.port < 65536)
    if args.archive:
        items = [c for c in load_cases(args.archive) if VisibleLoop().feed(c.answer) is not None]
        require(len(items) == 10 and all(c.limited for c in items))
        prepare_scorer()
    else:
        items = new_cases()
    print(json.dumps(check(items, args.mode, args.port), sort_keys=True, allow_nan=False))


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        raise SystemExit(f"guarded text check failed ({type(exc).__name__})") from None
