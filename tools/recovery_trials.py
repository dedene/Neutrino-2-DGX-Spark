#!/usr/bin/env python3
"""Separate, unscored-by-the-kit recovery experiments on an idle Neutrino server."""
import argparse
from concurrent.futures import FIRST_COMPLETED, ThreadPoolExecutor, wait
from dataclasses import dataclass
import http.client
import json
from pathlib import Path
import sys
import time

from check_cycles import suffix_start
from check_quality import require
from recovery_cases import load_cases, new_cases, panel, prepare_scorer, score
from recovery_report import compare, report, snapshot, summary, times
from visible_loop import VisibleLoop


# The two stochastic controls change one setting at a time. At zero temperature
# the decoder bypasses the penalty entirely. Only the separate retry experiment
# combines sampling, a penalty and the previously selected guard.
SETTINGS = {"server": (0., 1.), "off": (0., 1.), "budget": (0., 1.), "cycle": (0., 1.),
            "sample": (0.6, 1.), "penalty": (0.6, 1.05)}


def body(case, mode, seed, *, retry=False):
    require(not retry or mode in ("budget", "cycle"))
    temp, penalty = SETTINGS["penalty" if retry else mode]
    data = {"model": "neutrino-2", "messages": [{"role": "user", "content": case.prompt}],
            "stream": True, "stream_options": {"include_usage": True}, "seed": seed,
            "chat_template_kwargs": {"enable_thinking": True, "reasoning_effort": "medium"},
            "temperature": temp, "repetition_penalty": penalty, "top_p": 0.95, "top_k": 64,
            "max_tokens": 32768}
    # Keep the identical baseline portable across runtimes. Each server
    # retains its own thinking policy when we omit the recipe-specific option.
    if mode != "server":
        data["n2_recovery"] = mode if mode in ("budget", "cycle") else "off"
    return data


@dataclass(repr=False)
class Result:
    text: str
    seconds: float
    first: float | None
    limited: bool
    tokens: int
    hidden_cycle: bool
    trigger: str
    thinking: int
    period: int
    reuse: int


class VisibleRepeat(Exception):
    """The client has seen a full repeating window. Only carry its byte position."""


def consume(stream, start, case, mode, clock=time.perf_counter, *, abort_repeat=False):
    protected = mode in ("budget", "cycle")
    require(not abort_repeat or protected)
    detector = VisibleLoop() if abort_repeat else None
    usage = stop = first = None
    response, private = [], []
    for line in stream:
        if not line.startswith(b"data:"):
            continue
        if line.strip() == b"data: [DONE]":
            break
        chunk = json.loads(line[5:])
        if chunk.get("usage"):
            require(usage is None)
            usage = chunk["usage"]
        for item in chunk["choices"]:
            require(item["index"] == 0 and stop is None)
            delta = item["delta"]
            require(not delta.get("tool_calls"))
            if protected:
                require("reasoning" not in delta and "reasoning_content" not in delta)
            else:
                private.append(delta.get("reasoning_content") or delta.get("reasoning") or "")
            value = delta.get("content") or ""
            if detector and value and (at := detector.feed(value)) is not None:
                raise VisibleRepeat(at)
            if first is None and value.strip():
                first = clock() - start
            response.append(value)
            stop = item.get("finish_reason")
    else:
        raise ValueError("truncated stream")
    elapsed = clock() - start
    require(usage and stop in ("stop", "length"))
    tokens = usage["completion_tokens"]
    n = usage["prompt_tokens"]
    require(0 <= tokens <= 32768 and usage["total_tokens"] == tokens+n)
    require(not case.prompt_tokens or case.prompt_tokens == n)
    require(stop != "length" or tokens == 32768)
    reused = usage["prompt_tokens_details"]["cached_tokens"]
    require(0 <= reused <= n)
    trigger, thinking, p = "none", 0, 0
    if protected:
        info = usage["n2_recovery"]
        trigger, thinking, p = info["trigger"], info["thinking_tokens"], info["period"]
        require(trigger in ("none", "cycle", "budget"))
        require(0 <= thinking <= 4096 and thinking + info["forced_tokens"] <= tokens)
        require(info["forced_tokens"] == (3 if trigger != "none" else 0))
        require((trigger == "budget") == (thinking == 4096))
        if trigger == "cycle":
            require(mode == "cycle" and 1024 <= thinking < 4096 and 1 <= p <= 256)
        else:
            require(p == 0)
    else:
        require("n2_recovery" not in usage)
    visible = "".join(response)
    require(bool(visible.strip()) == (first is not None))
    require(all(t not in visible.lower() for t in ("<|content_thinking|>", "<think>", "</think>")))
    loop = suffix_start("".join(private).encode(), 4096) is not None
    return Result(visible, elapsed, first, stop == "length", tokens, loop, trigger, thinking, p, reused)


def request(port, case, mode, seed, *, retry=False, abort_repeat=False):
    data = json.dumps(body(case, mode, seed, retry=retry), ensure_ascii=False).encode()
    client = http.client.HTTPConnection("127.0.0.1", port, timeout=3600)
    try:
        start = time.perf_counter()
        client.request("POST", "/v1/chat/completions", data, {"Content-Type": "application/json"})
        with client.getresponse() as stream:
            require(stream.status == 200 and stream.getheader("Content-Type", "").startswith("text/event-stream"))
            return consume(stream, start, case, mode, abort_repeat=abort_repeat)
    finally:
        client.close()


def run(cases, mode, args, scorer=score, *, retry=False):
    # Bound in-flight work. On failure finish outstanding requests without
    # submitting more. Only counters and timings leave the client process.
    require(cases and len({c.key for c in cases}) == len(cases))
    begin = time.perf_counter()
    pending, results = {}, {}
    sequence = iter(cases)
    with ThreadPoolExecutor(max_workers=args.width) as pool:
        while len(results) < len(cases):
            while len(pending) < args.width and (case := next(sequence, None)):
                job = pool.submit(request, args.port, case, mode, args.seed, retry=retry)
                pending[job] = case
            ready, _ = wait(pending, return_when=FIRST_COMPLETED)
            for future in ready:
                case = pending.pop(future)
                value = future.result()
                results[case.key] = snapshot(value, scorer(case, value.text))
                if len(results) % 4 == 0 or len(results) == len(cases):
                    label = "retry" if retry else mode
                    print(f"{label} {len(results)}/{len(cases)} elapsed={time.perf_counter()-begin:.1f}s",
                          file=sys.stderr, flush=True)
    return results, time.perf_counter() - begin


def choose_guard(history, durations):
    # Select once, before looking at any second attempt. Keep the two
    # original comparisons and the independent vocabulary test unchanged.
    def finished(label):
        return sum(x.passed and not x.result.limited for x in history[label].values())
    winner = max(("budget", "cycle"), key=lambda m: (finished(m), -durations[m]))
    return winner if finished(winner) > finished("archive") else None


def retry_visible(cases, history, durations, args):
    mode = choose_guard(history, durations)
    stats = dict(mode="retry_visible", guard_mode=mode, seed=args.seed, width=args.width)
    if not mode:
        return stats
    before = history[mode]
    alarm = {c.key: VisibleLoop().feed(before[c.key].result.text) for c in cases}
    repeat = [c for c in cases if alarm[c.key] is not None]
    stats.update(alarm_bytes=times(alarm.values()), requests=len(repeat))
    after = before.copy()
    extra, seconds = 0, 0.
    if repeat:
        # Replay the original plain prompt once, regardless of the grade or
        # stop reason. Always count the second attempt, even if it is worse.
        second, seconds = run(repeat, mode, args, retry=True)
        after.update(second)
        extra = sum(s.result.tokens for s in second.values())
        stats.update(original=summary([before[c.key] for c in repeat]),
                     replacement=summary(list(second.values())),
                     repeated_again=sum(VisibleLoop().feed(s.result.text) is not None for s in second.values()))
    # Only the last attempt per question goes into total. Account for all
    # consumed tokens and both separate wall times explicitly.
    stats.update(total=summary(list(after.values())), vs_guard=compare(cases, before, after),
                 vs_archive=compare(cases, history["archive"], after),
                 tokens_spent=sum(s.result.tokens for s in before.values()) + extra,
                 retry_seconds=round(seconds, 2), first_seconds=round(durations[mode], 2))
    return stats


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path, nargs="?", help="completed r86 run, unnecessary for --set new")
    parser.add_argument("--set", choices=["panel", "full", "new"], required=True)
    parser.add_argument("--modes", nargs="+", required=True, choices=list(SETTINGS),
                        help="server keeps the server's own thinking policy for --set new")
    parser.add_argument("--port", type=int, default=8894)
    parser.add_argument("--width", type=int, default=4, choices=[1, 4])
    parser.add_argument("--seed", type=int, default=1234)
    parser.add_argument("--retry-visible", action="store_true",
                        help="after the full guard comparison, separately retry visible loops once")
    args = parser.parse_args(argv)
    if args.retry_visible and (args.set != "full" or args.modes != ["budget", "cycle"]):
        parser.error("--retry-visible requires --set full --modes budget cycle")
    if len(set(args.modes)) != len(args.modes):
        parser.error("specify each mode only once")
    if "server" in args.modes and (args.set != "new" or args.modes[0] != "server"):
        parser.error("server is a baseline for --set new only")
    if args.set == "new":
        if args.modes[0] not in ("off", "server"):
            parser.error("--set new needs off or server as its first mode for a paired comparison")
        cases = new_cases()
    else:
        if args.archive is None:
            parser.error("panel and full require an archive. Use --set new for the standalone test.")
        cases = load_cases(args.archive)
        if args.set == "panel":
            cases = panel(cases)
        prepare_scorer()
    baseline = {}
    if args.set != "new":
        for c in cases:
            source = Result(c.answer, c.seconds, None, c.limited, c.length, c.loop, "none", 0, 0, 0)
            baseline[c.key] = snapshot(source, score(c, c.answer))
    history = {"archive": baseline} if baseline else {}
    durations = {}
    for mode in args.modes:
        outcomes, elapsed = run(cases, mode, args)
        durations[mode] = elapsed
        result = report(cases, outcomes, history, mode)
        result.update(mode=mode, seed=args.seed, width=args.width, selection=args.set,
                      wall_seconds=round(elapsed, 2), temperature=SETTINGS[mode][0], penalty=SETTINGS[mode][1])
        print(json.dumps(result, sort_keys=True, allow_nan=False), flush=True)
        history[mode] = outcomes
    if args.retry_visible:
        print(json.dumps(retry_visible(cases, history, durations, args),
                         sort_keys=True, allow_nan=False), flush=True)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        import traceback
        trace = ",".join(f"{frame.name}:{frame.lineno}" for frame in traceback.extract_tb(exc.__traceback__)[-5:])
        sys.exit(f"Recovery trial stopped ({type(exc).__name__}, {trace})")
