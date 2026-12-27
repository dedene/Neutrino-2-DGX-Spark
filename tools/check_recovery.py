#!/usr/bin/env python3
"""Check recovery on one local four-slot server. No tools are executed."""
import argparse
from concurrent.futures import ThreadPoolExecutor
import http.client
import json
from pathlib import Path
import sys
import threading

from check_quality import require
from recovery_cases import load_cases, new_cases, panel
from recovery_trials import body
from visible_loop import VisibleLoop


def payload(case, mode, limit, *, retry=False, **opts):
    data = body(case, mode, 1234, retry=retry)
    data.update(stream=False, max_tokens=limit)
    data.pop("stream_options")
    data.update(opts)
    return data


def complete(port, data, expected=200):
    connection = http.client.HTTPConnection("127.0.0.1", port, timeout=600)
    try:
        connection.request("POST", "/v1/chat/completions", json.dumps(data).encode(), {"Content-Type": "application/json"})
        response = connection.getresponse()
        require(response.status == expected)
        raw = response.read()
        if expected != 200:
            return None
        result = json.loads(raw)
    finally:
        connection.close()
    usage = result["usage"]
    require(0 < usage["completion_tokens"] <= data["max_tokens"])
    require(usage["total_tokens"] == usage["completion_tokens"] + usage["prompt_tokens"])
    choice, = result["choices"]
    msg = choice["message"]
    require(msg["role"] == "assistant")
    if data.get("n2_recovery", "off") != "off":
        require(not any(k in msg for k in ("reasoning", "reasoning_content", "tool_calls")))
        require("n2_recovery" in usage)
    else:
        require("n2_recovery" not in usage)
    return result


def same(a, b):
    # Request and tool call IDs intentionally vary. Compare actual arguments.
    def key(data):
        item, = data["choices"]
        msg = item["message"]
        usage = data["usage"]
        return (msg.get("content"), msg.get("reasoning_content"), msg.get("reasoning"), item["finish_reason"],
                [c["function"] for c in msg.get("tool_calls", [])], usage["completion_tokens"],
                usage["prompt_tokens"], usage.get("n2_recovery"))
    return key(a) == key(b)


def run(port, original):
    dummy = {"type": "function", "function": {"name": "lookup", "description": "Simulated lookup",
             "parameters": {"type": "object", "properties": {}, "required": []}}}
    numeric = new_cases()[-1]
    normal = payload(numeric, "budget", 1024)
    high = {"reasoning_effort": "high", "enable_thinking": True}
    disabled = {"enable_thinking": False}
    invalid = [{"n2_recovery": bad} for bad in (False, None, "invalid")]
    invalid += [{"chat_template_kwargs": opt} for opt in (high, disabled)]
    invalid += [{"response_format": {"type": "json_object"}}]
    named = {"type": "function", "function": {"name": "lookup"}}
    invalid += [{"tools": [dummy], "tool_choice": kind} for kind in ("auto", "required", "none", named)]
    for changes in invalid:
        complete(port, {**normal, "max_tokens": 8, **changes}, 400)

    # Natural completion before the cap should have identical visible text,
    # even when opt-in strips the internal channel. No counter crosses requests.
    off = {**normal, "n2_recovery": "off"}
    default = {k: v for k, v in off.items() if k != "n2_recovery"}
    a = complete(port, default)
    b = complete(port, off)
    require(same(a, b) and a["choices"][0]["message"]["content"].strip())
    cold = next(c for c in panel(original) if c.empty and c.loop)
    forced = payload(cold, "budget", 4352)
    tool = payload(numeric, "off", 128, chat_template_kwargs=disabled, tools=[dummy], tool_choice="required")
    ordinary = payload(numeric, "off", 128, chat_template_kwargs=high)
    batch = [forced, normal, ordinary, tool]
    serial = [complete(port, data) for data in batch]
    require(serial[1]["choices"][0]["message"]["content"] == a["choices"][0]["message"]["content"])
    require(serial[1]["usage"]["n2_recovery"]["trigger"] == "none")
    calls = serial[3]["choices"][0]["message"].get("tool_calls")
    require(calls and all(c["function"]["name"] == "lookup" and
                          json.loads(c["function"]["arguments"]) == {} for c in calls))
    barrier = threading.Barrier(4, timeout=20)

    def sync(data):
        barrier.wait()
        return complete(port, data)

    with ThreadPoolExecutor(max_workers=4) as pool:
        parallel = list(pool.map(sync, batch))
    identical = sum(same(x, y) for x, y in zip(serial, parallel))
    require(identical == 4)
    info = serial[0]["usage"]["n2_recovery"]
    require(info["trigger"] == "budget" and info["thinking_tokens"] == 4096 and info["forced_tokens"] == 3)
    # Force the output limit just before the transition. No partial control
    # sequence, no content and no extension of the requested maximum.
    narrow = complete(port, {**forced, "max_tokens": 4099})
    stats = narrow["usage"]
    require(stats["completion_tokens"] == 4099 and narrow["choices"][0]["finish_reason"] == "length")
    require(stats["n2_recovery"]["forced_tokens"] == 0 and not narrow["choices"][0]["message"]["content"])
    # The same prompt with a different policy should not resume the old reply.
    early = complete(port, {**forced, "n2_recovery": "cycle"})
    trigger = early["usage"]["n2_recovery"]["trigger"]
    require(trigger in ("cycle", "budget"))
    require(same(serial[0], complete(port, forced)))
    restored = complete(port, default)
    require(same(restored, a))
    hits = sum(r["usage"]["prompt_tokens_details"]["cached_tokens"] > 0 for r in parallel)
    # Replay four previously repeating, visible replies with seeded sampling
    # and both guard configurations. Report how often the forced path ran.
    flagged = [c for c in original if VisibleLoop().feed(c.answer) is not None]
    require(len(flagged) == 10)
    sampled = [payload(c, m, 4352, retry=True)
               for c, m in zip(flagged, ("budget", "cycle") * 2)]
    individually = [complete(port, data) for data in sampled]
    with ThreadPoolExecutor(max_workers=4) as pool:
        together = list(pool.map(sync, sampled))
    matches = sum(same(x, y) for x, y in zip(individually, together))
    require(matches == len(sampled))
    fired = sum(r["usage"]["n2_recovery"]["trigger"] != "none" for r in together)
    return dict(invalid_400=len(invalid), serial_parallel_same=identical, default_off_same=True,
                cache_hits_parallel=hits, tool_only=True, recovery_reset=True, narrow_no_forcing=True,
                protected=info["trigger"], early=trigger, sampled_same=matches, sampled_forced=fired)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--port", type=int, default=8894)
    args = parser.parse_args()
    try:
        print(json.dumps(run(args.port, load_cases(args.archive)), sort_keys=True))
    except Exception as exc:
        import traceback
        trace = ",".join(f"{frame.name}:{frame.lineno}" for frame in traceback.extract_tb(exc.__traceback__)[-5:])
        sys.exit(f"Recovery smoke failed ({type(exc).__name__}, {trace})")
