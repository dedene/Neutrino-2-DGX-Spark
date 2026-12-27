#!/usr/bin/env python3
"""Check a loopback Neutrino-2 deployment, using simulated tools only.

    python3 -B tools/check.py --url http://127.0.0.1:8889 --parallel 4
    python3 -B tools/check.py --needle 8192 32000

No reply text, hidden reasoning, tool contents or diagnostics from the server
are printed. --needle is an approximate prompt size, report the actual usage.
"""
import argparse
import concurrent.futures
import json
import os
import random
import sys
import time
import urllib.error
import urllib.request


OFF = {"chat_template_kwargs": {"enable_thinking": False}}
EVENT = {"type": "function", "function": {
    "name": "create_event",
    "description": "Create a calendar event.",
    "parameters": {"type": "object", "required": ["title", "date"], "properties": {
        "title": {"type": "string"},
        "date": {"type": "string", "description": "ISO date, YYYY-MM-DD"}}}}}
ASK = "Add a calendar event titled Sprint Review on 12 March 2027."


def user(prompt):
    return {"role": "user", "content": prompt}


def visible(message):
    return (message.get("content") or "").strip()


def thinking(message):
    return bool((message.get("reasoning_content") or message.get("reasoning") or "").strip())


def clean(text):
    return not any(t in text.lower() for t in ("<think", "</think", "<|content", "<|message", "<|end_message"))


class Server:
    def __init__(self, base, model):
        self.base = base.rstrip("/")
        self.model = model

    def request(self, path, body=None):
        data = json.dumps(body).encode() if body is not None else None
        req = urllib.request.Request(self.base + path, data, {"Content-Type": "application/json"})
        return urllib.request.urlopen(req, timeout=3600)

    def complete(self, messages, **options):
        body = {"messages": messages, "model": self.model, "temperature": 0, "max_tokens": 256, **options}
        with self.request("/v1/chat/completions", body) as f:
            reply = json.load(f)
        choice = reply["choices"][0]
        msg = choice["message"]
        if not clean(visible(msg)):
            raise ValueError("unparsed marker")
        return msg, choice["finish_reason"], reply["usage"]

    def listed(self):
        with self.request("/v1/models") as f:
            ids = [r["id"] for r in json.load(f)["data"]]
        return self.model in ids, f"{len(ids)} model(s)"

    def arithmetic(self, off=True, implicit=False):
        if off:
            msg, stop, usage = self.complete([user("What is 17 + 25? Digits only.")], **({} if implicit else OFF))
            ok = "42" in visible(msg) and not thinking(msg)
        else:
            msg, stop, usage = self.complete([user("A notebook costs 4 euros and a pen costs 1.50 euros. "
                "How much do 3 notebooks and 2 pens cost, in euros? Reply with the number only.")],
                max_tokens=4096, chat_template_kwargs={"enable_thinking": True, "reasoning_effort": "medium"})
            ok = "15" in visible(msg) and thinking(msg)
        return ok and stop == "stop", f"reasoning present={thinking(msg)}, tokens={usage['completion_tokens']}"

    def tools(self, choice="auto", effort="medium"):
        # Auto must always be free to answer with text. Check the no-thinking
        # parser separately with an explicitly required call.
        msg, stop, _ = self.complete([user(ASK)], tools=[EVENT], tool_choice=choice,
                                     max_tokens=1024, reasoning_effort=effort)
        calls = msg.get("tool_calls") or []
        if len(calls) != 1 or stop != "tool_calls" or (effort == "none" and thinking(msg)):
            return False, f"{len(calls)} call(s), tool required={choice == 'required'}"
        call = calls[0]
        fn = call["function"]
        args = json.loads(fn["arguments"])
        ok = (call.get("id") and fn["name"] == "create_event" and args.get("date") == "2027-03-12"
              and args.get("title") == "Sprint Review")
        if ok and choice == "auto":
            self.event = msg
        return bool(ok), f"correct function and arguments={bool(ok)}"

    def no_call(self):
        msg, stop, _ = self.complete([user("Calculate 7 times 6. Answer with the number.")],
                                     tools=[EVENT], tool_choice="auto", **OFF)
        ok = stop == "stop" and "42" in visible(msg) and not msg.get("tool_calls") and not thinking(msg)
        return ok, f"unrelated tool left unused={not msg.get('tool_calls')}"

    def slots(self, n):
        with self.request("/props") as f:
            props = json.load(f)
        total, peak = props["total_slots"], props["peak"]
        return total >= n and peak >= n, f"slots={total}, simultaneous={peak}"

    def tool_result(self):
        if not hasattr(self, "event"):
            return False, "no valid preceding call"
        tool = {"role": "tool", "tool_call_id": self.event["tool_calls"][0]["id"],
                "content": json.dumps({"ok": True, "event_id": "EV-4471"})}
        msg, stop, _ = self.complete([user(ASK), self.event, tool,
            user("Which event ID did the calendar return?")], tools=[EVENT], max_tokens=1024, reasoning_effort="medium")
        ok = "EV-4471" in visible(msg) and not msg.get("tool_calls")
        return ok and stop == "stop", f"simulated event ID returned={ok}"

    def streaming(self):
        body = {"model": self.model, "messages": [user("What is the capital of Belgium? One word.")],
                "temperature": 0, "stream": True, "stream_options": {"include_usage": True},
                "max_tokens": 128, **OFF}
        parts, done, usage, stop = [], False, False, False
        with self.request("/v1/chat/completions", body) as f:
            for raw in f:
                if not raw.startswith(b"data:"):
                    continue
                payload = raw[5:].strip()
                if payload == b"[DONE]":
                    done = True
                    break
                event = json.loads(payload)
                usage |= bool(event.get("usage"))
                for c in event["choices"]:
                    stop |= c.get("finish_reason") == "stop"
                    d = c.get("delta") or {}
                    if thinking(d):
                        return False, "unexpected reasoning"
                    parts.append(d.get("content") or "")
        answer = "".join(parts)
        return clean(answer) and "Brussels" in answer and done and usage and stop, f"{len(parts)} deltas, usage={usage}"

    def dutch(self):
        msg, stop, _ = self.complete([user("Wat is de hoofdstad van de provincie West-Vlaanderen? "
                                      "Antwoord in één Nederlandse zin.")], **OFF)
        answer = visible(msg).lower()
        return stop == "stop" and "hoofdstad" in answer and not thinking(msg), f"Brugge mentioned={'brugge' in answer}"

    def parallel(self, n):
        def task(i):
            number = str(71935271 + i * 76973)
            msg, stop, _ = self.complete([user(f"Repeat this exact number and nothing else: {number}")], **OFF)
            return stop == "stop" and number == visible(msg) and not thinking(msg)
        with concurrent.futures.ThreadPoolExecutor(n) as pool:
            good = sum(pool.map(task, range(n)))
        return good == n, f"{good}/{n} distinct synthetic replies"

    def needle(self, tokens):
        rng = random.Random(tokens)
        marker = str(rng.randrange(10**7, 10**8))
        lines = [f"2026-10-08T{rng.randrange(24):02}:{rng.randrange(60):02}:{rng.randrange(60):02}Z "
                 f"worker-{rng.randrange(64):02} GET /api/v2/orders/{rng.randrange(10**6)} -> "
                 f"200 in {rng.randrange(2, 900)} ms" for _ in range(tokens // 40)]
        depth = rng.uniform(.1, .9)
        lines.insert(int(len(lines) * depth), f"NOTICE sample number for tonight is {marker}")
        prompt = "\n".join(lines) + "\n\nWhat is tonight's sample number? Reply with the number only."
        start = time.monotonic()
        msg, stop, usage = self.complete([user(prompt)], **OFF)
        n = usage["prompt_tokens"]
        return stop == "stop" and marker in visible(msg), f"{n} tokens, depth {depth:.0%}, {time.monotonic()-start:.1f} s"


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--url", default=os.environ.get("N2_URL", "http://127.0.0.1:8888"))
    parser.add_argument("--model", default=os.environ.get("SERVED_NAME", "neutrino-2"))
    parser.add_argument("--parallel", type=int, default=int(os.environ.get("PARALLEL", 4)), choices=range(1, 5))
    parser.add_argument("--needle", type=int, nargs="+", default=[])
    args = parser.parse_args()
    srv = Server(args.url, args.model)
    checks = [
        ("model listed", srv.listed),
        ("alias", lambda: (None, "any model ID accepted")),
        ("thinking off", srv.arithmetic),
        ("thinking on", lambda: srv.arithmetic(False)),
        ("tool call", srv.tools),
        ("tool round trip", srv.tool_result),
        ("required, off", lambda: srv.tools("required", "none")),
        ("unrelated tool, off", srv.no_call),
        ("streaming", srv.streaming),
        ("Dutch", srv.dutch),
        ("vision", lambda: (None, "text-only model")),
        ("concurrent requests", lambda: srv.parallel(args.parallel)),
        ("bench ready", lambda: srv.slots(args.parallel)),
    ]
    if os.environ.get("ENABLE_THINKING", "on") in ("off", "0", "false"):
        checks.append(("implicit off", lambda: srv.arithmetic(implicit=True)))
    checks += [(f"needle {n}", lambda n=n: srv.needle(n)) for n in args.needle]
    failures = 0
    for name, run in checks:
        try:
            ok, detail = run()
        except urllib.error.HTTPError as error:
            ok, detail = False, f"HTTP {error.code}"
        except (ValueError, KeyError, TypeError, IndexError, OSError) as error:
            ok, detail = False, type(error).__name__
        print(f"{'skip' if ok is None else 'ok  ' if ok else 'FAIL'}  {name:20} {detail}", flush=True)
        failures += ok is False
    return int(bool(failures))


if __name__ == "__main__":
    sys.exit(main())
