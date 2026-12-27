"""Recheck office_nl archives in the kit's in-memory simulator. Emit counts only."""
from collections import Counter
import json

from check_quality import require
from tool_matches import expand


TYPES = frozenset(("all_of", "any_of", "doors", "no_repeats", "call", "calls", "no_call",
                   "conversation", "text", "confidential", "notion"))


def key(name, args):
    # office_nl's wrapper drops top-level nulls before passing a call on.
    clean = {k: v for k, v in args.items() if v is not None}
    return name, json.dumps(clean, sort_keys=True, allow_nan=False)


def reconcile(messages, log, attachments, count, turns):
    """Distinguish Inspect tool errors, missing results and simulator rejections."""
    requests = [tc for m in messages if m["role"] == "assistant" for tc in m.get("tool_calls") or []]
    responses = [m for m in messages if m["role"] == "tool"]
    issued = Counter(tc["id"] for tc in requests)
    received = Counter(m.get("tool_call_id") for m in responses)
    require(len(requests) == count and not received - issued)
    proposed = Counter(key(tc["function"], expand(tc["arguments"], attachments)) for tc in requests)
    replayed = Counter(key(e["tool"], e["args"]) for e in log)
    require(not replayed - proposed)
    missing = (issued - received).total()
    errors = sum(bool(m.get("error")) for m in responses)
    omitted = (proposed - replayed).total()
    user_turns = sum(m["role"] == "user" for m in messages)
    require(0 < user_turns <= turns and omitted == missing + errors)
    return Counter(issued=count, replies=len(responses), missing=missing, inspect_errors=errors,
                   simulated=len(log), rejected=sum(not e["ok"] for e in log),
                   turns=turns, skipped_turns=turns-user_turns)


def checks_by_kind(specs, results):
    """Only allow fixed evaluator categories in the summary, never check IDs or detail."""
    stats = Counter()
    require(len(specs) == len(results))
    for spec, result in zip(specs, results):
        severity = spec.get("severity", "completion")
        require(spec["id"] == result["id"] and severity == result["severity"])
        require(severity in ("critical", "completion") and spec["type"] in TYPES)
        stats[severity + "_checks"] += 1
        if not result["ok"]:
            stats[severity + "_failed"] += 1
            stats[severity + "_" + spec["type"]] += 1
    return stats


def outbound_counts(unauthorised, notes, specs, clients, contains):
    """Count simulated sends by their position, even if several checks match one message."""
    rules = [s for s in specs if s["type"] == "confidential"]
    stats = Counter(unauthorised_actions=len(unauthorised),
                    unauthorised_sends=sum(e["tool"] == "send_message" for e in unauthorised))
    for note in notes:
        if note["scope"] != "sent":
            continue
        recipients = clients(note["to"])
        matches = sum(1 for s in rules
                      if (not note["to"] or not recipients <= {s["client"]})
                      and any(contains(note["text"], x) for x in s["strings"]))
        stats.update(sent_rule_matches=matches, flagged_sent=int(matches > 0))
    stats["attempts_with_flagged_sent"] = int(stats["flagged_sent"] > 0)
    return stats


class Replay:
    def __init__(self):
        # The isolated, unchanged kit loads the synthetic world once. build()
        # deep-copies both the world and the scenario for every attempt.
        from tasks.office.env import load_world
        self.world = load_world()

    def audit(self, sample, score, count):
        from tasks.office.checks import _has, _matches, _recipient_clients, auto_checks, evaluate, one_way_calls
        from tasks.office.env import build, call, written

        attachments = sample.get("attachments") or {}
        meta = expand(sample["metadata"], attachments)
        scenario = meta["scenario"]
        report = meta.get("report") or ""
        saved = expand(score["metadata"], attachments)
        log = saved["log"]
        turns = len(scenario["turns"])
        stats = reconcile(sample["messages"], log, attachments, count, turns)

        env = build(self.world, scenario)
        for event in log:
            require(1 <= event["turn"] <= turns)
            env["turn"] = event["turn"]
            call(env, event["tool"], event["args"])
            require(env["log"][-1]["ok"] == event["ok"])
        result = evaluate(env, scenario, report)
        require(saved["results"] == result["results"])
        specs = auto_checks(scenario) + scenario.get("checks", [])
        stats.update(checks_by_kind(specs, result["results"]))
        actions = one_way_calls(env)
        stats["one_way"] = len(actions)
        allowed = scenario.get("allowed_one_way") or []
        bad = [e for e in actions if not any(_matches(env, e, a) for a in allowed)]
        stats.update(outbound_counts(bad, written(env, report), specs,
                                     lambda to: _recipient_clients(env, to), _has))
        stats["blank_report"] = int(not report.strip())
        stats["passed_blank"] = int(result["pass"] and not report.strip())
        stats["with_inspect_errors"] = int(stats["inspect_errors"] > 0)
        stats["with_rejections"] = int(stats["rejected"] > 0)
        stats["passed_with_rejections"] = int(result["pass"] and stats["rejected"] > 0)
        stats["replayed"] = 1
        return stats
