"""Audit one-turn BFCL calls without retaining prompts or overriding the scorer."""
import ast
from collections import Counter
import json


_REMOVE = str.maketrans("'", '"', " ,./-_*^")


def expand(value, attachments):
    """Resolve Inspect archive references in the scored fields, in memory only."""
    if isinstance(value, str) and value.startswith("attachment://"):
        key = value.removeprefix("attachment://")
        if key not in attachments:
            raise ValueError("unresolved attachment")
        return attachments[key]
    if isinstance(value, list):
        return [expand(v, attachments) for v in value]
    if isinstance(value, dict):
        return {k: expand(v, attachments) for k, v in value.items()}
    return value


def comparable(value, normalize, numbers):
    # Diagnostic relaxations on accepted rows only. These do not replace
    # BFCL's schema checks or change the score in the archive.
    if isinstance(value, str) and normalize:
        return value.translate(_REMOVE).lower()
    if type(value) is int and numbers and abs(value) <= 2**53:
        return float(value)
    if isinstance(value, (list, tuple)):
        return [comparable(x, normalize, numbers) for x in value]
    if isinstance(value, dict):
        return {k: comparable(v, normalize, numbers) for k, v in value.items()}
    return value


def level(call, goal, normalize=False, numbers=False):
    """0..4, from no common name through a literal match of all arguments."""
    (name, spec), = goal.items()
    if name.replace(".", "_") != call["function"]:
        return 0
    args = call.get("arguments")
    if call.get("parse_error") or not isinstance(args, dict) or args.keys() - spec.keys():
        return 1
    # In BFCL an allowed empty string marks an optional argument.
    if any(key not in args and "" not in options for key, options in spec.items()):
        return 1
    if not numbers:
        for key, actual in args.items():
            if not any(type(v) is type(actual) and (v != "" or actual == "") for v in spec[key]):
                return 2

    # JSON serialization distinguishes nested boolean, integer and float values.
    def literal(v):
        return json.dumps(comparable(v, normalize, numbers), allow_nan=False,
                          sort_keys=True, separators=(",", ":"))

    if any(literal(value) not in map(literal, spec[key]) for key, value in args.items()):
        return 3
    return 4


def with_defaults(call, goal, schema):
    """Also allow an omitted optional default or the same default made explicit."""
    if level(call, goal, True, True) == 4:
        return 4
    (name, spec), = goal.items()
    if name.replace(".", "_") != call["function"] or not isinstance(call.get("arguments"), dict):
        return 0
    params = schema.get(name, {})
    adjusted = dict(spec)
    args = dict(call["arguments"])
    for key, prop in params.get("properties", {}).items():
        if key in params.get("required", []) or "default" not in prop:
            continue
        if key in args and key not in spec:
            adjusted[key] = [prop["default"]]
        elif key in spec and key not in args and "" not in spec[key]:
            args[key] = prop["default"]
    return level(dict(call, arguments=args), {name: adjusted}, True, True)


def assigned(matrix, threshold):
    """Maximum matching, so a repeated tool cannot satisfy two goals with one call."""
    links = {}

    def place(call, seen):
        for slot, score in enumerate(matrix[call]):
            if slot in seen or score < threshold:
                continue
            seen.add(slot)
            if slot not in links or place(links[slot], seen):
                links[slot] = call
                return True
        return False

    return sum(place(i, set()) for i in range(len(matrix)))


def tool_stats(sample, correct):
    event, = (ev for ev in sample["events"] if ev["event"] == "model")
    choice, = event["output"]["choices"]
    attachments = sample.get("attachments") or {}
    calls = expand(choice["message"].get("tool_calls") or [], attachments)
    ids = {c.get("id") for c in calls if c.get("id")}
    raw = expand(sample["target"], attachments)
    goals = expand(ast.literal_eval(raw), attachments) if raw else []
    t = Counter(expected_calls=len(goals), bad_ids=int(len(ids) != len(calls)))
    if not goals:
        t["unneeded_calls"] = len(calls)
        t["unneeded_cases"] = int(bool(calls))
        return t
    matrix = [[level(c, goal) for goal in goals] for c in calls]
    matches = [assigned(matrix, i) for i in range(1, 5)]
    t["name_matches"], t["literal_matches"] = matches[0], matches[-1]
    exact = len(goals) == len(calls) == matches[-1]
    t["literal_pass"] = int(exact)
    t["scorer_only"] = int(bool(correct) and not exact)
    t["literal_only"] = int(not correct and exact)
    if t["scorer_only"]:
        for name, strings, numbers in (("string", True, False), ("number", False, True),
                                       ("both", True, True)):
            relaxed = [[level(c, goal, strings, numbers) for goal in goals] for c in calls]
            if len(goals) == len(calls) == assigned(relaxed, 4):
                t["explained_" + name] = 1
                break
        else:
            tools = expand(sample.get("metadata", {}).get("tools", []), attachments)
            schema = {t["name"]: t["parameters"] for t in tools}
            matrix = [[with_defaults(c, g, schema) for g in goals] for c in calls]
            explained = len(goals) == len(calls) == assigned(matrix, 4)
            t["explained_default" if explained else "unexplained"] = 1
    if not correct:
        if len(goals) != len(calls):
            t["loss_count"] = 1
        else:
            for field, n in zip(("name", "field", "type", "value"), matches):
                if n != len(goals):
                    t["loss_" + field] = 1
                    break
    return t
