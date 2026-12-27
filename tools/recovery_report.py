"""Aggregates only. Keep the paired responses in memory and out of reports."""
from collections import Counter, defaultdict
from dataclasses import dataclass
import math
from statistics import median

from check_cycles import suffix_start
from check_quality import require
from compare_office import interval, paired


@dataclass(repr=False)
class Snapshot:
    result: object
    grades: dict
    periodic: bool
    repeated: bool

    @property
    def passed(self):
        return bool(self.grades["prompt_level_strict"])

    @property
    def empty(self):
        return not self.result.text.strip()


def snapshot(value, grades):
    # Repetition in visible text is descriptive. Some prompts request it.
    raw = value.text.encode()
    words = value.text.split()[-1024:]
    repeated = False
    if len(words) >= 1024:
        grams = {tuple(words[i:i+10]) for i in range(len(words)-9)}
        repeated = len(grams) <= (len(words)-9) / 10
    return Snapshot(value, grades, suffix_start(raw, 4096) is not None, repeated)


def times(values):
    seq = sorted(x for x in values if x is not None)
    if not seq:
        return {"n": 0}
    return dict(n=len(seq), median=round(median(seq), 3),
                p95=round(seq[math.ceil(0.95 * len(seq))-1], 3))


def summary(items, observed=True):
    counts = Counter(n=len(items))
    for item in items:
        r = item.result
        counts.update(item.grades)
        counts.update(empty=int(item.empty), limited=int(r.limited),
                      limited_visible=int(r.limited and not item.empty),
                      visible_finished=int(not r.limited and not item.empty),
                      passed_limited=int(item.passed and r.limited),
                      passed_finished=int(item.passed and not r.limited),
                      tokens=r.tokens, empty_tokens=r.tokens * int(item.empty),
                      periodic=int(item.periodic), repeated=int(item.repeated),
                      periodic_at_limit=int(item.periodic and r.limited),
                      periodic_ok=int(item.periodic and item.passed),
                      periodic_tokens=r.tokens * int(item.periodic),
                      repeated_ok=int((item.periodic or item.repeated) and item.passed))
        if observed:
            counts.update(cached=int(r.reuse > 0), cached_tokens=r.reuse)
        require(not item.empty or not item.passed)
    result = dict(counts)
    result["seconds"] = times(s.result.seconds for s in items)
    if observed:
        result["first_visible"] = times(s.result.first for s in items)
    result["strict95"] = interval(int(counts["prompt_level_strict"]), counts["n"])
    result["finished_strict95"] = interval(counts["passed_finished"], counts["n"])
    return result


def compare(cases, before, after):
    require(before.keys() == after.keys() and len(cases) == len(before))
    pairs_a, pairs_b, deltas = {}, {}, []
    completed_a, completed_b = {}, {}
    counts = Counter()
    for case in cases:
        key = case.key
        a, b = before[key], after[key]
        pairs_a[key] = (key, int(a.passed))
        pairs_b[key] = (key, int(b.passed))
        completed_a[key] = (key, int(a.passed and not a.result.limited))
        completed_b[key] = (key, int(b.passed and not b.result.limited))
        changed = a.result.text != b.result.text
        counts.update(changed=int(changed), unchanged_score_diff=int(not changed and a.passed != b.passed),
                      empty_now_visible=int(a.empty and not b.empty),
                      empty_now_strict=int(a.empty and b.passed),
                      empty_now_finished=int(a.empty and not b.empty and not b.result.limited),
                      empty_now_repeated=int(a.empty and (b.repeated or b.periodic)),
                      empty_now_finished_strict=int(a.empty and b.passed and not b.result.limited),
                      empty_now_periodic=int(a.empty and b.periodic),
                      visible_now_empty=int(not a.empty and b.empty),
                      unchanged_without_trigger=int(not changed and b.result.trigger == "none"),
                      changed_without_trigger=int(changed and b.result.trigger == "none"),
                      loose_gained=int(b.grades["prompt_level_loose"] and not a.grades["prompt_level_loose"]),
                      loose_lost=int(a.grades["prompt_level_loose"] and not b.grades["prompt_level_loose"]))
        if a.result.first is not None and b.result.first is not None:
            deltas.append(b.result.first - a.result.first)
    require(not counts["unchanged_score_diff"])
    finished = paired(completed_a, completed_b)
    return dict(**paired(pairs_a, pairs_b), **counts, first_delta_s=times(deltas), finished=finished,
                gained_finished=finished["other_only"], lost_finished=finished["first_only"])


def report(cases, latest, history, mode):
    require(len(cases) == len(latest) and all(c.key in latest for c in cases))
    overall = summary(list(latest.values()))
    groups = defaultdict(list)
    case_only = Counter()
    official, current = {}, {}
    archive = history.get("archive")
    for case in cases:
        key = case.key
        item = latest[key]
        if archive:
            groups["was_empty" if case.empty else "was_visible"].append(item)
            if case.empty:
                groups["was_loop" if case.loop else "was_silent_nonperiodic"].append(item)
            if case.strict:
                groups["was_strict"].append(item)
            if case.limited and not case.empty:
                groups["was_partial"].append(item)
            official[key] = (key, int(case.strict))
            current[key] = (key, int(item.passed))
            ids = case.meta["instruction_id_list"]
            special = "change_case:capital" in ids or "keywords:letter_frequency" in ids
            groups["letter_or_caps" if special else "other"].append(item)
            if len(ids) == 1 and ids[0] in ("change_case:capital", "change_case:lowercase"):
                text = item.result.text
                matches = text.isupper() if ids[0] == "change_case:capital" else text.islower()
                case_only.update(n=1, matches=int(matches), matches_but_failed=int(matches and not item.passed))
        else:
            require(case.group in ("letters", "words", "capitals", "number"))
            groups[case.group].append(item)
        if mode in ("budget", "cycle"):
            groups[item.result.trigger].append(item)
    result = dict(total=overall, groups={k: summary(v) for k, v in groups.items()},
                  comparisons={label: compare(cases, previous, latest) for label, previous in history.items()})
    if mode in ("budget", "cycle"):
        result["guard"] = dict(triggered=sum(s.result.trigger != "none" for s in latest.values()),
                               thinking=times(s.result.thinking for s in latest.values()),
                               cycle_after=times(s.result.thinking for s in groups.get("cycle", [])),
                               cycle_period=times(s.result.period for s in groups.get("cycle", [])))
    else:
        result["hidden_periodic"] = sum(s.result.hidden_cycle for s in latest.values())
        result["hidden_periodic_empty"] = sum(s.empty and s.result.hidden_cycle for s in latest.values())
    if archive:
        result["reference_rescored"] = summary(list(archive.values()), observed=False)
        result["vs_official"] = paired(official, current)
        result["case_only"] = case_only
    return result
