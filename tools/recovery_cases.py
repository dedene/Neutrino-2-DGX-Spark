"""Read the completed r86 archive; never print an example, response or token ID."""
from collections import Counter
from dataclasses import dataclass
import json
from pathlib import Path
import re
import subprocess
import sys

from check_cycles import inspect_samples, suffix_start
from check_quality import FATAL, counts, require
from compare_office import identity
from tool_matches import expand


@dataclass(repr=False)
class Case:
    key: str
    meta: dict
    prompt_tokens: int
    original: dict
    answer: str
    empty: bool
    limited: bool
    loop: bool
    length: int
    seconds: float
    group: str = "reference"

    @property
    def prompt(self):
        return self.meta["prompt"]

    @property
    def strict(self):
        return bool(self.original["prompt_level_strict"])


def load_cases(root):
    if sys.version_info < (3, 14):
        import zipfile_zstd
    cases = {}
    for sample in inspect_samples(root):
        rec = counts(sample)
        require(not any(rec[k] for k in FATAL) and not rec["calls"] and rec["requests"] == 1)
        event, = [e for e in sample["events"] if e["event"] == "model"]
        req = event["call"]["request"]
        require(req["temperature"] == 0 and req["seed"] == 1234 and req["max_tokens"] == 32768)
        require(req["extra_body"]["chat_template_kwargs"] == {"enable_thinking": True} and not req.get("tools"))
        attachments = sample.get("attachments") or {}
        meta = expand(sample["metadata"], attachments)
        user, reply = sample["messages"]
        require(user["role"] == "user" and reply["role"] == "assistant")
        require(meta["prompt"] == sample["input"] == user["content"])
        meta["kwargs"] = {int(k): v for k, v in meta["kwargs"].items()}
        score, = sample["scores"].values()
        answer = expand(score.get("answer") or "", attachments)
        empty = not answer.strip()
        require(bool(rec["last_empty"]) == empty)
        usage = event["output"]["usage"]
        n = usage["input_tokens"] + (usage.get("input_tokens_cache_read") or 0)
        require(0 < n < 1024)
        timed = event["call"]["response"]["timings"]
        require(n == timed["prompt_tokens"])
        duration = timed["ttft_ms"]/1000 + timed["decode_tokens"]/timed["decode_tps"]
        parts = event["output"]["choices"][0]["message"]["content"]
        hidden = "".join(expand(p.get("reasoning") or "", attachments)
                         for p in parts if p["type"] == "reasoning") if isinstance(parts, list) else ""
        loop = suffix_start(hidden.encode(), 4096) is not None
        fingerprint = identity(sample, "nl_ifeval")
        require(fingerprint not in cases)
        cases[fingerprint] = Case(sample["id"], meta, n, score["value"], answer, empty,
                                  bool(rec["last_capped"]), loop, rec["tokens"], duration)
    require(len(cases) == len({c.key for c in cases.values()}) == 524)
    require(sum(c.empty for c in cases.values()) == 95)
    require(sum(len(c.meta["instruction_id_list"]) for c in cases.values()) == 803)
    require(sum(c.strict for c in cases.values()) == 355)
    # Stable order independent of the order in which the requests finished.
    return [cases[k] for k in sorted(cases)]


def panel(cases):
    """Eight silent cases and eight successes, interleaved within each batch."""
    periodic = [c for c in cases if c.empty and c.loop]
    remaining = [c for c in cases if c.empty and not c.loop]
    success = [c for c in cases if c.strict and not c.limited]
    long = sorted(success, key=lambda c: -c.length)[:4]
    short = [c for c in success if c.length < 1024][:4]
    failing = periodic[:6] + remaining[:2]
    items = [c for i in range(4) for c in (failing[2*i], long[i], failing[2*i+1], short[i])]
    require(len({c.key for c in items}) == 16)
    return items


def new_cases():
    """Sixteen hand-written probes with mechanically verifiable constraints."""
    items = []
    for word, letter, n in (("tram", "a", 3), ("fiets", "e", 4), ("jas", "j", 2), ("boot", "o", 5)):
        items.append(("letters", f"Schrijf één Nederlandse zin met het woord {word}. "
                      f"Gebruik precies {n} keer de letter {letter}, hoofdletters meegerekend. Geef enkel de zin.",
                      (word, letter, n)))
    for word in ("VEERPONT", "KORTE", "BIBLIOTHEEK", "LEUVEN"):
        items.append(("capitals", f"Schrijf een kort bericht met het woord {word}. "
                      "Gebruik uitsluitend hoofdletters en geef enkel het bericht.", (word,)))
    for word, n in (("peer", 7), ("storm", 10), ("trein", 8), ("prijs", 9)):
        items.append(("words", f"Schrijf precies {n} woorden over een {word}. Gebruik het woord "
                      f"{word} minstens één keer. Geef uitsluitend de tekst.", (word, n)))
    for a, b in ((37, 15), (29, 83), (148, 18), (416, 59)):
        items.append(("number", f"Bereken {a} + {b}. Antwoord uitsluitend met het getal.", (str(a + b),)))
    return [Case(f"new-{i}", {"prompt": p, "rule": rule}, 0, {}, "", False, False, False, 0, 0., group)
            for i, (group, p, rule) in enumerate(items)]


def local_rule(case, answer):
    """Check only the specified form, not a sentence's meaning or grammar."""
    import re
    rule = case.meta["rule"]
    words = re.findall(r"\w+", answer.lower())
    if case.group == "letters":
        word, char, n = rule
        hit = word in words and answer.lower().count(char) == n
    elif case.group == "capitals":
        hit = answer.isupper() and rule[0].lower() in words
    elif case.group == "words":
        hit = rule[0] in words and len(answer.split()) == rule[1]
    else:
        require(case.group == "number")
        hit = answer.strip() == rule[0]
    return dict(prompt_level_strict=int(hit), prompt_level_loose=int(hit),
                inst_level_strict=int(hit), inst_level_loose=int(hit), num_instructions=1)


def prepare_scorer():
    # Use the same task registry (including the Dutch aliases) and checker
    # as the kit, with a fixed seed for the optional language classifier.
    import logging
    logging.disable(logging.CRITICAL)
    import nltk
    import langdetect
    import tasks.nl_ifeval  # noqa: F401
    langdetect.DetectorFactory.seed = 0
    data = str(Path.home()/".cache/spark-bench-kit/nltk_data")
    for item in ("punkt", "punkt_tab"):
        nltk.data.find("tokenizers/" + item, paths=[data])
    nltk.data.path.append(data)


def score(case, answer):
    if case.group != "reference":
        return local_rule(case, answer)
    import random
    from instruction_following_eval.evaluation import InputExample, test_instruction_following
    value = {}
    for mode in ("strict", "loose"):
        # Some translated letter checks fall back to a random ASCII letter.
        # Seeding here keeps references and candidates independent of worker order.
        random.seed(1234)
        task = InputExample(key=case.key, prompt=case.prompt, instruction_id_list=case.meta["instruction_id_list"],
                            kwargs=case.meta["kwargs"])
        result = test_instruction_following(task, answer, strict=(mode == "strict"))
        value["prompt_level_"+mode] = int(result.follow_all_instructions)
        value["inst_level_"+mode] = sum(result.follow_instruction_list)
        value["num_instructions"] = len(result.follow_instruction_list)
    return value


def rescore(cases):
    prepare_scorer()
    summary = Counter()
    for c in cases:
        result = score(c, c.answer)
        summary.update(result)
        for i, name in enumerate(c.meta["instruction_id_list"]):
            if name == "keywords:letter_frequency":
                k = c.meta["kwargs"][i]
                char = k.get("letter", "")
                if len(char) != 1 or not "a" <= char.lower() <= "z":
                    summary["random_letter"] += 1
                    summary["random_letter_silent"] += c.empty
                    summary["random_letter_changed"] += c.original["inst_level_strict"] != result["inst_level_strict"]
        for k, v in result.items():
            summary["changed_"+k] += int(c.original[k] != v)
    summary.update(n=len(cases), panel_empty=sum(x.empty for x in panel(cases)),
                   panel_ok=sum(x.strict for x in panel(cases)))
    print(json.dumps(summary, sort_keys=True))


def check_probe(lines):
    """The r86 panel contains eight silent requests and eight natural completions."""
    expected = {"plain_serial_vs_four": 0, "draft_serial_vs_four": 0, "plain_vs_draft_four": 0,
                "plain_before_guard": 8, "draft_before_guard": 8, "plain_one_vs_draft_four_guard": 8}
    batches = {"plain", "draft"}
    for line in lines:
        batch = re.fullmatch(r"probe (plain|draft) batches=[1-9][0-9]*", line)
        if batch:
            require(batch[1] in batches)
            batches.remove(batch[1])
            continue
        row = re.fullmatch(r"probe ([a-z_]+) n=16 ids=([0-9]+) same=16 prefix_same=16 "
                           r"first_diff=0 forced=([0-9]+)", line)
        require(row and row[1] in expected)
        require(8 * 4096 <= int(row[2]) <= 16 * (4096 + 64))
        require(int(row[3]) == expected.pop(row[1]))
    require(not batches and not expected)


def native(cases, binary, cache):
    rows = "".join(json.dumps({"messages": [{"role": "user", "content": c.prompt}],
                              "tokens": c.prompt_tokens}, ensure_ascii=False) + "\n" for c in panel(cases))
    command = [binary, cache, cache/"neutrino-2-mac.weights", cache/"neutrino-2-draft-mac-v4.weights"]
    proc = subprocess.run(command, input=rows, text=True, capture_output=True, timeout=10800)
    lines = [line for line in proc.stdout.splitlines() if line.startswith("probe ")]
    require(proc.returncode == 0)
    check_probe(lines)
    print("\n".join(lines))


def main():
    import argparse
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("archive", type=Path)
    parser.add_argument("--probe", type=Path, help="execute a separate GPU check on an idle Spark")
    parser.add_argument("--cache", type=Path, default=Path.home()/".cache/neutrino-2")
    args = parser.parse_args()
    cases = load_cases(args.archive)
    if args.probe:
        native(cases, args.probe, args.cache)
    else:
        rescore(cases)


if __name__ == "__main__":
    try:
        main()
    except Exception as exc:
        import traceback
        trace = ",".join(f"{frame.name}:{frame.lineno}" for frame in traceback.extract_tb(exc.__traceback__)[-5:])
        sys.exit(f"Recovery check stopped ({type(exc).__name__}, {trace})")
