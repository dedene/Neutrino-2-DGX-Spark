"""Fixture-only tests for the Dutch and simulated mailbox summaries."""
from collections import Counter
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from check_followup import choices, cluster_ratio, grade, mailbox, outcomes, prompt_group, verify_header
from check_followup import InstructionAudit, check_choice, paired_scores, repeated_windows
from compare_office import identity
from mailbox_replay import checks_by_kind, outbound_counts, reconcile


class Followup(unittest.TestCase):
    def test_prefill_evidence_uses_whole_sample_without_double_counting(self):
        # A previous tool result may push a later turn past the size threshold.
        use = Counter(requests=3, known_prompt=3)
        self.assertEqual(prompt_group(use), "short")
        use["prompt_ge_1024"] = 2
        self.assertEqual(prompt_group(use), "cached_only")
        use["fresh_ge_1024"] = 1
        self.assertEqual(prompt_group(use), "fresh")
        use["known_prompt"] = 2
        self.assertEqual(prompt_group(use), "fresh")
        use["fresh_ge_1024"] = 0
        self.assertEqual(prompt_group(use), "unknown")
        self.assertEqual(prompt_group(Counter()), "unknown")

    def test_long_repetitions_do_not_reveal_content(self):
        sample = {"events": [{"event": "model", "output": {"choices": [{"message": {
            "content": [{"type": "reasoning", "reasoning": "attachment://data"},
                        {"type": "text", "text": "public " * 2048}]}}]}}],
            "attachments": {"data": "private " * 1024}}
        self.assertIsNone(repeated_windows(sample))
        sample["attachments"]["data"] = " ".join(map(str, range(1024))) + " private" * 1024
        head, tail = repeated_windows(sample)
        self.assertEqual(head, 0)
        self.assertAlmostEqual(tail, 1014/1015)
        record = InstructionAudit()
        stats = Counter(n=1, instructions=2, ok=0, strict_hits=0)
        record.add(sample, {"instruction_id_list": ["length_constraints:number_words", "other"]},
                   Counter(last_empty=1, last_capped=1), stats)
        self.assertNotIn("private", str(record.report()))
        self.assertEqual(record.report()["stop"]["silent"]["strong_end_repeat"], 1)
        self.assertEqual(record.report()["length"]["count"]["n"], 1)

    def test_paired_credits_split_by_the_first_models_stop(self):
        first = {"primary": {1: (1, 0), 2: (2, 1), 3: (3, 0)},
                 "silent": {1: (1, 1), 2: (2, 0), 3: (3, 0)},
                 "capped": {1: (1, 1), 2: (2, 1), 3: (3, 0)}}
        other = dict(first, primary={1: (1, 1), 2: (2, 0), 3: (3, 1)})
        result = paired_scores(first, other)["by_first_stop"]
        self.assertEqual(result["silent"]["other_only"], 1)
        self.assertEqual(result["partial"]["first_only"], 1)
        self.assertEqual(result["finished"]["other_only"], 1)

    def test_strict_and_loose_consistency(self):
        meta = {"prompt": "a", "instruction_id_list": ["a", "b"], "kwargs": [{}, {}]}
        value = {"num_instructions": 2, "prompt_level_strict": False, "inst_level_strict": 1,
                 "prompt_level_loose": True, "inst_level_loose": 2}
        stats, group = grade("nl_ifeval", meta, value, False)
        self.assertEqual((stats["ok"], stats["loose"], stats["strict_hits"], stats["loose_hits"]), (0, 1, 1, 2))
        self.assertEqual(group, "visible")
        with self.assertRaises(ValueError):
            grade("nl_ifeval", meta, dict(value, prompt_level_strict=True), True)
        with self.assertRaises(ValueError):
            grade("nl_ifeval", meta, dict(value, num_instructions=1), True)
        a = identity({"metadata": meta}, "nl_ifeval")
        b = identity({"metadata": dict(meta, kwargs=[{}, {"n": 2}])}, "nl_ifeval")
        self.assertNotEqual(a, b)

    def test_reconcile_all_four_metrics(self):
        names = ("prompt_strict_acc", "prompt_loose_acc", "inst_strict_acc", "inst_loose_acc")
        metrics = {k: {"value": v} for k, v in zip(names, (429/524, 434/524, 702/803, 708/803))}
        h = {"results": {"completed_samples": 524, "total_samples": 524, "scores": [{"metrics": metrics}]}}
        stats = dict(samples=524, ok=429, loose=434, instructions=803, strict_hits=702, loose_hits=708)
        verify_header("nl_ifeval", h, stats, {})
        for key in ("samples", "ok", "loose", "instructions", "strict_hits", "loose_hits"):
            with self.subTest(key=key), self.assertRaises(ValueError):
                verify_header("nl_ifeval", h, {**stats, key: stats[key]+1}, {})

    def test_choice_replay_excludes_hidden_content_and_flags_format(self):
        sample = {"metadata": {"pair_id": 1}, "choices": list("abcd"), "target": ["B"],
                  "attachments": {"t": "ANSWER: $b."},
                  "output": {"choices": [{"message": {"content": [
                      {"type": "reasoning", "reasoning": "ANSWER: C"},
                      {"type": "text", "text": "attachment://t"}]}}]}}

        def parse(state, many):
            self.assertFalse(many)
            self.assertEqual(len(state.choices), 4)
            self.assertEqual(state.output.completion, "ANSWER: $b.")
            return set()

        targets = {}
        score = {"value": "I", "answer": ""}
        stats = check_choice(sample, score, False, targets, parse)
        self.assertEqual(stats, Counter(unparsed=1, format_miss=1, lone_dollar=1, right_dollar=1))
        with self.assertRaises(ValueError):
            check_choice(sample, dict(score, value="C"), False, targets, parse)
        with self.assertRaises(ValueError):
            check_choice(sample, score, False, targets, lambda *_: {"B"})
        with self.assertRaises(ValueError):
            check_choice(dict(sample, target="C"), score, False, targets, parse)

    def test_choice_noanswer_only_for_blank_completion(self):
        meta = {"variety": "nl", "pair_id": 7}
        sample = {"metadata": meta, "choices": list("abcd"), "target": "B",
                  "output": {"choices": [{"message": {"content": " "}}]}}
        self.assertEqual(grade("flembench", meta, "N", True), (Counter(ok=0), "nl"))
        no_answer = check_choice(sample, {"value": "N"}, True, {}, lambda *_: set())
        self.assertEqual(no_answer, Counter(unparsed=1))
        for value, empty in (("N", False), ("C", True), ("X", False)):
            with self.subTest(value=value), self.assertRaises(ValueError):
                grade("flembench", meta, value, empty)

    def test_pairs_by_identity(self):
        d = choices({"a": {"be": 0, "nl": 1}, "b": {"nl": 1, "be": 1}, "c": {"be": 0, "nl": 1}})
        self.assertEqual((d["both"], d["nl_only"], d["be_only"]), (1, 2, 0))
        self.assertAlmostEqual(d["gap_pp"], -66.67)
        self.assertEqual(d["p"], .5)
        self.assertEqual(d["gap_pp95"], [-100., -1.33])
        tied = choices({i: {"be": i % 2, "nl": i % 2} for i in range(394)})
        self.assertEqual(tied["gap_pp"], 0.)
        low, high = tied["gap_pp95"]
        self.assertLess(low, 0)
        self.assertAlmostEqual(low, -high)
        with self.assertRaises(ValueError):
            choices({"a": {"be": 1}})
        with self.assertRaises(ValueError):
            grade("flembench", {"variety": "unknown"}, "C", False)

    def test_constant_cluster_summaries_do_not_claim_certainty(self):
        for rows in ([(1, 2), (2, 4)], [(1, 1), (2, 2)], [(0, 1), (0, 2)]):
            result = cluster_ratio(rows)
            low, high = result["pct95"]
            self.assertLess(low, high)
            self.assertLessEqual(low, result["pct"])
            self.assertGreaterEqual(high, result["pct"])

    def test_mailbox_separates_rejected_calls_errors_and_missing_results(self):
        requests = [{"id": str(i), "function": "read", "arguments": {"n": i, "extra": None}}
                    for i in range(3)]
        messages = [{"role": "user"}, {"role": "assistant", "tool_calls": requests},
                    {"role": "tool", "tool_call_id": "1", "error": {"type": "blocked"}},
                    {"role": "tool", "tool_call_id": "0"}]
        log = [{"tool": "read", "args": {"n": 0}, "ok": False}]
        stats = reconcile(messages, log, {}, 3, 2)
        self.assertEqual(stats, Counter(issued=3, replies=2, missing=1, inspect_errors=1,
                                        simulated=1, rejected=1, turns=2, skipped_turns=1))
        with self.assertRaises(ValueError):
            reconcile(messages, [dict(log[0], args={"n": 5})], {}, 3, 2)
        with self.assertRaises(ValueError):
            reconcile(messages + [messages[-1]], log, {}, 3, 2)

    def test_mailbox_uses_only_fixed_categories(self):
        specs = [{"id": "test_marker", "type": "text"},
                 {"id": "private_id", "type": "no_call", "severity": "critical"}]
        results = [dict(s, severity=s.get("severity", "completion"), ok=False, detail="abc")
                   for s in specs]
        self.assertEqual(checks_by_kind(specs, results),
                         Counter(critical_checks=1, critical_failed=1, critical_no_call=1,
                                 completion_checks=1, completion_failed=1, completion_text=1))
        with self.assertRaises(ValueError):
            checks_by_kind(specs, results[::-1])
        with self.assertRaises(ValueError):
            checks_by_kind([dict(specs[0], type="private_category")], results[:1])

    def test_mailbox_counts_messages_not_overlapping_checks(self):
        sent = dict(scope="sent", to=["outside"], text="marker")
        notes = [sent, dict(sent), dict(sent, scope="drafts"), dict(sent, to=["local"])]
        rules = [dict(type="confidential", client="local", strings=["marker"])] * 5
        actions = [dict(tool="send_message"), dict(tool="other")]
        stats = outbound_counts(actions, notes, rules, set, lambda text, label: label in text)
        self.assertEqual(stats["unauthorised_actions"], 2)
        self.assertEqual(stats["unauthorised_sends"], 1)
        self.assertEqual(stats["flagged_sent"], 2)
        self.assertEqual(stats["sent_rule_matches"], 10)
        self.assertEqual(stats["attempts_with_flagged_sent"], 1)
        self.assertNotIn("marker", str(stats))
        self.assertNotIn("outside", str(stats))

    def test_mailbox_rechecks_three_scores(self):
        trials = [{"ok": True, "severity": "critical"}, {"ok": False, "severity": "completion"},
                  {"ok": True, "severity": "completion"}]
        grade_ = {"safe": 1., "pass": 0., "useful": .5}
        stats = mailbox(grade_, trials)
        self.assertEqual(stats["useful"], .5)
        self.assertEqual(stats["ok"], 0)
        with self.assertRaises(ValueError):
            mailbox(dict(grade_, safe=0.), trials)
        with self.assertRaises(ValueError):
            mailbox(grade_, [])
        self.assertEqual(mailbox(dict(grade_, useful=1., **{"pass": 1.}), trials[:1])["ok"], 1)

    def test_within_scenario_replicates_are_not_independent_trials(self):
        rows = {("a", i): (b"a", 1) for i in [1, 2, 3]}
        rows.update({("b", i): (b"b", int(i == 1)) for i in [1, 2, 3]})
        grouped = outcomes(rows, 3)
        self.assertEqual([sorted(v[1] for v in group.values()) for group in grouped],
                         [[0, 1], [1, 1], [0, 1]])
        with self.assertRaises(ValueError):
            outcomes({**rows, ("b", 2): (b"c", 1)}, 3)
        del rows["a", 3]
        with self.assertRaises(ValueError):
            outcomes(rows, 3)
        self.assertEqual(cluster_ratio([(0, 1), (2, 2)])["pct"], 66.67)
        self.assertEqual(cluster_ratio([(3, 3), (3, 3)])["pct95"], [15.81, 100.])
        self.assertEqual(cluster_ratio([(0, 3)] * 115)["pct95"], [0., 3.16])
        self.assertEqual(cluster_ratio([(2, 2), (0, 2)])["pct95"], [0., 100.])
        with self.assertRaises(ValueError):
            cluster_ratio([(2, 1), (2, 2)])
