"""Synthetic fixtures only. The scorer, benchmark kit and GPU are optional."""
from collections import Counter
import contextlib
from dataclasses import replace
from io import StringIO
import json
from pathlib import Path
import sys
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from check_cycles import self_test
from check_recovery import payload, same
from recovery_cases import check_probe, new_cases, panel, score
from recovery_report import compare, report, snapshot, summary, times
from recovery_trials import SETTINGS, Result, body, consume, main, run


def frame(delta=None, reason=None, usage=None):
    item = dict(index=0, finish_reason=reason, delta=delta or {})
    data = {"choices": [] if usage else [item], "usage": usage}
    return b"data: " + json.dumps(data, ensure_ascii=False).encode() + b"\n\n"


def stream(text, info=None, n=4200, stop="stop", extra=None):
    usage = dict(prompt_tokens=27, total_tokens=27+n, completion_tokens=n,
                 prompt_tokens_details=dict(cached_tokens=4))
    if info is not None:
        usage["n2_recovery"] = info
    return [frame({"role": "assistant", "content": ""}), b"\n", frame(extra),
            frame({"content": " "}), frame({"content": text}), frame(reason=stop),
            frame(usage=usage), b"data: [DONE]\n"]


BUDGET = dict(trigger="budget", thinking_tokens=4096, forced_tokens=3, period=0)
CYCLE = dict(trigger="cycle", thinking_tokens=1152, forced_tokens=3, period=13)
NONE = dict(trigger="none", thinking_tokens=13, forced_tokens=0, period=0)
ITEM = replace(new_cases()[0], prompt_tokens=27)


def read(frames, mode="budget"):
    return consume(frames, 10., ITEM, mode, iter([13., 15.]).__next__)


def outcome(text="", ok=0, capped=False, tag="none"):
    result = Result(text, 5., 3. if text else None, capped, 32768 if capped else 50,
                    False, tag, 0, 0, 0)
    return snapshot(result, {"prompt_level_strict": ok, "prompt_level_loose": ok})


class RecoveryTests(unittest.TestCase):
    def test_native_probe_requires_all_comparisons_and_real_batches(self):
        labels = ("plain_serial_vs_four", "plain_before_guard", "draft_serial_vs_four",
                  "plain_vs_draft_four", "draft_before_guard", "plain_one_vs_draft_four_guard")
        lines = [f"probe {label} n=16 ids=40000 same=16 prefix_same=16 first_diff=0 "
                 f"forced={8 if label.endswith('guard') else 0}" for label in labels]
        lines.extend(["probe plain batches=1", "probe draft batches=100"])
        check_probe(lines)
        for bad in (lines[1:], lines + lines[:1], [lines[1], *lines[1:]],
                    [*lines[:-1], "probe draft batches=0"]):
            with self.assertRaises(ValueError):
                check_probe(bad)
        for field in ("n=16", "ids=40000", "same=16", "prefix_same=16", "first_diff=0", "forced=0"):
            amended = [lines[0].replace(field, field.split("=")[0]+"=1"), *lines[1:]]
            with self.assertRaises(ValueError):
                check_probe(amended)
        with self.assertRaises(ValueError):
            check_probe([line.replace("forced=8", "forced=7") for line in lines])

    def test_self_contained_run_needs_no_archive_or_external_scorer(self):
        stdout, stderr = StringIO(), StringIO()
        with patch("recovery_trials.request", return_value=outcome("fixture").result), \
                patch("recovery_trials.prepare_scorer", side_effect=AssertionError), \
                contextlib.redirect_stdout(stdout), contextlib.redirect_stderr(stderr):
            main(["--set", "new", "--modes", "off", "budget", "cycle"])
        rows = [json.loads(line) for line in stdout.getvalue().splitlines()]
        self.assertEqual([r["mode"] for r in rows], ["off", "budget", "cycle"])
        self.assertEqual(rows[1]["comparisons"]["off"]["finished"]["neither"], 16)
        self.assertNotIn("fixture", stdout.getvalue() + stderr.getvalue())
        with contextlib.redirect_stderr(stderr), self.assertRaises(SystemExit):
            main(["--set", "full", "--modes", "budget"])

    def test_controlled_settings_and_template(self):
        requests = {k: body(ITEM, k, 1234) for k in SETTINGS}
        for data in requests.values():
            self.assertEqual(data["max_tokens"], 32768)
            self.assertEqual(data["chat_template_kwargs"], {"enable_thinking": True, "reasoning_effort": "medium"})
            self.assertEqual(data["seed"], 1234)
            self.assertNotIn("tools", data)
        for a, b, field in (("off", "budget", "n2_recovery"), ("budget", "cycle", "n2_recovery"),
                            ("off", "sample", "temperature"), ("sample", "penalty", "repetition_penalty")):
            self.assertEqual([k for k in requests[a] if requests[a][k] != requests[b][k]], [field])

    def test_server_control_uses_same_request_without_a_private_option(self):
        baseline = body(ITEM, "off", 1234)
        self.assertEqual(baseline.pop("n2_recovery"), "off")
        self.assertEqual(body(ITEM, "server", 1234), baseline)
        log = StringIO()
        with patch("recovery_trials.request", return_value=outcome("fixture").result), \
                contextlib.redirect_stdout(log), contextlib.redirect_stderr(StringIO()):
            main(["--set", "new", "--modes", "server", "budget", "cycle"])
            with self.assertRaises(SystemExit):
                main(["--set", "panel", "--modes", "server"])
        rows = [json.loads(line) for line in log.getvalue().splitlines()]
        self.assertEqual(rows[1]["comparisons"]["server"]["finished"]["neither"], 16)
        self.assertNotIn("fixture", log.getvalue())

    def test_seeded_replay_smoke_uses_the_same_sampler_as_the_second_attempt(self):
        for mode in ("budget", "cycle"):
            expected = body(ITEM, mode, 1234, retry=True)
            expected.pop("stream_options")
            expected.update(stream=False, max_tokens=4352)
            self.assertEqual(payload(ITEM, mode, 4352, retry=True), expected)

    def test_server_reasoning_alias_is_counted_once_and_stays_private(self):
        text = "abc" * 2048
        for key in ("reasoning", "reasoning_content"):
            r = read(stream("", n=32768, stop="length", extra={key: text}), "server")
            self.assertTrue(r.hidden_cycle)
            self.assertIsNone(r.first)
            self.assertEqual(" ", r.text)  # only the visible whitespace in stream()
        both = dict.fromkeys(("reasoning", "reasoning_content"), text[:2200])
        self.assertFalse(read(stream("ok", extra=both), "off").hidden_cycle)

    def test_stream_timing_skips_whitespace_and_includes_usage(self):
        for info, mode in ((BUDGET, "budget"), (CYCLE, "cycle"), (NONE, "budget"), (BUDGET, "cycle")):
            r = read(stream("één", info), mode)
            self.assertEqual((r.seconds, r.first, r.text, r.reuse), (5., 3., " één", 4))
            self.assertFalse(r.limited)
            self.assertEqual(r.period, info["period"])
            self.assertNotIn("één", repr(r))

    def test_off_can_measure_hidden_repetition_without_retaining_it(self):
        data = stream("", n=32768, stop="length", extra={"reasoning_content": "abc" * 2048})
        result = read(data, "off")
        self.assertTrue(result.limited and result.hidden_cycle)
        self.assertIsNone(result.first)
        self.assertNotIn("abc", str(vars(result)))
        with self.assertRaises(ValueError):
            read(data)
        with self.assertRaises(ValueError):
            read(stream("ok", NONE, extra={"reasoning_content": ""}))

    def test_rejects_mislabeled_or_partial_results(self):
        for frames, mode in ((stream("ok", NONE)[:-1], "budget"),
                             (stream("<think>", BUDGET), "budget"),
                             (stream("", BUDGET, stop="length"), "budget"),
                             (stream("", BUDGET, n=4098), "budget"),
                             (stream("", CYCLE), "budget"),
                             (stream("ok", dict(CYCLE, period=257)), "cycle"),
                             (stream("ok", dict(BUDGET, forced_tokens=2)), "budget"),
                             (stream("ok", dict(NONE, thinking_tokens=4096)), "budget"),
                             (stream("ok", NONE), "sample"),
                             (stream("ok", NONE, extra={"tool_calls": [{}]}), "budget")):
            with self.assertRaises(ValueError):
                read(frames, mode)

    def test_transport_ids_do_not_hide_changes_in_tokens_or_arguments(self):
        def answer(call_id, args, n=5):
            call = dict(id=call_id, function={"name": "lookup", "arguments": args})
            return dict(choices=[dict(message={"tool_calls": [call]}, finish_reason="tool_calls")],
                        usage=dict(completion_tokens=n, prompt_tokens=35))
        self.assertTrue(same(answer(1, "{}"), answer(2, "{}")))
        self.assertFalse(same(answer(1, "{}"), answer(1, "[]")))
        self.assertFalse(same(answer(1, "{}"), answer(1, "{}", n=6)))

    def test_selected_cases_stratified_and_distinct(self):
        make = lambda i: replace(ITEM, key=str(i), original={"prompt_level_strict": int(i >= 8)},
                                 empty=i < 8, loop=i < 6, limited=i < 8, length=500 if i < 12 else 5000+i)
        items = panel([make(i) for i in range(18)])
        self.assertEqual(len({c.key for c in items}), 16)
        self.assertEqual(sum(c.empty and c.loop for c in items), 6)
        for i in range(0, len(items), 4):
            a, b, c, d = items[i:i+4]
            self.assertTrue(a.empty and c.empty and b.strict and d.strict)
            self.assertTrue(b.length >= 1024 > d.length)

    def test_local_checks_and_no_secrets_in_reports(self):
        cases = new_cases()
        self.assertEqual(Counter(x.group for x in cases), dict.fromkeys(["letters", "words", "capitals", "number"], 4))
        for index, valid, invalid in ((0, "De tram gaat.", "De tram."), (4, "DE VEERPONT", "de veerpont"),
                                      (8, "Ik eet een peer van de boom.", "Peer?"),
                                      (12, "52", "52.")):
            self.assertEqual(score(cases[index], valid)["prompt_level_strict"], 1)
            self.assertEqual(score(cases[index], invalid)["prompt_level_strict"], 0)
        ref = {c.key: outcome() for c in cases}
        alt = {c.key: outcome("fixture", 1, tag="budget") for c in cases}
        stats = report(cases, alt, {"off": ref}, "budget")
        self.assertEqual(stats["total"]["passed_finished"], 16)
        self.assertEqual(stats["guard"]["triggered"], 16)
        self.assertEqual(stats["comparisons"]["off"]["other_only"], 16)
        self.assertNotIn("fixture", json.dumps(stats))
        self.assertNotIn(cases[0].prompt, repr(cases[0]))

    def test_paired_credits_partial_and_periodic(self):
        a, b, c = new_cases()[:3]
        old = {a.key: outcome(), b.key: outcome("old", 1), c.key: outcome("xy " * 2048, 1, True)}
        new = {a.key: outcome("def", 1, tag="budget"), b.key: outcome("fail"), c.key: outcome("ghi", 1)}
        ref = summary(list(old.values()), observed=False)
        self.assertEqual([ref[k] for k in ("empty", "periodic", "repeated", "periodic_at_limit",
                                          "passed_limited", "passed_finished", "periodic_ok")], [1]*7)
        self.assertNotIn("first_visible", ref)
        change = compare([a, b, c], old, new)
        self.assertEqual([change[k] for k in ("both", "other_only", "first_only", "empty_now_finished_strict",
                                             "gained_finished", "lost_finished")], [1, 1, 1, 1, 2, 1])
        self.assertEqual([change["finished"][k] for k in ("both", "other_only", "first_only", "neither")],
                         [0, 2, 1, 0])
        self.assertEqual(ref["finished_strict95"], [6.15, 79.23])
        with self.assertRaises(ValueError):
            summary([outcome("", 1)])
        with self.assertRaises(ValueError):
            compare([a], {a.key: outcome("unchanged", 0)}, {a.key: outcome("unchanged", 1)})

    def test_archive_groups_and_two_separate_baselines(self):
        a, b = [replace(ITEM, key=str(i), meta={"instruction_id_list": ["change_case:capital"]},
                        original={"prompt_level_strict": i}, empty=not i, limited=not i, loop=not i)
                for i in range(2)]
        ref = {a.key: outcome(), b.key: outcome("VROEGER")}
        latest = {a.key: outcome("NU", 1, tag="cycle"), b.key: outcome("VROEGER")}
        stats = report([a, b], latest, {"archive": ref}, "cycle")
        self.assertEqual(stats["total"]["visible_finished"], 2)
        self.assertEqual(stats["groups"]["was_loop"]["prompt_level_strict"], 1)
        self.assertEqual(stats["vs_official"]["first_only"], 1)
        self.assertEqual(stats["comparisons"]["archive"]["first_only"], 0)
        self.assertEqual(stats["case_only"]["matches_but_failed"], 1)
        self.assertEqual(stats["groups"]["letter_or_caps"]["n"], 2)
        self.assertEqual(stats["comparisons"]["archive"]["empty_now_finished"], 1)
        self.assertNotIn("VROEGER", json.dumps(stats))

    def test_percentiles_exclude_missing_but_keep_counts(self):
        self.assertEqual(times([None]), {"n": 0})
        self.assertEqual(times([None, 0, 3.5, 6, 8]), {"n": 4, "median": 4.75, "p95": 8})
        self.assertEqual(times(range(1, 21))["p95"], 19)

    def test_record_progress_and_stop_on_failure(self):
        class Args:
            seed, port, width = 1234, 8894, 4
        stderr = StringIO()
        with contextlib.redirect_stderr(stderr), patch("recovery_trials.request", return_value=outcome("fixture").result):
            out, seconds = run(new_cases()[:5], "cycle", Args)
        self.assertEqual(len(out), 5)
        self.assertGreaterEqual(seconds, 0)
        self.assertIn("cycle 5/5", stderr.getvalue())
        self.assertNotIn("fixture", stderr.getvalue())
        with patch("recovery_trials.request", side_effect=ValueError) as call:
            with self.assertRaises(ValueError):
                run(new_cases(), "cycle", Args)
            self.assertLessEqual(call.call_count, 4)

    def test_cycle_replay(self):
        self_test()
