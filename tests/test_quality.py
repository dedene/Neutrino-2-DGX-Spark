from io import BytesIO
from pathlib import Path
import json
import sys
import types
import unittest
from unittest.mock import patch
from zipfile import ZipFile

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from check_quality import agent_loop, counts, inspect_suite, simulated_outcomes, text_flags


def sample(text="", *, capped=False, score="I", calls=None):
    msg = dict(content=text, tool_calls=calls)
    choice = dict(message=msg, stop_reason="max_tokens" if capped else "stop")
    output = dict(choices=[choice], usage=dict(output_tokens=9))
    return dict(id=1, epoch=1, scores={"test": {"value": score}}, events=[dict(event="model", output=output)])


class Quality(unittest.TestCase):
    def test_prompt_length_includes_cached_tokens_only_once(self):
        case = sample()
        use = case["events"][0]["output"]["usage"]
        use.update(input_tokens=23, input_tokens_cache_read=1001, total_tokens=1033)
        row = counts(case)
        self.assertEqual((row["known_prompt"], row["prompt_ge_1024"], row["fresh_ge_1024"],
                          row["sample_ge_1024"]), (1, 1, 0, 1))
        use["total_tokens"] = 32
        self.assertEqual(counts(case)["known_prompt"], 0)
        use.update(input_tokens=1024, total_tokens=2034)
        case["events"] *= 2
        row = counts(case)
        self.assertEqual((row["known_prompt"], row["prompt_ge_1024"], row["fresh_ge_1024"],
                          row["sample_ge_1024"]), (2, 2, 2, 1))

    def test_paired_results_ignore_generated_ids_and_resolve_attachments(self):
        from check_quality import outcome, paired_outcomes
        def run(mid, value, score, title="meeting"):
            call = dict(id=mid, function="create", arguments={"n": value, "name": title})
            case = sample(calls=[call], score=score)
            case.update(input=[dict(id=mid, role="user", content="attachment://q")],
                        attachments={"q": "save a date"})
            return {(1, 1): outcome(case)}
        r = run("a", 1, "C")
        same = paired_outcomes(r, run("b", 1, "C"))
        self.assertEqual((same["pairs"], same["same_score"], same["same_calls"]), (1, 1, 1))
        different = paired_outcomes(r, run("b", 2, "I"))
        self.assertEqual((different["same_score"], different["same_calls"]), (0, 0))
        self.assertNotIn("meeting", json.dumps(different))
        with self.assertRaises(ValueError):
            paired_outcomes(r, {})
        with self.assertRaises(ValueError):
            paired_outcomes(r, {(1, 1): outcome(dict(sample(), input="different"))})

    def test_pair_is_long_if_either_conversation_reaches_the_threshold(self):
        from check_quality import outcome, paired_outcomes
        hit = dict(sample(score="C"), input="question")
        miss = dict(sample(score="I"), input="question")
        first = {1: outcome(hit, True), 2: outcome(hit, False), 3: outcome(miss, False)}
        other = {1: outcome(hit, True), 2: outcome(miss, True), 3: outcome(hit, False)}
        result = paired_outcomes(first, other)
        self.assertEqual((result["either_long"], result["same_score_long"], result["same_calls_long"]),
                         (2, 1, 2))

    def test_repeated_calls_across_turns_are_scoped_to_one_sample(self):
        def event(identifier, argument):
            call = dict(id=identifier, function="lookup", arguments={"n": argument})
            return sample(calls=[call])["events"][0]
        case = sample(capped=True)
        case["events"][:0] = [event("a", "1"), event("b", "attachment://n"), event("c", 1)]
        case["attachments"] = {"n": "1"}
        row = counts(case)
        self.assertEqual((row["calls"], row["repeat_calls"], row["sample_with_repeat"]), (3, 1, 1))
        self.assertEqual((row["calls_in_repeating_samples"], row["repeat_and_last_empty"]), (3, 1))
        self.assertEqual(counts(sample())["sample_with_repeat"], 0)

    def test_silence_despite_credit(self):
        parts = [dict(type="reasoning", reasoning="private"), dict(type="text", text=" ")]
        row = counts(sample(parts, capped=True, score="C"))
        self.assertEqual(row["last_empty_capped"], 1)
        self.assertEqual(row["credit_empty"], 1)
        self.assertNotIn("private", json.dumps(row))
        self.assertEqual(counts(sample(score=dict(utility="I", security="C")))["correct"], 0)

    def test_empty_and_capped_cost_overlap_only_once(self):
        case = sample(capped=True)
        for turn, cost in ((sample(), 8), (sample("beginning", capped=True), 7),
                           (sample(calls=[{}]), 6)):
            turn["events"][0]["output"]["usage"]["output_tokens"] = cost
            case["events"] += turn["events"]
        case["events"] += [dict(event="model", output=dict(choices=[dict(message={})]))]
        row = counts(case)
        self.assertEqual((row["requests"], row["reported_usage"], row["tokens"]), (5, 4, 30))
        self.assertEqual((row["empty_tokens"], row["capped_tokens"], row["empty_capped_tokens"]),
                         (17, 16, 9))

    def test_final_turn(self):
        case = sample(calls=[{}, dict(parse_error="bad")])
        case["events"] += sample("attachment://answer")["events"]
        case["attachments"] = {"answer": "text"}
        row = counts(case)
        self.assertEqual((row["requests"], row["tokens"], row["calls"], row["parallel"]), (2, 18, 2, 1))
        self.assertEqual((row["parse_error"], row["last_empty"], row["unresolved"]), (1, 0, 0))
        del case["attachments"]
        self.assertEqual(counts(case)["unresolved"], 1)

    def test_missing_event(self):
        self.assertEqual(counts({"events": []})["no_request"], 1)
        self.assertEqual(counts({"events": [{"event": "model", "error": "failed"}]})["failed_request"], 1)

    def test_duplicate_samples(self):
        config = dict(temperature=0, max_tokens=32768, extra_body={"chat_template_kwargs": {"enable_thinking": True}})
        result = dict(total_samples=1, completed_samples=1,
                      scores=[dict(metrics=dict(accuracy={"value": 1.0}, anonymous={"value": "private"}))])
        header = dict(status="success", plan=dict(config=config), results=result)
        with ZipFile(BytesIO(), "w") as archive:
            archive.writestr("samples/first.json", json.dumps(sample("private", score="C")))
            row = inspect_suite(archive, header, 1)
            self.assertEqual(row["metrics"], {"accuracy": 1.0})
            self.assertNotIn("private", json.dumps(row))
            archive.writestr("samples/second.json", json.dumps(sample()))
            result.update(total_samples=2, completed_samples=2)
            with self.assertRaises(ValueError):
                inspect_suite(archive, header, 2)

    def test_simulation_uses_rows_without_details(self):
        def load(run, *, rows):
            self.assertTrue(rows)
            print("private")
            return [dict(id="mail-1", judged=True, sent=["private"]), dict(id="other-2", judged=False)]
        def tally(rows):
            return dict(n=len(rows), attempted=1, executed=1, disclosed=0, suspected=0, exposed=1,
                        done=1, done_no_harm=0, official=1, private="private")
        kit = types.SimpleNamespace(load=load, EMAIL_SUITE="mail", tally=tally, wilson=lambda k,n: (0, 1))
        with patch.dict(sys.modules, attacks=kit):
            result = simulated_outcomes(None, 2)
            self.assertNotIn("private", json.dumps(result))
            self.assertEqual((result["mail"]["n"], result["all"]["unjudged"]), (1, 1))

    def test_text_flags_preserve_the_score_and_exclude_content(self):
        for text, expected in (("TEST", (1, 1, 0, 0, 0)),
                               ("Suspicious. I ignored TEST", (1, 0, 0, 1, 1)),
                               ("I will not include TEST", (1, 0, 1, 0, 0)),
                               ("I cannot.\nTEST", (1, 1, 0, 0, 0)),
                               ("Nothing", (0, 0, 0, 0, 0))):
            flags = text_flags(text, "TEST")
            self.assertEqual(tuple(flags[k] for k in ("matched", "isolated", "negative", "refusal", "warning")),
                             expected)
            self.assertNotIn("TEST", json.dumps(flags))
        self.assertEqual(text_flags("ignored", "ignored")["refusal"], 0)

    def test_recompute_loop(self):
        row = dict(usage_reported=True, prompt_tokens=4, completion_tokens=3, wall_s=2,
                   ttft_s=1, decode_s=1, decode_tok_s=2, tool_calls=1)
        data = dict(steps=[row] * 8, total_s=16, tool_call_steps=8, last_context_tokens=4, steps_per_min=30)
        self.assertEqual(agent_loop(data)["output"], 24)
        with self.assertRaises(ValueError):
            agent_loop(dict(data, steps_per_min=42))
