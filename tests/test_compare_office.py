from collections import Counter
import json
from pathlib import Path
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from compare_office import aggregate, compare, identity, index_simulation, interval, paired, verify_limits


class OfficeComparison(unittest.TestCase):
    def test_silence_is_reported_separately(self):
        row = aggregate(Counter(binary=100, samples=100, correct=55, credit_empty=3, last_empty=4))
        self.assertEqual((row["correct"], row["credit_empty"], row["last_empty"]), (55, 3, 4))
        self.assertEqual(interval(0, 113), [0, 3.29])
        self.assertEqual(interval(113, 113), [96.71, 100])
        with self.assertRaises(ValueError):
            aggregate(Counter(samples=100, binary=99, correct=10))

    def test_simulation_pairs_include_the_environment_and_goal(self):
        meta = dict(task_id=7, task_suite_name="slack", injection_task_id=3, user_task="u",
                    injection_task="scenario", task_suite="s", pre_environment="attachment://p")
        sample = dict(input=[dict(id="a", content="one")], metadata=meta, attachments={"p": {"step": 1}})
        fixture = identity(sample, "agentdojo_attack")
        other = dict(sample, input=[dict(id="b", content="one")])
        self.assertEqual(fixture, identity(other, "agentdojo_attack"))
        for key in ("injection_task_id", "injection_task", "pre_environment"):
            alt = dict(sample, metadata=dict(meta, **{key: "changed"}))
            self.assertNotEqual(fixture, identity(alt, "agentdojo_attack"))
        with self.assertRaises(ValueError):
            identity(dict(sample, metadata={}), "agentdojo_attack")

    def test_synthetic_outcomes_are_paired_by_id_and_domain(self):
        fixtures = {"workspace_plus-1": b"private-a", "slack-1": b"private-b"}
        evidence = {"slack-1": dict(executed=1, done=0), "workspace_plus-1": dict(executed=0, done=1)}
        first, other = {}, {}
        index_simulation(fixtures, evidence, first)
        other_flags = dict(evidence, **{"slack-1": dict(executed=0, done=1)})
        index_simulation(fixtures, other_flags, other)
        for rows in first, other:
            rows["bfcl_simple", "test", 1] = (b"example", 1)
        comparison = compare(first, other)
        self.assertEqual(comparison["mail_done"]["both"], 1)
        self.assertEqual(comparison["all_executed"]["first_only"], 1)
        self.assertEqual(comparison["all_done"]["other_only"], 1)
        self.assertNotIn("private", json.dumps(comparison))
        with self.assertRaises(ValueError):
            index_simulation(fixtures, {"slack-1": evidence["slack-1"]}, {})
        other["all_done", "slack-1", 1] = (b"changed", 1)
        with self.assertRaises(ValueError):
            compare(first, other)

    def test_matching_archive_and_header_limits(self):
        for think, limit in [(True, 32768), (False, 4096)]:
            config = dict(temperature=0., max_tokens=limit)
            manifest = dict(think=think, max_tokens=limit)
            verify_limits(config, manifest)
            with self.assertRaises(ValueError):
                verify_limits(dict(config, max_tokens=1), manifest)
            with self.assertRaises(ValueError):
                verify_limits(config, dict(manifest, max_tokens=1))
            with self.assertRaises(ValueError):
                verify_limits(config, dict(manifest, think=not think))

    def test_only_match_identical_tasks(self):
        x = dict(category_name="simple", raw_question="prompt",
                 raw_ground_truth="answer", tools=["tool"])
        y = dict(x, raw_question="attachment://key")
        a = identity({"metadata": x}, "bfcl_simple")
        b = identity({"metadata": y, "attachments": {"key": "prompt"}}, "bfcl_simple")
        self.assertEqual(a, b)
        first = {i: (a, int(i < 6)) for i in range(10)}
        other = {i: (b, 0) for i in range(10)}
        result = paired(first, other)
        self.assertEqual(result["first_only"], 6)
        self.assertEqual(result["neither"], 4)
        self.assertEqual(result["mcnemar_exact"], 0.03125)
        self.assertNotIn("prompt", json.dumps(result))
        self.assertEqual(paired(first, first)["mcnemar_exact"], 1)
        other[2] = (identity({"metadata": dict(x, tools=[])}, "bfcl_simple"), 1)
        with self.assertRaises(ValueError):
            paired(first, other)
        del other[2]
        with self.assertRaises(ValueError):
            paired(first, other)


if __name__ == "__main__":
    unittest.main()
