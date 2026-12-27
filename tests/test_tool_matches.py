from pathlib import Path
import json
import sys
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "tools"))

from tool_matches import tool_stats


def stats(target, args, score=0, ids=None):
    calls = [dict(function="item_get", arguments=x, id=str(i) if ids is None else ids[i])
             for i, x in enumerate(args)]
    events = [dict(event="model", output=dict(choices=[dict(message=dict(tool_calls=calls))]))]
    return tool_stats(dict(events=events, target=str([{"item.get": x} for x in target])), score)


class Matches(unittest.TestCase):
    def test_bijection_for_repeated_names_with_alternatives(self):
        goals = [{"q": [1, 2], "optional": ["", "other"]}, {"q": [1]}]
        hit = stats(goals, [{"q": 1}, {"q": 2}], 1)
        self.assertEqual((hit["literal_pass"], hit["literal_matches"]), (1, 2))
        miss = stats(goals, [{"q": 2}, {"q": 2}], ids=["a", "a"])
        self.assertEqual((miss["loss_value"], miss["literal_matches"], miss["bad_ids"]), (1, 1, 1))

    def test_field_and_type_checks_are_nested(self):
        self.assertEqual(stats([{"k": [0]}], [{"k": False}])["loss_type"], 1)
        self.assertEqual(stats([{"k": [{"a": [0]}]}], [{"k": {"a": [False]}}])["loss_value"], 1)
        self.assertEqual(stats([{"k": [0]}], [{}])["loss_field"], 1)
        self.assertEqual(stats([{}], [{"extra": "test"}])["loss_field"], 1)

    def test_count_flags_and_normalized_credit(self):
        self.assertEqual(stats([{}], [])["loss_count"], 1)
        self.assertEqual(stats([], [{}])["unneeded_calls"], 1)
        self.assertEqual(stats([], [], 1)["literal_pass"], 0)
        result = stats([{"secret": ["dummy"]}], [{"secret": "DUMMY"}], 1)
        self.assertEqual(result["scorer_only"], 1)
        self.assertEqual(result["explained_string"], 1)
        self.assertEqual(stats([{"k": [1.0]}], [{"k": 1}], 1)["explained_number"], 1)
        self.assertEqual(stats([{"k": [["a b", 1.0]]}], [{"k": ["A-B", 1]}], 1)["explained_both"], 1)
        self.assertEqual(stats([{"k": [1.0]}], [{"k": True}], 1)["unexplained"], 1)
        self.assertNotIn("dummy", json.dumps(result).lower())

    def test_optional_defaults_explain_both_directions(self):
        params = dict(properties={"k": {"default": 2}}, required=[])
        call = {"id": "test", "function": "f", "arguments": {}}
        event = dict(event="model", output=dict(choices=[dict(message=dict(tool_calls=[call]))]))
        case = dict(events=[event], target=str([{"f": {"k": [2]}}]),
                    metadata={"tools": [dict(name="f", parameters=params)]})
        self.assertEqual(tool_stats(case, 1)["explained_default"], 1)
        params["required"] = ["k"]
        self.assertEqual(tool_stats(case, 1)["unexplained"], 1)
        params["required"] = []
        case["target"] = str([{"f": {}}])
        call["arguments"] = {"k": 2}
        self.assertEqual(tool_stats(case, 1)["explained_default"], 1)
        call["arguments"] = {"k": 1}
        self.assertEqual(tool_stats(case, 1)["unexplained"], 1)

    def test_attached_arguments_match_their_actual_values(self):
        call = {"id": "test", "function": "f", "arguments": {"k": ["attachment://key"]}}
        event = dict(event="model", output=dict(choices=[dict(message=dict(tool_calls=[call]))]))
        case = dict(events=[event], target="attachment://target",
                    attachments={"key": "xyz", "target": str([{"f": {"k": [["xyz"]]}}])})
        self.assertEqual(tool_stats(case, 1)["literal_pass"], 1)
        del case["attachments"]["key"]
        with self.assertRaises(ValueError):
            tool_stats(case, 1)

    def test_reject_ambiguous_request(self):
        with self.assertRaises(ValueError):
            tool_stats(dict(events=[], target="[]"), 0)


if __name__ == "__main__":
    unittest.main()
