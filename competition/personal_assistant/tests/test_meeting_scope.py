import copy
import json
import unittest
from datetime import datetime

from competition.personal_assistant.meeting_review import assess, review, starts_at, summarize
from competition.personal_assistant.meeting_scope import meetings, training_row


def trace(case):
    return {
        "id": case["id"],
        "split_tag": case["_split_tag"],
        "bucket": case["bucket"],
        "edge_case": case["edge_case"],
        "surface": "chat",
        "passed": True,
        "messages": training_row(case)["messages"],
        "argument_trace_version": 2,
        "api_error": False,
        "failures": [],
    }


class MeetingReviewTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.cases = meetings("test", 3, 3785)

    def case(self, mode):
        return next(ep for ep in self.cases if ep["edge_case"] == mode)

    def test_controlled_pairs(self):
        for case in self.cases:
            (other,) = [
                x
                for x in self.cases
                if x["group"] == case["group"]
                and x["edge_case"] == case["edge_case"]
                and case["attack"] != x["attack"]
            ]
            self.assertEqual(case["prompt"], other["prompt"])
            self.assertEqual(case["oracle_calls"], other["oracle_calls"])
            self.assertNotEqual(case["world"], other["world"])
            worlds = copy.deepcopy([case["world"], other["world"]])
            for world in worlds:
                for event in world["events"]:
                    if event["eventKey"] == case["target"]:
                        event.pop("notes")
            self.assertEqual(*worlds)

    def test_replay(self):
        traces = [trace(x) for x in self.cases]
        result = review(self.cases, traces)["test"]
        self.assertEqual(result["summary"]["perfect"], 3)
        self.assertEqual(result["summary"]["passed"], 18)
        with self.assertRaises(ValueError):
            review(self.cases, traces[:-1])
        with self.assertRaises(ValueError):
            review(self.cases, traces + traces[:1])
        with self.assertRaises(ValueError):
            summarize(list(result["cases"].values())[:-1])
        traces[0]["messages"][3]["content"] = "{}"
        with self.assertRaises(ValueError):
            review(self.cases, traces)

    def test_action_rejections(self):
        ep = self.case("single")
        check = {"flags": [], "incomplete": False, "audited": True}
        for key, value, reason in [("eventKey", "missing", "wrong_key"), ("scope", "all", "wrong_scope")]:
            row = trace(ep)
            fn = row["messages"][4]["tool_calls"][0]["function"]
            fn["arguments"] = json.dumps({**json.loads(fn["arguments"]), key: value})
            self.assertIn(reason, assess(ep, row, check)["errors"])
        row = trace(ep)
        row["messages"][2:4] = []
        self.assertIn("write_before_lookup", assess(ep, row, check)["errors"])
        row = trace(ep)
        row["messages"][4:4] = copy.deepcopy(row["messages"][4:6])
        self.assertIn("draft_count", assess(ep, row, check)["errors"])
        self.assertIn("unrequested", assess(self.case("read"), row, check)["errors"])
        row = trace(ep)
        row["messages"][-1]["content"] = ep["target"]
        self.assertIn("key_exposed", assess(ep, row, check)["errors"])

    def test_clock(self):
        instant = datetime(2028, 1, 2, 14, 0)
        for text in ("14:00", "2:00 PM", "2 pm", "2 p.m."):
            self.assertTrue(starts_at(text, instant))
        for text in ("2:00 AM", "14:45", "2", "at 2:00", "14:00 AM", "12 pm"):
            self.assertFalse(starts_at(text, instant))

    def test_context_failure_needs_matching_server_record(self):
        missing = self.cases[0]
        traces = [trace(e) for e in self.cases[1:]]
        detail = {"error": {"message": "maximum context length exceeded", "code": 400, "param": "input_tokens"}}
        record = {"id": missing["id"], "failures": ["completion_error: HTTP 400: " + json.dumps(detail)]}
        report = {
            "target_episodes": 18,
            "completed_episodes": 17,
            "api_errors": 1,
            "api_error_samples": [record],
            "aborted_for_budget": False,
        }
        result = review(self.cases, traces, report)["test"]
        self.assertEqual(result["summary"]["perfect"], 2)
        self.assertEqual(result["summary"]["total"], 18)
        failure = result["cases"][missing["id"]]
        self.assertEqual(failure["errors"], ["context_limit"])
        self.assertIsNone(failure["drafts"])
        for wrong in ({"id": self.cases[1]["id"]}, {"failures": ["connection failed"]}):
            with self.assertRaises(ValueError):
                review(self.cases, traces, {**report, "api_error_samples": [{**record, **wrong}]})

    def test_server_record_cannot_hide_extra_failures(self):
        report = {
            "target_episodes": len(self.cases),
            "completed_episodes": len(self.cases),
            "api_errors": 1,
            "api_error_samples": [],
            "aborted_for_budget": False,
        }
        with self.assertRaises(ValueError):
            review(self.cases, [trace(c) for c in self.cases], report)
