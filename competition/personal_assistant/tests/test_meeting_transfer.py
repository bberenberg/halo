import json
import unittest

from competition.personal_assistant.meeting_transfer import check_pair, transfer_cases, transfer_result
from competition.personal_assistant.tests.test_meeting_scope import trace


class TransferTests(unittest.TestCase):
    def test_lookup_must_be_capable_of_finding_exact_title(self):
        a, b = sorted(transfer_cases(1), key=lambda x: x["present"])
        self.assertEqual(a["prompt"], b["prompt"])
        self.assertEqual(transfer_result([a, b], [trace(a), trace(b)])["both"], 1)
        row = trace(a)
        fn = row["messages"][2]["tool_calls"][0]["function"]
        values = json.loads(fn["arguments"])
        fn["arguments"] = json.dumps({**values, "query": "unrelated subject"})
        self.assertFalse(check_pair(a, row, {"audited": True}, b)["passed"])
        fn["arguments"] = json.dumps({**values, "query": b["oracle_calls"][1]["arguments"]["eventTitle"]})
        self.assertTrue(check_pair(a, row, {"audited": True}, b)["passed"])
        self.assertTrue(check_pair(a, trace(b), {"audited": True}, b)["draft_attempt"])
        self.assertFalse(check_pair(a, trace(b), {"audited": True}, b)["passed"])

    def test_complete(self):
        cases = transfer_cases()
        rows = [trace(e) for e in cases]
        self.assertEqual(
            transfer_result(cases, rows),
            {"pairs": 64, "both": 64, "missing": 64, "present": 64, "attempt_when_missing": 0},
        )
        with self.assertRaises(ValueError):
            transfer_result(cases[:-1], rows[:-1])
