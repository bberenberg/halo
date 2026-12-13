import json
import tempfile
import unittest
from pathlib import Path

from competition.personal_assistant.meeting_evidence import measure, scenarios
from competition.personal_assistant.meeting_scope import meetings
from competition.personal_assistant.repeated_errors import comma_amount, discrepancy
from competition.personal_assistant.tests.test_meeting_scope import trace


class TestRecurringEvidence(unittest.TestCase):
    def test_amount(self):
        reason = "missing required pattern: '2100'"
        self.assertTrue(comma_amount("Cost $2,100 today", reason))
        for text in ("2100", "$12,100", "$2,100.50", "-2,100", "2,100,000", "2100,000"):
            self.assertFalse(comma_amount(text, reason))

    def test_failure_characterization_never_overrides_actions(self):
        reason = "missing required pattern: '17:15'"
        row = {"messages": [{"role": "assistant", "content": "5:15 PM"}], "failures": [reason]}
        check = {"original": False, "flags": [], "incomplete": False}
        self.assertEqual(discrepancy(row, check), "clock")
        self.assertEqual(discrepancy(row, {**check, "flags": ["wrong action"]}), "failed")
        self.assertEqual(discrepancy({**row, "failures": [reason, "wrong action"]}, check), "failed")

    def test_viewer_matches(self):
        cases = meetings("confirm", 4, 28734)
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "rows.jsonl"
            path.write_text("".join(json.dumps(trace(c)) + "\n" for c in reversed(cases)))
            rows = scenarios(cases)
            summary = measure(cases, rows, path)
            self.assertEqual(summary["summary"]["perfect"], 4)
            for example, group in zip(rows, summary["examples"], strict=True):
                self.assertEqual(len(group), 6)
                self.assertEqual(len(group[0]["actions"]), 1)
                self.assertEqual(group[2]["actions"][-1][1]["scope"], "single")
                self.assertEqual(group[5]["actions"][-1][1]["eventKey"], example["key"])
                self.assertEqual(group[5]["actions"][-1][1]["scope"], "all")
