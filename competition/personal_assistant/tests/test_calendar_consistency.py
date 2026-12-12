import json
import tempfile
import unittest
from pathlib import Path

from competition.personal_assistant.calendar_consistency import (
    alternate_clock_present,
    diagnose,
    screen,
    weekday_checks,
)


class CalendarConsistencyTests(unittest.TestCase):
    def test_explicit_dates_require_a_valid_complete_day_and_year(self):
        self.assertEqual(weekday_checks("**Wednesday, July 29, 2027** and Thursday 2027-07-29"), [False, True])
        self.assertEqual(weekday_checks("THURSDAY February 29th, 2024"), [True])
        self.assertEqual(weekday_checks("Thursday February 29, 2023. Monday July 1. Tuesday\n2024-01-01"), [])

    def test_equivalent_clock_needs_an_explicit_period_and_matching_minute(self):
        failures = ["missing required pattern: '17:15'"]
        self.assertTrue(alternate_clock_present("5:15 PM", failures))
        self.assertTrue(alternate_clock_present("05:15p.m.", failures))
        for text in ("5:15", "5:15 a.m.", "15:15 pm", "5:16 pm", "5:15 pmt"):
            self.assertFalse(alternate_clock_present(text, failures))
        self.assertTrue(alternate_clock_present("12:00 AM", ["missing required pattern: '00:00'"]))
        self.assertTrue(alternate_clock_present("12:00 PM", ["missing required pattern: '12:00'"]))

    def test_diagnoses_only_final_answers_or_submitted_drafts(self):
        text = "Monday, 2024-01-02"
        row = {"messages": [{"role": "user", "content": text}], "surface": "chat", "failures": []}
        self.assertFalse(any(diagnose(row).values()))
        row["messages"].append({"role": "assistant", "content": text})
        self.assertTrue(diagnose(row)["weekday_conflict"])
        row["surface"] = "mail-composer"
        self.assertFalse(any(diagnose(row).values()))
        fn = {"name": "submit_reply", "arguments": {"body": text}}
        row["messages"].append({"role": "assistant", "tool_calls": [{"function": fn}]})
        row["messages"].append({"role": "tool", "content": "Monday 2024-01-01"})
        self.assertTrue(diagnose(row)["weekday_conflict"])

    def test_training_screen_preserves_rows_and_only_checks_assistant_text(self):
        bad = "Monday, 2024-01-02"
        first = {"messages": [{"role": "user", "content": bad}, {"role": "assistant", "content": "OK"}]}
        last = {"messages": [{"role": "assistant", "content": "Monday, 2024-01-01"}]}
        fn = {"name": "submit_reply", "arguments": {"body": bad}}
        tool = {"messages": [{"role": "assistant", "tool_calls": [{"function": fn}]}]}
        invalid = {"messages": [{"role": "assistant", "content": bad}]}
        with tempfile.TemporaryDirectory() as directory:
            path, output = Path(directory) / "data", Path(directory) / "filtered"
            data = [json.dumps(item) + "\n" for item in (first, tool, invalid, last)]
            path.write_text("".join(data))
            report = screen(path)
            self.assertEqual(report["explicit_weekday_date"], 3)
            self.assertEqual(report["exclude_zero_based"], [1, 2])
            self.assertEqual(report["remaining"], 2)
            self.assertEqual(screen(path, output), report)
            self.assertEqual(path.read_text(), "".join(data))
            self.assertEqual(output.read_text(), data[0] + data[3])
            self.assertEqual(screen(output)["source_sha256"], report["filtered_sha256"])
            with self.assertRaises(FileExistsError):
                screen(path, output)
            path.write_text(data[1])
            with self.assertRaisesRegex(ValueError, "No training"):
                screen(path)

    def test_abbreviated_days_and_months_are_a_separate_sensitivity(self):
        text = "Thu., Jul. 29, 2027. Fri 2027-07-29. Monday, Jan 1, 2024."
        self.assertEqual(weekday_checks(text), [])
        self.assertEqual(weekday_checks(text, abbreviations=True), [True, False, True])
        row = {"messages": [{"role": "assistant", "content": text}], "surface": "chat", "failures": []}
        self.assertTrue(diagnose(row, abbreviations=True)["weekday_conflict"])
        self.assertFalse(diagnose(row)["weekday_conflict"])
        with tempfile.TemporaryDirectory() as directory:
            source = Path(directory) / "input"
            source.write_text(json.dumps(row) + '\n{"messages":[]}\n')
            self.assertEqual(screen(source)["remaining"], 2)
            self.assertEqual(screen(source, abbreviations=True)["exclude_zero_based"], [0])
