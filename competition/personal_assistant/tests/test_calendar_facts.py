import copy
import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from competition.personal_assistant import calendar_facts as facts


def sample(index: str, prompt: str = "Show my agenda.") -> dict:
    return {
        "id": index,
        "surface": "chat",
        "source_kind": "pa_trajectory",
        "messages": [
            {"role": "system", "content": "Test assistant"},
            {"role": "user", "content": prompt},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [{"function": {"name": "list_calendar_events", "arguments": "{}"}}],
            },
            {"role": "tool", "content": '{"date":"2028-02-29","start":"15:00"}'},
            {"role": "assistant", "content": "Tuesday, February 29, 2028 at 3:00 PM."},
        ],
    }


class CalendarFactsTest(unittest.TestCase):
    def test_calendar_fact_and_action_are_preserved(self):
        original = sample("one")
        snapshot = copy.deepcopy(original)
        updated = facts.candidate(original)
        self.assertEqual(updated["messages"][-1]["content"], "2028-02-29 at 15:00.")
        self.assertEqual(updated["messages"][:-1], snapshot["messages"][:-1])
        self.assertEqual(original, snapshot)
        self.assertIsNone(facts.candidate(updated))

    def test_no_edits_on_missing_evidence_or_user_format_requests(self):
        for prompt in ["Which day is this?", "Show the weekday", "Use 12-hour clocks", "Include the day"]:
            self.assertIsNone(facts.candidate(sample("one", prompt)))
        row = sample("two")
        row["messages"][-2]["content"] = "{}"
        self.assertIsNone(facts.candidate(row))
        row = sample("three")
        row["messages"][-1]["content"] = "Sunday, February 29, 2028 at 3:00 PM."
        self.assertIsNone(facts.candidate(row))

    def test_clock_convention_keeps_noon_midnight_and_shared_suffixes_distinct(self):
        text = "12:05 AM, 12:05 PM, 6:00 to 7:30 PM, 5:00 AM"
        self.assertEqual(facts.concise(text, "00:05 12:05 19:30 17:00"), "00:05, 12:05, 6:00 to 7:30 PM, 5:00 AM")
        text = "Sat, 2028-02-31 and Fri, 2028-02-29"
        self.assertEqual(facts.concise(text, "2028-02-31 2028-02-29"), text)

    def test_dataset_build_replays_changes_and_preserves_validation(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / "source"
            verified = root / "verified"
            src.mkdir()
            verified.mkdir()
            train = [sample("base")]
            validation = [sample("held", "What is on tomorrow?")]
            candidates = train + [
                sample("new", "What do I have scheduled?"),
                sample("forbidden", "Rejected"),
                sample("copy"),
            ]
            sha = facts.save_rows(verified / "train.jsonl", candidates)
            (verified / "manifest.json").write_text(json.dumps({"train_sha256": sha}))
            splits = {
                k: {"sft_sha256": facts.save_rows(src / f"{k}.jsonl", rs)}
                for k, rs in (("train", train), ("validation", validation))
            }
            (src / "manifest.json").write_text(json.dumps({"splits": splits}))
            worlds = {item["id"]: {} for item in candidates}

            def inspect(row, world):
                return ({"bad"} if row["id"] == "forbidden" else set(), set())

            with (
                patch.object(facts, "recover_sources", return_value=worlds),
                patch.object(facts, "inspect_row", side_effect=inspect),
            ):
                result = facts.build(src, verified, root / "built")
                self.assertEqual(result["changes"], {"revised": 1, "added": 1, "rejected": 1})
                self.assertEqual(result, facts.build(src, verified, root / "again"))
                self.assertEqual(result["splits"]["train"]["sft_rows"], 2)
                self.assertEqual(
                    (src / "validation.jsonl").read_bytes(), (root / "built/validation.jsonl").read_bytes()
                )
                with self.assertRaises(FileExistsError):
                    facts.build(src, verified, root / "built")
                (verified / "train.jsonl").write_text("bad")
                with self.assertRaisesRegex(ValueError, "receipt"):
                    facts.build(src, verified, root / "changed")
