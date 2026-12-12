import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import pyarrow as pa
import pyarrow.parquet as pq

from competition.personal_assistant import clean_sft


def row(key, *turns):
    return {
        "id": key,
        "edge_case": "revision",
        "source_kind": "pa_trajectory",
        "messages": [{"role": "user", "content": text} for text in turns],
    }


class SplitTests(unittest.TestCase):
    def test_screens_later_turns_in_both_training_stages_and_both_evaluation_splits(self):
        followup = "Please move the original appointment to the first available time next Thursday afternoon"
        train = [row("training", "Plan an appointment", followup)]
        valid = [
            row("exact", "Schedule a call", followup.upper() + "."),
            row("near", "Check my calendar", followup + " if possible"),
            row("from_grpo", "Read the note", "Undo that"),
            row("distinct", "List reminders", "Only overdue ones"),
        ]
        with tempfile.TemporaryDirectory() as d:
            root = Path(d)
            clean_sft.save_rows(root / "train.jsonl", train)
            clean_sft.save_rows(root / "validation.jsonl", valid)
            (root / "holdout_prompts.json").write_text("[]")
            (root / "stage").mkdir()
            stage = {}
            groups = {
                "train": [row("a", "Fetch the message", "Undo that")],
                "test": [row("b", "Send a new request", followup), row("c", "Check deliveries")],
            }
            for split, examples in groups.items():
                file = root / "stage" / f"{split}.parquet"
                pq.write_table(pa.Table.from_pylist([{"prompt": r["messages"]} for r in examples]), file)
                stage[split] = {"sha256": clean_sft.digest(file)}
            (root / "manifest.json").write_text(json.dumps({"stages": {"stage": stage}}))
            with (
                patch.object(clean_sft, "hf_hub_download", side_effect=lambda repo, name, **kw: root / name),
                patch.object(clean_sft, "suites", return_value=({}, {})),
                patch.object(clean_sft, "recover_sources", return_value={}),
                patch.object(clean_sft, "inspect_row", side_effect=lambda *args: (set(), set())),
            ):
                current = clean_sft.run(root, root / "current")
                previous = clean_sft.run(root, root / "previous", historical_first_request=True)
            self.assertEqual(current["train"], previous["train"])
            self.assertEqual(current["validation"]["reasons"], {"similar_training_request": 3})
            self.assertEqual(json.loads((root / "current/validation.jsonl").read_text())["id"], "distinct")
            self.assertEqual(previous["validation"]["output"], 4)
            self.assertEqual(current["eligible_grpo_test_indices"], {"stage": [1]})
            self.assertEqual(previous["eligible_grpo_test_indices"], {"stage": [0, 1]})

    def test_rejects_missing_or_empty_turns(self):
        for turns in ([], [""], ["Query", "  "]):
            with self.assertRaises(ValueError):
                clean_sft.split_keys(turns, False)
