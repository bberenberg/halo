import json
import unittest
from pathlib import Path

import yaml

COMPETITION = Path(__file__).resolve().parents[2]
TRACK = COMPETITION / "tracks/ft-hf"
ARMS = {"stock": "Stock", "original": "Original", "intentfix": "Intent", "facts": "Facts"}


class CalendarEvidenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.submission = yaml.safe_load((TRACK / "submission.yaml").read_text())
        cls.article = (COMPETITION / "WRITEUP_DRAFT.md").read_text()
        path = cls.submission["extra"]["calendar_facts_artifact"]
        cls.report = json.loads((COMPETITION.parent / path).read_text())

    def test_continuation_and_test_inputs_are_distinct_and_reproducible(self):
        report = self.report
        self.assertIn(self.submission["extra"]["calendar_facts_artifact"], self.submission["artifacts"])
        setup = report["training"]
        inputs = report["data"]
        study = report["facttrial"]
        self.assertEqual(setup["revision"], self.submission["extra"]["base_revision"])
        self.assertEqual(setup["revision"], study["base_revision"])
        self.assertEqual(study["repeats"], 3)
        self.assertEqual(set(study["sides"]), set(ARMS))
        self.assertEqual(setup["training_examples"], 1524 + inputs["generation"]["changes"]["added"])
        self.assertEqual(setup["validation_size"], 200)
        guide = (COMPETITION / "personal_assistant/CALENDAR_EXPERIMENTS.md").read_text()
        for name in ("train", "validation"):
            sha = setup[name + "_sha256"]
            self.assertEqual(sha, inputs["generation"]["splits"][name]["sft_sha256"])
            self.assertEqual(sha, inputs["reproduction"]["facts/" + name + ".jsonl"])
            self.assertIn(sha, guide)
        holdout = report["supplemental"]["holdout"]
        self.assertEqual(holdout["sha256"], study["data_sha256"]["weekday.jsonl"])
        self.assertEqual(holdout["sha256"], inputs["reproduction"]["weekday/weekday.jsonl"])
        self.assertIn(holdout["sha256"], guide)
        for scope in inputs["overlap"].values():
            self.assertEqual(scope["historical_validation"]["exact"] + scope["historical_validation"]["near_only"], 8)
            for name, row in scope.items():
                if name != "historical_validation":
                    self.assertEqual(row["exact"] + row["near_only"], 0)
        sides = study["sides"]
        parent = sides["original"]["adapter_sha256"]
        self.assertEqual(len(parent), 2)
        self.assertEqual(sides["facts"]["adapter_sha256"], [*parent, setup["adapter"]])
        self.assertEqual(sides["intentfix"]["adapter_sha256"][:-1], parent)
        self.assertNotEqual(sides["intentfix"]["adapter_sha256"][-1], setup["adapter"])

    def test_facts_table_and_changes_reconcile_with_the_same_job(self):
        supplement = self.report["supplemental"]
        for key, title in ARMS.items():
            row = self.report["facttrial"]["sides"][key]
            card = supplement["sides"][key]
            agenda = card["weekday"]
            self.assertEqual(len(row["pa720"]["audited"]), 3)
            self.assertEqual(agenda["total"]["total"], 128)
            for field, count in agenda["total"].items():
                self.assertEqual(count, sum(agenda[g][field] for g in ("explicit", "neutral")))
            self.assertEqual(agenda["explicit"]["total"], 64)
            self.assertLessEqual(agenda["explicit"]["strict_pass"], agenda["explicit"]["full_weekday"])
            majority = row["pa720"]["audited_majority"]
            screen = card["pa720"]["extended"]
            self.assertEqual(screen["audited"]["majority"], majority)
            adjusted = screen["retained_without_weekday_conflict"]["majority"]
            self.assertLessEqual(adjusted, majority)
            values = [
                title,
                majority,
                adjusted,
                row["confirmation"]["paired"]["both"],
                row["transfer"]["paired"]["both"],
                row["breadth"]["audited_pass"],
                row["ood160"]["audited_pass"],
                agenda["explicit"]["strict_pass"],
                agenda["neutral"]["strict_pass"],
            ]
            self.assertIn("| " + " | ".join(map(str, values)) + " |", self.article)
        self.assertEqual({x["before"] for x in supplement["comparisons"]}, {"original", "intentfix"})
        for comparison in supplement["comparisons"]:
            self.assertEqual(comparison["after"], "facts")
            for row in comparison["changes"].values():
                self.assertEqual(row["before"] + row["gained"] - row["lost"], row["after"])
                self.assertEqual(row["same"] + row["gained"] + row["lost"], row["total"])
