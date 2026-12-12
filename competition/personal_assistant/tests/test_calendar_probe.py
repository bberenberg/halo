import json
import tempfile
import unittest
from collections import Counter
from datetime import date, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

from competition.personal_assistant import calendar_probe, weekday_holdout
from competition.personal_assistant.clean_grpo import normalize_prompt
from competition.personal_assistant.clean_sft import index_of, save_rows
from competition.personal_assistant.eval_api_model import load_held_out_episodes
from competition.personal_assistant.replay_audit import digest, replay
from competition.personal_assistant.tests.test_weekday_holdout import _trial


class CalendarProbeTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.previous = weekday_holdout.generate(set())
        cls.episodes = calendar_probe.generate(set())
        cls.cases = {("weekday", ep["id"]): ep for ep in cls.episodes}

    def test_separate_ids_dates_and_prompts(self):
        self.assertEqual(len(self.cases), 128)
        self.assertFalse(self.cases.keys() & {("weekday", ep["id"]) for ep in self.previous})
        self.assertNotEqual(calendar_probe.SEED, weekday_holdout.SEED)
        prior_dates = {e["start"][:10] for ep in self.previous for e in ep["world"]["events"]}
        prompts = {normalize_prompt(ep["prompt"]) for ep in self.previous}
        index = index_of(prompts)
        dates = set()
        for ep in self.episodes:
            self.assertEqual(ep["seed"], calendar_probe.SEED)
            self.assertEqual(ep["_split_tag"], "weekday")
            target = ep["oracle_calls"][0]["arguments"]["startDate"]
            self.assertNotIn(target, dates)
            dates.add(target)
            self.assertEqual(ep["prompt"].count(target), 1)
            self.assertIsNone(weekday_holdout.DAY_TOKEN.search(ep["prompt"]))
            self.assertEqual(
                "weekday" in ep["prompt"] or "day of the week" in ep["prompt"], ep["edge_case"] == "explicit"
            )
            key = normalize_prompt(ep["prompt"])
            self.assertNotIn(key, prompts)
            self.assertFalse(index.overlaps(key, 0.35))
            prompts.add(key)
            index.add(key)
            zone = ZoneInfo(ep["world"]["timezone"])
            for event in ep["world"]["events"]:
                self.assertNotIn(event["start"][:10], prior_dates)
                for field in ("start", "end"):
                    stamp = datetime.fromisoformat(event[field])
                    self.assertIsNotNone(stamp.utcoffset())
                    self.assertEqual(stamp.utcoffset(), stamp.astimezone(zone).utcoffset())

    def test_balanced_years_and_weekdays(self):
        for group in ("explicit", "neutral"):
            days = [
                date.fromisoformat(ep["oracle_calls"][0]["arguments"]["startDate"])
                for ep in self.episodes
                if ep["edge_case"] == group
            ]
            self.assertEqual(Counter(d.year for d in days), dict.fromkeys(range(2026, 2030), 16))
            self.assertEqual(sorted(Counter(d.weekday() for d in days).values()), [9] * 6 + [10])

    def test_original_simulator_and_scoring(self):
        for variant, expected in (("correct", 128), ("missing", 64), ("wrong", 0)):
            rows = []
            for ep in self.episodes:
                text = ep["oracle_response"]
                day, rest = text.split(", ", 1)
                if variant == "missing":
                    text = rest
                elif variant == "wrong":
                    names = weekday_holdout.DAYS
                    text = f"{names[names.index(day) - 1]}, {rest}"
                rows.append(_trial(ep, text))
            results = weekday_holdout.score(self.cases, replay(self.cases, rows), rows)
            self.assertEqual(results["strict_pass"], expected)
            if variant == "missing":
                self.assertEqual(results["neutral"]["strict_pass"], 64)

    def test_build_screens_followups_and_prior_inputs(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            old = root / "weekday.jsonl"
            save_rows(old, self.previous)
            src = root / "training.jsonl"
            first, second = (ep["prompt"] for ep in self.episodes[:2])
            save_rows(src, [{"prompt": first, "follow_up_turns": [{"user": second + " Thanks."}]}])
            out = root / "probe"
            report = calendar_probe.build([old, src], out)
            self.assertEqual(report, json.loads((out / "manifest.json").read_text()))
            self.assertEqual(report["protected_inputs"], {digest(old): 128, digest(src): 2})
            self.assertEqual(report["sha256"], digest(out / "weekday.jsonl"))
            self.assertEqual(report["groups"], {"explicit": 64, "neutral": 64})
            loaded = load_held_out_episodes(repo_id=str(out), files=[("weekday", "weekday.jsonl")])
            self.assertEqual(loaded, calendar_probe.generate({first, second + " Thanks."}))
            self.assertTrue({first, second}.isdisjoint(ep["prompt"] for ep in loaded))
            with self.assertRaises(FileExistsError):
                calendar_probe.build([old, src], out)
            with self.assertRaises(ValueError):
                calendar_probe.build([], root / "empty")
