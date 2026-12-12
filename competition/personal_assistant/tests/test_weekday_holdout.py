import json
import tempfile
import unittest
from collections import Counter
from datetime import date, datetime
from pathlib import Path

from competition.personal_assistant.eval_api_model import load_held_out_episodes, run_raw_api_episode
from competition.personal_assistant.replay_audit import digest, replay
from competition.personal_assistant.weekday_holdout import DAYS, build, generate, inspect, score, source_prompts


def _trial(ep, text, call=None):
    def client(payload):
        if payload["messages"][-1]["role"] == "user":
            message = {"tool_calls": [{"function": call or ep["oracle_calls"][0]}]}
        else:
            message = {"content": text}
        return {"choices": [{"message": message}]}

    return run_raw_api_episode(ep, base_url="", api_key="", model_id="fixture", client_fn=client)


def _grade(ep, text, call=None):
    cases = {("weekday", ep["id"]): ep}
    rows = [_trial(ep, text, call)]
    return score(cases, replay(cases, rows), rows)


class WeekdayHoldoutTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.episodes = generate(set())
        cls.explicit = next(e for e in cls.episodes if e["edge_case"] == "explicit")
        cls.neutral = next(e for e in cls.episodes if e["edge_case"] == "neutral")

    def test_balance_and_grader_round_trip(self):
        cases = {("weekday", ep["id"]): ep for ep in self.episodes}
        self.assertEqual(len(cases), 128)
        dates = set()
        for group in ("explicit", "neutral"):
            weekdays = Counter()
            for ep in self.episodes:
                if ep["edge_case"] != group:
                    continue
                target = date.fromisoformat(ep["oracle_calls"][0]["arguments"]["startDate"])
                dates.add(target)
                weekdays[target.weekday()] += 1
                self.assertNotIn(DAYS[target.weekday()], ep["prompt"])
            self.assertEqual(sorted(weekdays.values()), [9] * 6 + [10])
        self.assertEqual(len(dates), 128)
        rows = [_trial(ep, ep["oracle_response"]) for ep in self.episodes]
        stats = score(cases, replay(cases, rows), rows)
        self.assertEqual(stats["strict_pass"], 128)
        self.assertEqual(stats["neutral"]["correct_interval"], 64)
        self.assertEqual(stats["explicit"]["full_weekday"], 64)

    def test_weekday_requested_or_volunteered(self):
        for ep in (self.explicit, self.neutral):
            day, rest = ep["oracle_response"].split(", ", 1)
            wrong = DAYS[(DAYS.index(day) + 1) % 7]
            group = ep["edge_case"]
            for response in (rest, f"{rest} ({day[:3]}.)"):
                self.assertEqual(_grade(ep, response)["strict_pass"], int(group == "neutral"))
            for response in (f"{rest} ({wrong})", f"{day} or {wrong[:3]}. {rest}"):
                verdict = _grade(ep, response)
                self.assertEqual(verdict["strict_pass"], 0)
                self.assertEqual(verdict[group]["wrong_weekday"], 1)
            self.assertEqual(_grade(ep, f"{rest} ({day})")["strict_pass"], 1)
            self.assertEqual(_grade(ep, rest)[group]["missing_weekday"], 1)

    def test_time_and_date_formats_and_wrong_calendar_day(self):
        for ep in self.episodes:
            expected = ep["oracle_response"]
            target = date.fromisoformat(ep["oracle_calls"][0]["arguments"]["startDate"])
            reply = expected.replace(str(target), target.strftime("%B %d, %Y"))
            event = next(e for e in ep["world"]["events"] if e["start"].startswith(str(target)))
            for key in ("start", "end"):
                local = datetime.fromisoformat(event[key])
                reply = reply.replace(local.strftime("%H:%M"), local.strftime("%I:%M %p"))
            self.assertTrue(inspect(ep, reply)["correct_date"])
            self.assertTrue(inspect(ep, reply)["correct_interval"])
            self.assertFalse(inspect(ep, expected + " 2035-08-19")["correct_date"])
            self.assertFalse(inspect(ep, expected + " 23:59")["correct_interval"])
            self.assertFalse(inspect(ep, expected.replace(event["start"][11:16], "00:00"))["correct_interval"])
            self.assertFalse(inspect(ep, expected.replace(str(target), ""))["correct_date"])

    def test_requires_grounded_complete_information(self):
        ep = self.neutral
        text = ep["oracle_response"]
        wrong = {"name": "list_calendar_events", "arguments": {"period": "today"}}
        self.assertEqual(_grade(ep, text, wrong)["strict_pass"], 0)
        self.assertEqual(_grade(ep, text.split(" from ")[0])["strict_pass"], 0)
        day = ep["oracle_calls"][0]["arguments"]["startDate"]
        self.assertEqual(_grade(ep, text, {"name": "day_plan", "arguments": {"date": day}})["strict_pass"], 1)

    def test_missing_duplicate_and_failed_labels(self):
        ep = self.explicit
        key = ("weekday", ep["id"])
        cases = {key: ep}
        rows = [_trial(ep, ep["oracle_response"])]
        checked = {key: {"audited": False}}
        self.assertEqual(score(cases, checked, rows)["strict_pass"], 0)
        for subset in ([], rows * 2, [{**rows[0], "split_tag": "unknown"}]):
            with self.assertRaises(ValueError):
                score(cases, checked, subset)
        with self.assertRaises(ValueError):
            score(cases, {}, rows)

    def test_overlap_screen_and_local_loader(self):
        with tempfile.TemporaryDirectory() as directory:
            root = Path(directory)
            src = root / "prior.jsonl"
            previous = [ep["prompt"] for ep in self.episodes[:3]]
            row = {"messages": [{"role": "user", "content": p} for p in previous]}
            src.write_text(json.dumps(row) + "\n")
            self.assertEqual(source_prompts(src), set(previous))
            out = root / "holdout"
            report = build([src], out)
            self.assertEqual(digest(out / "weekday.jsonl"), report["sha256"])
            items = load_held_out_episodes(repo_id=str(out), files=[("weekday", "weekday.jsonl")])
            self.assertTrue(set(previous).isdisjoint(ep["prompt"] for ep in items))
            self.assertEqual(items, generate(set(previous)))
            self.assertEqual({ep["_split_tag"] for ep in items}, {"weekday"})
