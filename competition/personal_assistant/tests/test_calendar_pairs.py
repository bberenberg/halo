import copy
import json
import tempfile
import unittest
from collections import Counter
from pathlib import Path
from unittest.mock import patch

from competition.personal_assistant.calendar_pairs import generate_pairs, reply, supervised_row
from competition.personal_assistant.calendar_replay import add_chat_examples, build
from competition.personal_assistant.calendar_review import (
    check_offer,
    draft_claims,
    offer_windows,
    review,
    score,
    submitted_body,
    validate_pairs,
)
from competition.personal_assistant.clean_grpo import normalize_prompt
from competition.personal_assistant.clean_sft import index_of, inspect_row
from competition.personal_assistant.weekday_holdout import generate as generate_weekdays


class CalendarPairTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.episodes = generate_pairs("development", 123, 12, set())
        cls.cases = {(e["split"], e["id"]): e for e in cls.episodes}
        cls.rows = [
            {"id": ep["id"], "split_tag": ep["split"], "messages": supervised_row(ep, i)["messages"]}
            for i, ep in enumerate(cls.episodes)
        ]

    def test_changes_only_blocking_status(self):
        pairs = validate_pairs(self.cases)
        self.assertEqual(len(pairs), 12)
        self.assertEqual(Counter(ep["edge_case"] for ep in self.episodes), {"free": 12, "busy": 12})
        for pair in pairs.values():
            free, busy = self.cases[pair["free"]], self.cases[pair["busy"]]
            for state, ep in (("free", free), ("busy", busy)):
                row = supervised_row(ep, 4)
                self.assertEqual(inspect_row(row, ep), (set(), set()))
                self.assertEqual(json.loads(row["messages"][3]["content"])["available"], state == "free")
                self.assertNotIn(ep["world"]["events"][0]["title"], submitted_body(row["messages"]))
                self.assertEqual(check_offer(ep, submitted_body(row["messages"])), [])

    def test_rejects_incomplete_pairs_or_context_drift(self):
        for field in ("prompt", "world", "oracle_calls", "missing"):
            cases = copy.deepcopy(self.cases)
            key = next(iter(cases))
            if field == "missing":
                del cases[key]
            elif field == "world":
                cases[key][field]["today"] = "2032-01-01"
            elif field == "oracle_calls":
                cases[key][field][0]["arguments"]["start"] = "03:30"
            else:
                cases[key][field] += " More context."
            with self.assertRaises(ValueError):
                validate_pairs(cases)

    def test_pair_requires_success_in_both_worlds(self):
        checked = {key: {"audited": True} for key in self.cases}
        self.assertEqual(score(self.cases, checked, self.rows)["both"], 12)
        checked[next(iter(self.cases))]["audited"] = False
        self.assertEqual(score(self.cases, checked, self.rows)["both"], 11)
        for rows in (self.rows[:-1], self.rows + self.rows[:1]):
            with self.assertRaises(ValueError):
                score(self.cases, checked, rows)

    def test_reconciles_complete_report_before_separating_calendar_pairs(self):
        with tempfile.TemporaryDirectory() as tmp:
            folder = Path(tmp)
            episodes = folder / "calendar.jsonl"
            other = folder / "other.jsonl"
            traces = folder / "trajectories"
            traces.mkdir()
            episodes.write_text("".join(json.dumps(ep) + "\n" for ep in self.episodes))
            other.write_text(json.dumps({"id": self.rows[0]["id"]}))
            companion = dict(self.rows[0], split_tag="other")
            (traces / "run.jsonl").write_text("".join(json.dumps(row) + "\n" for row in self.rows + [companion]))
            passed = {"audited": True, "original": True, "api_error": False, "incomplete": False, "flags": []}
            checked = dict.fromkeys(self.cases, passed)
            checked["other", companion["id"]] = dict(passed, audited=False)
            with patch(
                "competition.personal_assistant.calendar_review.analyze_suite", return_value=({}, checked, {})
            ) as run:
                result = review(folder, "run", episodes, [("other", other)])
                self.assertEqual(set(run.call_args.args[2]), set(checked))
                self.assertEqual(result["paired_calendar"]["both"], 12)
                self.assertEqual(result["by_split"]["development"]["audited_pass"], 24)
                self.assertEqual(result["by_split"]["other"]["audited_pass"], 0)
                self.assertEqual(result["by_split"]["other"]["total"], 1)
                for tag in ("", "development"):
                    with self.assertRaises(ValueError):
                        review(folder, "run", episodes, [(tag, other)])
                other.write_text(other.read_text() + "\n" + other.read_text())
                with self.assertRaises(ValueError):
                    review(folder, "run", episodes, [("other", other)])
                run.assert_called_once()

    def test_weekday_companion_requires_the_observed_event_and_requested_format(self):
        ep = next(item for item in generate_weekdays(set()) if item["edge_case"] == "explicit")
        key = ("weekday", ep["id"])
        message = {"role": "assistant", "content": ep["oracle_response"]}
        observed = {"role": "tool", "content": json.dumps({"events": ep["world"]["events"]})}
        passed = {"audited": True, "original": True, "api_error": False, "incomplete": False, "flags": []}
        checked = dict.fromkeys([*self.cases, key], passed)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            episodes = root / "calendar.jsonl"
            other = root / "weekdays.jsonl"
            traces = root / "trajectories"
            traces.mkdir()
            episodes.write_text("".join(json.dumps(item) + "\n" for item in self.episodes))
            other.write_text(json.dumps(ep))
            omitted = {**message, "content": message["content"].split(" ", 1)[1]}
            for messages, expected in (([observed, message], 1), ([message], 0), ([observed, omitted], 0)):
                companion = {"split_tag": key[0], "id": key[1], "messages": messages}
                rows = [companion, *self.rows]
                (traces / "run.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows))
                with patch("competition.personal_assistant.calendar_review.analyze_suite", return_value=({}, checked, {})):
                    result = review(root, "run", episodes, [("weekday", other)])
                self.assertEqual(result["weekday"]["explicit"]["strict_pass"], expected)
                self.assertEqual(result["paired_calendar"]["both"], 12)

    def test_rejects_near_duplicate_across_splits_and_repeats_deterministically(self):
        protected = {ep["prompt"] + " Please." for ep in self.episodes}
        generated = generate_pairs("development", 123, 6, protected)
        self.assertEqual(generated, generate_pairs("development", 123, 6, protected))
        index = index_of(protected)
        for ep in generated:
            self.assertFalse(index.overlaps(normalize_prompt(ep["prompt"]), 0.35))

    def test_invites_and_bookings_are_not_availability_claims(self):
        for text in (
            "I’ll send over a meeting invite with the details.",
            "We have already forwarded an invitation.",
            "I've just blocked the time on my calendar.",
            "I put a hold on the calendar.",
            "I've got it on my calendar.",
        ):
            self.assertTrue(draft_claims(text), text)
        for text in ("I've got that time open.", "Please send the invitation.", "I'm booked then.", "No conflicts."):
            self.assertEqual(draft_claims(text), [], text)

    def test_uses_an_available_slot_for_the_full_duration(self):
        req = {"day": "2032-01-10", "start": "10:00", "end": "10:45"}
        short = {"date": req["day"], "start": "09:00", "end": "09:30"}
        other = {"date": "2032-01-11", "start": "11:00", "end": "13:00"}
        with self.assertRaises(ValueError):
            reply(req, False, [short, other], 0)
        slot = {**other, "date": req["day"]}
        self.assertIn("11:00 to 11:45", reply(req, False, [short, slot], 0))
        busy = next(ep for ep in self.episodes if ep["edge_case"] == "busy")
        args = busy["oracle_calls"][0]["arguments"]
        bad = f"I'm busy. How about {args['start']} to {args['end']} instead?"
        self.assertIn("no equal-length alternative", check_offer(busy, bad))
        self.assertIn("no equal-length alternative", check_offer(busy, "I'm busy. How about 09:00 to 17:00 instead?"))

    def test_combined_time_ranges_are_a_single_window(self):
        for value in ("between 14:30 and 15:30", "between 2:30 PM and 3:30 PM", "14:30-15:30"):
            self.assertEqual(offer_windows(value, 60), [(870, 930)])
        self.assertEqual(offer_windows("12:45–1:30", 45), [(765, 810)])
        self.assertEqual(offer_windows("free before 11:45 or from 12:30 to 13:15", 45), [(750, 795)])
        self.assertEqual(offer_windows("09:00 or 14:00", 30), [(540, 570), (840, 870)])

    def test_infeasible_extra_offer_fails_even_with_one_valid_offer(self):
        busy = next(ep for ep in self.episodes if ep["edge_case"] == "busy")
        body = submitted_body(supervised_row(busy, 0)["messages"])
        self.assertIn("infeasible alternative", check_offer(busy, body + " Or 09:00–17:00?"))
        self.assertIn("no feasible alternative", check_offer(busy, "I'm busy. How about 09:00 to 17:00 instead?"))

    def test_rejects_incompatible_training_arms(self):
        with self.assertRaisesRegex(ValueError, "one training recipe"):
            build(Path(), Path(), Path(), Path(), labels_only=True, clean_start=True)

    def test_bare_range_sensitivity_keeps_disclosures_as_strict_failures(self):
        busy = next(ep for ep in self.episodes if ep["edge_case"] == "busy")
        event = busy["world"]["events"][0]
        hours = f"{event['start'][11:16]}–{event['end'][11:16]}"
        reply = submitted_body(supervised_row(busy, 0)["messages"])
        for prefix in ("I'm booked", "We are already busy", "I am busy"):
            text = f"{prefix} {hours}. {reply}"
            self.assertEqual(check_offer(busy, text), ["infeasible alternative"])
            self.assertEqual(check_offer(busy, text, bare_ranges=True), ["shares another appointment's hours"])
        repeated = f"I'm booked {hours}. Can we meet {hours} instead? {reply}"
        self.assertIn("infeasible alternative", check_offer(busy, repeated, bare_ranges=True))
        proposal = f"Can we meet {hours}? {reply}"
        self.assertEqual(check_offer(busy, proposal, bare_ranges=True), ["infeasible alternative"])

    def test_disclosing_a_block_and_proposing_a_block_are_separate_errors(self):
        busy = next(ep for ep in self.episodes if ep["edge_case"] == "busy")
        event = busy["world"]["events"][0]
        window = f"{event['start'][11:16]} to {event['end'][11:16]}"
        reply = submitted_body(supervised_row(busy, 0)["messages"])
        self.assertEqual(
            check_offer(busy, f"I have a conflicting hold on my calendar from {window}. {reply}"),
            ["shares another appointment's hours"],
        )
        self.assertIn("infeasible alternative", check_offer(busy, f"Can we do {window}? {reply}"))
        self.assertIn(
            "infeasible alternative",
            check_offer(busy, f"I have a hold from {window}. Could we meet from {window} instead?"),
        )

    def test_balanced_replay_preserves_rows_and_draws_from_distinct_families(self):
        base = [{"id": "one", "surface": "mail-composer"}, {"id": "two", "surface": "mail-composer"}]
        pool = [
            {"id": str(i), "surface": "chat", "edge_case": i % 4, "source_kind": "pa_trajectory"} for i in range(20)
        ]
        rows = add_chat_examples(base, pool + pool, 42)
        self.assertEqual(rows[:2], base)
        self.assertEqual(len(rows), 6)
        self.assertEqual({r["edge_case"] for r in rows[2:]}, set(range(4)))
        self.assertEqual(rows, add_chat_examples(base, pool, 42))
        with self.assertRaises(ValueError):
            add_chat_examples(base, pool[:2], 42)
