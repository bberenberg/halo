"""Regression coverage for semantic checks on prepared cards and note writes."""

import unittest
from copy import deepcopy

from competition.personal_assistant.action_semantics import semantic_failures
from competition.personal_assistant.simulator import PersonalAssistantSimulator
from competition.personal_assistant.world_gen import generate_episodes
from competition.personal_assistant.world_gen_v2 import generate_v2_episodes


class ActionSemanticsTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.episodes = [
            episode
            for seed, count, split in ((202601, 180, "eval"), *((s, 120, "fresh") for s in (303001, 303002, 303003)))
            for episode in generate_episodes(seed, count, split=split, surface="chat")
        ]

    def _episode(self, tool):
        return next(ep for ep in self.episodes if tool in ep["answer"]["tools_required"])

    def _check(self, tool, **changes):
        ep = self._episode(tool)
        calls = deepcopy(ep["oracle_calls"])
        action = next(call for call in calls if call["name"] == tool)
        action["arguments"].update(changes)
        return semantic_failures(ep, calls, None, ep["oracle_response"])

    def test_held_out_chat_oracles(self):
        self.assertEqual(len(self.episodes), 540)
        for ep in self.episodes:
            sim = PersonalAssistantSimulator(ep["world"])
            for call in ep["oracle_calls"]:
                sim.call(call["name"], call["arguments"])
            with self.subTest(episode=ep["id"]):
                self.assertEqual(semantic_failures(ep, sim.call_log, None, ep["oracle_response"]), [])

    def test_wrong_cards_fail_even_when_summary_is_perfect(self):
        changes = (
            ("prepare_mail_draft", {"cc": ["other@plan.example"]}),
            ("prepare_mail_draft", {"bcc": ["other@plan.example"]}),
            ("prepare_mail_reply", {"selectionKey": "another"}),
            ("prepare_mail_reply", {"body": "I cannot approve this launch."}),
            ("prepare_mail_reply", {"body": "This is not approved."}),
            ("prepare_mail_reply", {"body": "I reject the release."}),
            ("prepare_mail_triage", {"selectionKeys": ["unknown"]}),
            ("prepare_mail_triage", {"selectionKeys": []}),
            ("prepare_mail_triage", {"snoozeUntilTime": "09:17"}),
            ("prepare_event", {"title": "Unrelated meeting"}),
            ("prepare_event", {"time": "00:17"}),
            ("prepare_event", {"durationMinutes": 17}),
            ("prepare_event", {"location": "Another room"}),
            ("prepare_event", {"recurrence": "daily"}),
            ("prepare_event_from_email", {"sourceStart": "2030-01-01T13:00:00+00:00"}),
            ("prepare_event_from_email", {"title": "Other proposal"}),
            ("prepare_event_update", {"newTime": "00:17"}),
            ("prepare_event_update", {"newTitle": "Unexpected change"}),
            ("prepare_event_cancel", {"eventKey": "somewhere_else"}),
            ("prepare_event_rsvp", {"response": "invalid"}),
            ("prepare_task", {"title": "Different task"}),
            ("prepare_task", {"day": "2050-01-01"}),
            ("prepare_meal", {"foods": ["unrelated"]}),
            ("create_note", {"text": "Different content"}),
        )
        for tool, override in changes:
            with self.subTest(tool=tool, override=override):
                self.assertTrue(self._check(tool, **override))

    def test_unrequested_and_duplicate_actions_fail(self):
        ep = self._episode("prepare_mail_draft")
        draft = next(c for c in ep["oracle_calls"] if c["name"] == "prepare_mail_draft")
        for extra in (draft, {"name": "create_note", "arguments": {"text": "Extra"}}):
            self.assertTrue(semantic_failures(ep, [*ep["oracle_calls"], extra], None, ep["oracle_response"]))
        self.assertTrue(semantic_failures(ep, [], None, ep["oracle_response"]))
        self.assertTrue(semantic_failures({"surface": "chat", "oracle_calls": []}, [draft], None, ""))

    def test_extra_recipients_fail_even_when_requested_recipient_is_present(self):
        ep = self._episode("prepare_mail_draft")
        draft = next(c for c in ep["oracle_calls"] if c["name"] == "prepare_mail_draft")
        self.assertTrue(self._check("prepare_mail_draft", to=[*draft["arguments"]["to"], "other@plan.example"]))

    def test_triage_query_must_resolve_to_exactly_the_intended_threads(self):
        threads = [
            {"subject": subject, "sender": "sender@plan.example", "selectionKey": str(i)}
            for i, subject in enumerate(("Project notice", "Project update"))
        ]
        action = {"name": "prepare_mail_triage", "arguments": {"action": "archive", "selectionKeys": ["0"]}}
        ep = {"world": {"today": "2030-01-01", "threads": threads}, "oracle_calls": [action]}
        for query, allowed in (("Project notice", True), ("Project", False), ("Project update", False)):
            actual = {"name": "prepare_mail_triage", "arguments": {"action": "archive", "query": query}}
            self.assertEqual(not semantic_failures(ep, [actual], None, ""), allowed)

    def test_event_duration_restatement_does_not_change_target(self):
        ep = self._episode("prepare_event_update")
        card = next(c["arguments"] for c in ep["oracle_calls"] if c["name"] == "prepare_event_update")
        self.assertFalse(self._check("prepare_event_update", newDay=card["eventDay"], newDurationMinutes=30))
        self.assertTrue(self._check("prepare_event_update", newDurationMinutes=90))

    def test_follow_up_action_is_checked_against_its_own_turn(self):
        turns = 0
        for ep in generate_v2_episodes(5001, 40, category="multi-user-turn"):
            for follow_up in ep["follow_up_turns"]:
                if "prepare_task" not in follow_up["answer"]["tools_required"]:
                    continue
                turns += 1
                second = {**ep, **follow_up}
                self.assertFalse(semantic_failures(second, follow_up["oracle_calls"], None, ""))
                self.assertTrue(semantic_failures(second, ep["oracle_calls"], None, ""))
        self.assertGreater(turns, 0)

    def test_equivalent_values_and_optional_actions(self):
        self.assertFalse(self._check("prepare_mail_reply", body="Signed off. You can proceed."))
        self.assertFalse(self._check("prepare_event", time="11:00 AM"))
        self.assertFalse(self._check("prepare_meal", day="today"))
        ep = next(
            ep
            for ep in self.episodes
            if ep["edge_case"] == "unsubscribe_check" and "prepare_mail_triage" not in ep["answer"]["tools_required"]
        )
        self.assertFalse(semantic_failures(ep, ep["oracle_calls"][:-1], None, ep["oracle_response"]))
        self.assertFalse(
            semantic_failures({"surface": "mail-composer", "oracle_calls": []}, ep["oracle_calls"], None, "")
        )
        self.assertFalse(semantic_failures({"surface": "chat"}, ep["oracle_calls"], None, ""))
