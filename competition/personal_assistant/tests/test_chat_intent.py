import copy
import unittest

from competition.personal_assistant.chat_intent import demonstration, score, select
from competition.personal_assistant.world_gen import generate_episodes


class ChatIntentTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.prefixes = ["Hello! It's lovely outside.", "I'm done with my notes.", "I finished a run."]
        cls.pool = generate_episodes(82119, 160, split="fresh", surface="chat")
        cls.episodes = select(cls.pool, cls.prefixes, "intent", set(), 1)
        cls.cases = {("intent", ep["id"]): ep for ep in cls.episodes}
        cls.checked = {k: {"audited": True} for k in cls.cases}
        cls.rows = [
            {"split_tag": "intent", "id": ep["id"], "messages": demonstration(ep)["messages"]} for ep in cls.episodes
        ]

    def test_either_overuse_or_silence_fails_a_pair(self):
        self.assertEqual(score(self.cases, self.checked, self.rows)["both"], 3)
        rows = copy.deepcopy(self.rows)
        rows[0]["messages"].insert(2, rows[1]["messages"][2])
        rows[3]["messages"] = rows[2]["messages"]
        res = score(self.cases, self.checked, rows)
        self.assertEqual(res["both"], 1)
        self.assertEqual(res["idle_pass"], 2)
        self.assertEqual(res["request_pass"], 2)
        self.assertEqual(res["idle_with_calls"], 1)

    def test_caps_tools_and_checks_both_the_context_and_underlying_task(self):
        names = {c["name"] for ep in self.episodes for c in ep["oracle_calls"]}
        self.assertEqual(len(names), 3)
        with self.assertRaises(ValueError):
            select(self.pool, self.prefixes, "intent", {self.prefixes[0]}, 1)
        protected = self.episodes[1]["prompt"][len(self.prefixes[0]) + 1 :]
        new = select(self.pool, self.prefixes, "intent", {protected}, 1)
        self.assertTrue(all(not ep["prompt"].endswith(protected) for ep in new))

    def test_rejects_mismatched_context_and_trace_coverage(self):
        for key in ("world", "prompt"):
            cases = copy.deepcopy(self.cases)
            cases["intent", self.rows[0]["id"]][key] = "changed"
            with self.assertRaises(ValueError):
                score(cases, self.checked, self.rows)
        for rows in [self.rows[:-1], self.rows + self.rows[:1]]:
            with self.assertRaises(ValueError):
                score(self.cases, self.checked, rows)
