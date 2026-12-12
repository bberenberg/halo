import unittest
from collections import Counter

from competition.personal_assistant.chat_breadth import select
from competition.personal_assistant.world_gen import generate_episodes


class BreadthTests(unittest.TestCase):
    def test_caps_each_family_after_overlap_removal(self):
        candidates = generate_episodes(1381, 320, surface="chat", split="fresh")
        protected = {ep["prompt"] for ep in candidates[:15]}
        rows, report = select(candidates, protected, 2)
        self.assertTrue(rows)
        self.assertTrue(protected.isdisjoint(ep["prompt"] for ep in rows))
        counts = Counter(ep["edge_case"] for ep in rows)
        self.assertEqual(counts, report["counts"])
        self.assertLessEqual(max(counts.values()), 2)
        self.assertEqual(len(candidates), len(rows) + sum(report["skipped"].values()))
        self.assertEqual(select(candidates, protected, 2)[0], rows)

    def test_refuses_unusable_trials(self):
        chat = generate_episodes(7, 10, surface="chat")
        with self.assertRaises(ValueError):
            select(chat, set(), 0)
        with self.assertRaises(ValueError):
            select(chat, {ep["prompt"] for ep in chat}, 2)
        with self.assertRaises(ValueError):
            select(generate_episodes(14, 1, surface="mail-composer"), set(), 2)
        with self.assertRaises(ValueError):
            select([chat[0], {**chat[1], "id": chat[0]["id"], "prompt": "A different request."}], set(), 2)
