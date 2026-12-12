import copy
import unittest
from collections import defaultdict

from competition.personal_assistant.alternative_transfer import generate, openings
from competition.personal_assistant.calendar_pairs import supervised_row
from competition.personal_assistant.calendar_review import score_alternatives


class AlternativeTransferTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.episodes = generate(901, 12, set())
        cls.cases = {(e["split"], e["id"]): e for e in cls.episodes}
        cls.checked = {key: {"audited": True} for key in cls.cases}
        cls.rows = [
            {"split_tag": tag, "id": key, "messages": supervised_row(e, i)["messages"]}
            for i, ((tag, key), e) in enumerate(cls.cases.items())
        ]

    def test_must_change_the_proposal_when_only_the_opening_changes(self):
        self.assertEqual(generate(901, 12, set()), self.episodes)
        self.assertEqual(score_alternatives(self.cases, self.checked, self.rows)["both"], 12)
        by_prompt = defaultdict(list)
        for row in copy.deepcopy(self.rows):
            ep = self.cases[row["split_tag"], row["id"]]
            by_prompt[ep["prompt"]].append(row)
        swapped = []
        for first, second in by_prompt.values():
            self.assertEqual(first["messages"][3], second["messages"][3])
            self.assertNotEqual(first["messages"][5], second["messages"][5])
            second["messages"][-2] = first["messages"][-2]
            swapped.extend([first, second])
        scores = score_alternatives(self.cases, self.checked, swapped)
        self.assertEqual(scores["proposed_both"], 0)
        self.assertEqual(scores["both"], 0)

    def test_does_not_promote_a_failed_audit_or_drop_missing_rows(self):
        checked = copy.deepcopy(self.checked)
        checked[next(iter(checked))]["audited"] = False
        scores = score_alternatives(self.cases, checked, self.rows)
        self.assertEqual(scores["proposed_both"], 12)
        self.assertEqual(scores["both"], 11)
        for rows in (self.rows[:-1], self.rows + self.rows[:1]):
            with self.assertRaises(ValueError):
                score_alternatives(self.cases, self.checked, rows)

    def test_rejects_changed_prompts_and_repeated_availability(self):
        for edit in ("prompt", "context", "identical", "missing"):
            cases = copy.deepcopy(self.cases)
            key = next(iter(cases))
            if edit == "prompt":
                cases[key]["prompt"] += " More context"
            elif edit == "context":
                cases[key]["world"]["open_thread_id"] = "changed"
            elif edit == "identical":
                other = next(k for k, ep in cases.items() if k != key and ep["pair_id"] == cases[key]["pair_id"])
                cases[key]["world"] = cases[other]["world"]
            else:
                del cases[key]
            with self.assertRaises(ValueError):
                openings(cases)
