import json
import unittest
from pathlib import Path
from tempfile import TemporaryDirectory

import pyarrow as pa
import pyarrow.parquet as pq

from competition.personal_assistant.clean_grpo import (
    clean_split,
    export_stages,
    load_holdout_prompts,
    overlapping_prompts,
    prompt_family,
)


def action(index: int, term: str, reverse: bool = False) -> list[dict]:
    args = {"limit": 2, "filter": {"term": term, "labels": ["a", "b"]}}
    fn = {"name": "search", "arguments": json.dumps(args, sort_keys=reverse)}
    call = {"type": "function", "id": f"call{index}", "function": fn}
    return [{"role": "assistant", "content": "", "tool_calls": [call]}]


def group(prompt: str = "Search mail", alternate: str = "agenda") -> dict:
    return {
        "prompt": [{"role": "user", "content": prompt}],
        "tools": "[]",
        "completions": [action(i, "inbox" if i < 4 else alternate, reverse=i % 2 == 0) for i in range(8)],
        "rewards": [0.0, 1.0, 0.0, 1.0, 1.0, 1.0, 1.0, 1.0],
    }


class CleanGrpoTests(unittest.TestCase):
    def test_blocks_near_duplicate_requests_but_keeps_distinct_tasks_using_same_contact(self):
        reserved = {
            "Look up all messages sent last week about planning logistics for the retreat on Monday",
            "Search mail for noor@plan.example",
        }
        similar = "Look up all messages sent last week about planning logistics for the retreat on Tuesday"
        self.assertEqual(
            overlapping_prompts(
                [similar, "SEARCH MAIL FOR NOOR@PLAN.EXAMPLE!", "Schedule lunch with noor@plan.example"], reserved
            ),
            {similar.lower(), "search mail for noor plan example"},
        )

    def test_averages_identical_actions_without_reordering_or_modifying_prompts(self):
        source = pa.Table.from_pylist([group()])
        table, stats = clean_split(source, set())
        row = table.to_pylist()[0]
        self.assertEqual(row["rewards"], [0.5] * 4 + [1.0] * 4)
        self.assertEqual({**row, "rewards": group()["rewards"]}, group())
        self.assertEqual(source.to_pylist()[0], group())
        self.assertEqual(stats["input_conflicting_groups"], 1)
        self.assertEqual(stats["output_groups"], 1)

    def test_pools_repeated_contexts_not_different_tool_observations_or_text(self):
        one, two, other = group(), group(), group()
        two["rewards"][:4] = [0.0] * 4
        other["prompt"].append({"role": "tool", "content": "no matches"})
        table, _ = clean_split(pa.Table.from_pylist([one, two, other]), set())
        self.assertEqual([r["rewards"][0] for r in table.to_pylist()], [0.25, 0.25, 0.5])

    def test_keeps_text_and_parallel_call_order_distinct(self):
        row = group(alternate="inbox")
        for i, c in enumerate(row["completions"]):
            c[0]["tool_calls"].append(action(i + 8, "other")[0]["tool_calls"][0])
            if i >= 4:
                c[0]["tool_calls"].reverse()
            if i == 1:
                c[0]["content"] = "Checking now"
        table, _ = clean_split(pa.Table.from_pylist([row]), set())
        self.assertAlmostEqual(table.to_pylist()[0]["rewards"][0], 1 / 3)
        self.assertEqual(table.to_pylist()[0]["rewards"][1], 1.0)

    def test_excludes_single_action_and_post_mean_ties(self):
        tie = group("Other request")
        tie["rewards"] = [0.0, 1.0] * 4
        source = pa.Table.from_pylist([group(alternate="inbox"), tie, group("Keep")])
        table, stats = clean_split(source, set())
        self.assertEqual(len(table), 1)
        self.assertEqual(stats["excluded_single_action"], 1)
        self.assertEqual(stats["excluded_tied_rewards"], 1)

    def test_rejects_corrupt_examples(self):
        for change in ({"rewards": [1.0] * 7}, {"rewards": [float("nan")] * 8}, {"completions": []}, {"prompt": []}):
            with self.subTest(change=change), self.assertRaises(ValueError):
                clean_split(pa.Table.from_pylist([{**group(), **change}]), set())

    def test_reserves_first_user_across_stages_and_keeps_source_arrow_schema(self):
        with TemporaryDirectory() as tmp:
            dest = Path(tmp) / "grpo"
            overlap = group("Ｆind my mail!")
            overlap["prompt"].extend([{"role": "tool", "content": "0"}, {"role": "user", "content": "Retry"}])
            self.assertEqual(prompt_family(overlap), prompt_family(group("find   MY mail")))
            sources = {
                "first": {
                    "train": pa.Table.from_pylist([overlap, group("keep")]),
                    "test": pa.Table.from_pylist([group("hold")]),
                },
                "next": {
                    "train": pa.Table.from_pylist([group("keep")]),
                    "test": pa.Table.from_pylist([group("find my mail")]),
                },
            }
            report = export_stages(sources, {"first": "0" * 40, "next": "1" * 40}, dest)
            train = pq.read_table(dest / "first" / "train.parquet")
            self.assertEqual(train.to_pylist()[0]["prompt"][0]["content"], "keep")
            self.assertEqual(train.schema, sources["first"]["train"].schema)
            self.assertEqual(report["stages"]["first"]["train"]["excluded_held_out"], 1)
            self.assertEqual(load_holdout_prompts(dest), {"hold", "find my mail"})
            self.assertEqual(report, json.loads((dest / "manifest.json").read_text()))
            with self.assertRaises(FileExistsError):
                export_stages(sources, {"first": "0" * 40, "next": "1" * 40}, dest)
