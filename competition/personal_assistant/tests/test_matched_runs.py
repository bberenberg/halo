import tempfile
import unittest
from pathlib import Path

from competition.personal_assistant.matched_runs import check_run, comparison_args, outcome, read_comparison, stability
from competition.personal_assistant.replay_audit import HELD_OUT_FILES, PA_REVISION


class MatchedTests(unittest.TestCase):
    def test_diagnostics_preserve_each_type_of_outcome(self):
        row = {"original": False, "audited": False, "incomplete": False, "api_error": False}
        results = [outcome(row)]
        for changes in (
            {"original": True},
            {"original": True, "audited": True},
            {"incomplete": True},
            {"incomplete": True, "api_error": True},
        ):
            results.append(outcome({**row, **changes}))
        self.assertEqual("".join(results), "FRPTE")

    def test_new_outputs_require_fresh_measurements(self):
        run = {
            "base_model_id": "base",
            "base_revision": "a" * 40,
            "profile": "p",
            "enable_thinking": False,
            "resumed_episodes": 0,
            "attempted_new_episodes": 2,
            "target_episodes": 2,
            "dataset_files": [list(pair) for pair in HELD_OUT_FILES],
        }
        check_run(run, "base", "a" * 40, "p", [], 2)
        for bad in (
            {"base_revision": "b" * 40},
            {"profile": "other"},
            {"lora_ids": ["other"]},
            {"dataset_files": []},
            {"resumed_episodes": 1},
            {"attempted_new_episodes": 1},
            {"enable_thinking": True},
        ):
            with self.assertRaises(ValueError):
                check_run({**run, **bad}, "base", "a" * 40, "p", [], 2)

    def test_stability_uses_cases_instead_of_run_totals(self):
        runs = [
            {i: {"audited": v} for i, v in enumerate(values)}
            for values in ((True, True, False, False), (True, False, True, False), (True, False, True, False))
        ]
        self.assertEqual(stability(runs), {"passed_every_time": 1, "failed_every_time": 1, "changed": 2})
        for invalid in ([], [{}], [runs[0], {1: {"audited": False}}]):
            with self.assertRaises(ValueError):
                stability(invalid)

    def test_pinned_commands_and_stage_order(self):
        command = f"PYTHONPATH=. python3 eval.py --model-id example/model --base-revision {'a' * 40} --dataset-revision {PA_REVISION} --lora-id eval/stage@{'b' * 40} --out /tmp/metric"
        manifest = {
            "extra": {"model": "example/model", "base_revision": "a" * 40},
            "finetune": {"eval_command": command},
        }
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            sides = comparison_args(manifest, root, 3, root)
            self.assertNotIn("--lora-id", sides["stock"])
            self.assertEqual(sides["mail"][-1], sides["final"][-1] + "," + str(root.resolve()))
            self.assertEqual(sides["stock"][sides["stock"].index("--pa-repeats") + 1], "3")
            sides["mail"][-1] = "wrong,adapter"
            with self.assertRaisesRegex(ValueError, "extend"):
                read_comparison(root, sides, {}, 3)
            manifest["extra"]["base_revision"] = "c" * 40
            with self.assertRaises(ValueError):
                comparison_args(manifest, root, 3)
