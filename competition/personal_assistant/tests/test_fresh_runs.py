import json
import sys
import tempfile
import unittest
from contextlib import redirect_stderr, redirect_stdout
from io import StringIO
from pathlib import Path
from unittest.mock import patch

import yaml

from competition.personal_assistant import eval_standalone, matched_runs
from competition.personal_assistant.replay_audit import PA_REVISION


class FreshRunTests(unittest.TestCase):
    def setUp(self):
        self.folder = tempfile.TemporaryDirectory()
        self.addCleanup(self.folder.cleanup)
        self.root = Path(self.folder.name).resolve()
        self.work = self.root / "work"
        self.cli = [
            "--model-id",
            "fixture/base",
            "--dataset-revision",
            PA_REVISION,
            "--backend",
            "vllm",
            "--work-dir",
            str(self.work),
            "--episodes-jsonl",
            str(self.root / "episodes.jsonl"),
            "--out",
            str(self.root / "summary.json"),
        ]

    def test_repeat_keeps_transcripts_logs_and_pinned_inputs_and_releases_only_scratch(self):
        prior = self.root / "episodes.jsonl"
        prior.write_text("previous run")
        cases = [{"id": "example"}]
        work_dirs = []

        def prepare(**kwargs):
            scratch = kwargs["work_dir"]
            work_dirs.append(scratch)
            (scratch / "weights").touch()
            return str(scratch / "weights"), "base"

        def evaluate(data, **kwargs):
            self.assertEqual(data, cases)
            with kwargs["episodes_jsonl"].open("x") as output:
                output.write("trace")
            return {"score": 1}

        errors = StringIO()
        with (
            patch.object(eval_standalone, "resolve_evaluation_episodes", return_value=cases) as loader,
            patch.object(eval_standalone, "_prepare_local_model_dir", side_effect=prepare),
            patch.object(eval_standalone, "wait_for_vllm_health"),
            patch.object(eval_standalone, "evaluate_episodes", side_effect=evaluate),
            patch.object(eval_standalone.subprocess, "Popen") as launch,
            redirect_stdout(StringIO()),
            redirect_stderr(errors),
        ):
            for seed in [None, 0, 1234]:
                flags = [] if seed is None else ["--inference-seed", str(seed)]
                with patch.object(sys, "argv", ["eval", *self.cli, "--fresh-run", *flags]):
                    eval_standalone.main()
                self.assertEqual(loader.call_args.kwargs["dataset_revision"], PA_REVISION)
                self.assertIsNone(loader.call_args.kwargs["seeds"])
                command = launch.call_args.args[0]
                if seed is None:
                    self.assertNotIn("--seed", command)
                else:
                    self.assertEqual(command[command.index("--seed") + 1], str(seed))
        runs = list(self.root.glob("halo-eval-*"))
        self.assertEqual(len(runs), 3)
        self.assertEqual(len(set(work_dirs)), 3)
        self.assertFalse(any(p.exists() for p in work_dirs))
        self.assertEqual(prior.read_text(), "previous run")
        self.assertEqual(
            {json.loads((run / "summary.json").read_text()).get("inference_seed") for run in runs},
            {None, 0, 1234},
        )
        for run in runs:
            self.assertIn(str(run), errors.getvalue())
            self.assertEqual((run / "episodes.jsonl").read_text(), "trace")
            self.assertTrue((run / "logs/vllm-standalone-eval.log").is_file())

    def test_failure_preserves_diagnostics_and_releases_scratch(self):
        with (
            patch.object(sys, "argv", ["eval", *self.cli, "--fresh-run"]),
            patch.object(eval_standalone, "resolve_evaluation_episodes", return_value=[]),
            patch.object(eval_standalone, "_prepare_local_model_dir", return_value=("fixture/base", "base")),
            patch.object(eval_standalone.subprocess, "Popen"),
            patch.object(eval_standalone, "wait_for_vllm_health", side_effect=TimeoutError()),
            redirect_stderr(StringIO()),
            self.assertRaises(TimeoutError),
        ):
            eval_standalone.main()
        self.assertEqual(list(self.work.iterdir()), [])
        self.assertEqual(len(list(self.root.glob("halo-eval-*/logs/*.log"))), 1)
        self.assertFalse(list(self.root.glob("halo-eval-*/summary.json")))

    def test_bad_paths_and_unsupported_seeds_fail_before_loading_data(self):
        for options in (
            ["--out", str(self.root / "episodes.jsonl")],
            ["--out", str(self.root / "other/summary.json")],
            ["--run-label", "../escape"],
            ["--seed", "42"],
            ["--seeds", "1,2,3"],
            ["--inference-seed", "42", "--backend", "transformers"],
            ["--inference-seed", "42", "--base-url", "http://localhost"],
            ["--inference-seed", "-1"],
        ):
            with (
                self.subTest(options=options),
                patch.object(sys, "argv", ["eval", *self.cli, "--fresh-run", *options]),
                patch.object(eval_standalone, "resolve_evaluation_episodes") as loader,
                redirect_stderr(StringIO()),
                self.assertRaises(ValueError),
            ):
                eval_standalone.main()
            loader.assert_not_called()

    def test_matched_repeats_allocate_new_outputs_without_relaxing_legacy_guard(self):
        command = (
            f"PYTHONPATH=. python3 eval.py --model-id fixture/base --base-revision {'a' * 40} "
            f"--dataset-revision {PA_REVISION} --lora-id fixture/adapter@{'b' * 40} --out /tmp/eval.json --fresh-run"
        )
        spec = {
            "extra": {"model": "fixture/base", "base_revision": "a" * 40},
            "finetune": {"eval_command": command},
        }
        manifest = self.root / "manifest.yaml"
        manifest.write_text(yaml.safe_dump(spec))
        out = self.root / "results"
        out.mkdir()
        argv = ["matched", "--manifest", str(manifest), "--out", str(out)]
        with patch.object(sys, "argv", argv), self.assertRaises(FileExistsError):
            matched_runs.main()
        with (
            patch.object(sys, "argv", [*argv, "--fresh-run"]),
            patch.object(matched_runs, "hf_hub_download", return_value=str(manifest)),
            patch.object(matched_runs, "load_suite", return_value={}),
            patch.object(matched_runs, "read_comparison", return_value={}),
            patch.object(matched_runs.subprocess, "run") as measure,
            redirect_stderr(StringIO()),
        ):
            matched_runs.main()
            matched_runs.main()
        roots = {p.parent for p in out.glob("halo-eval-*/comparison.json")}
        self.assertEqual(len(roots), 2)
        self.assertEqual(len(measure.call_args_list), 4)
        paths = set()
        for invocation in measure.call_args_list:
            cmd = invocation.args[0]
            self.assertEqual(cmd[cmd.index("--pa-repeats") + 1], "3")
            paths.add(Path(cmd[cmd.index("--out-dir") + 1]))
        self.assertEqual(paths, {p / side for p in roots for side in ("stock", "final")})
        for flag in ("--seed 1", "--seeds 1,2", "--inference-seed 42"):
            spec["finetune"]["eval_command"] = command + " " + flag
            with self.assertRaisesRegex(ValueError, "Matched repeats"):
                matched_runs.comparison_args(spec, self.root, 3)
