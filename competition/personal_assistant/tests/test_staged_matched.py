import json
import os
import sys
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml

from competition.personal_assistant import matched_runs
from competition.personal_assistant.replay_audit import HELD_OUT_FILES, PA_REVISION, RL_DATASET_REPO, digest


class StagedMatchedTests(unittest.TestCase):
    def setUp(self):
        temporary = tempfile.TemporaryDirectory()
        self.addCleanup(temporary.cleanup)
        self.root = Path(temporary.name).resolve()
        self.pins = self.root / "tracks"
        self.inputs = self.root / "sources"
        self.bench = self.inputs / "bench"
        self.bench.mkdir(parents=True)
        self.data = {}
        for split, filename in HELD_OUT_FILES:
            rows = [{"id": f"{filename}-{i}"} for i in range(90)]
            (self.bench / filename).write_text("".join(json.dumps(row) + "\n" for row in rows))
            self.data.update({(split, row["id"]): row for row in rows})
        for stage in ("sft", "first", "original"):
            directory = self.inputs / stage
            directory.mkdir()
            for name in ("adapter_config.json", "adapter_model.safetensors", "tokenizer.json"):
                (directory / name).write_text(stage + name)
        self.path = self.pins / "ft-hf/artifacts/eval-inputs.json"
        self.path.parent.mkdir(parents=True)
        pins = patch.object(matched_runs, "TRACKS", self.pins)
        pins.start()
        self.addCleanup(pins.stop)
        self.make_manifest()

    def make_manifest(self, include_first: bool = False):
        stages = ["sft", "first", "original"] if include_first else ["sft", "original"]
        revisions = {"sft": "a" * 40, "first": "b" * 40, "original": "c" * 40}
        adapters = [f"fixture/{stage}@{revisions[stage]}" for stage in stages]
        self.pin = {
            "model": "fixture/base",
            "base_revision": "d" * 40,
            "dataset": RL_DATASET_REPO,
            "dataset_revision": PA_REVISION,
            "adapters": adapters,
            "sha256": {
                f"{folder}/{p.name}": digest(p)
                for folder in ["bench", *stages]
                for p in (self.inputs / folder).iterdir()
            },
        }
        self.path.write_text(json.dumps(self.pin))
        extra = {
            "model": "fixture/base",
            "base_revision": self.pin["base_revision"],
            "sft_lora": "fixture/sft",
            "sft_lora_sha": revisions["sft"],
            "hf_grpo_sha": revisions["original"],
        }
        if include_first:
            extra.update(grpo_v7_lora="fixture/first", grpo_v7_lora_sha=revisions["first"])
        cmd = (
            f"PYTHONPATH=. python3 eval.py --model-id fixture/base --base-revision {self.pin['base_revision']} "
            f"--dataset-revision {PA_REVISION} --lora-id {','.join(adapters)} --out /tmp/results.json --fresh-run"
        )
        self.doc = {"track": "ft-hf", "extra": extra, "finetune": {"checkpoint": "fixture/original", "eval_command": cmd}}
        self.manifest = self.root / "submission.yaml"
        self.manifest.write_text(yaml.safe_dump(self.doc))

    def test_staged_cli_retains_controls_and_never_downloads_private_inputs(self):
        for include_first in (False, True):
            self.make_manifest(include_first)
            out = self.root / f"out-{include_first}"
            args = ["matched", "--manifest", str(self.manifest), "--out", str(out)]
            with (
                patch.dict(os.environ, HALO_PA_STAGED_INPUTS=str(self.inputs)),
                patch.object(sys, "argv", args),
                patch.object(matched_runs, "hf_hub_download", side_effect=AssertionError),
                patch.object(matched_runs, "load_suite", side_effect=AssertionError),
                patch("huggingface_hub.hf_hub_download", side_effect=AssertionError),
                patch.object(matched_runs.subprocess, "run") as run,
                patch.object(matched_runs, "read_comparison", return_value={}) as review,
            ):
                matched_runs.main()
            self.assertEqual(run.call_count, 2)
            _, commands, cases, repeats = review.call_args.args
            self.assertEqual(repeats, 3)
            self.assertEqual(cases, self.data)
            expected = matched_runs.comparison_args(self.doc, self.bench, repeats)
            stages = ["sft", "first", "original"] if include_first else ["sft", "original"]
            expected["final"][-1] = ",".join(str(self.inputs / stage) for stage in stages)
            self.assertEqual(commands, expected)
            evidence = json.loads((out / "comparison.json").read_text())
            self.assertEqual(evidence["staged_inputs"]["adapters"], self.pin["adapters"])
            self.assertEqual(evidence["staged_inputs"]["pin_sha256"], digest(self.path))
            self.assertEqual(evidence["dataset_sha256"], {f: digest(self.bench / f) for _, f in HELD_OUT_FILES})

    def test_staged_pins_require_exact_declared_stack_base_and_data(self):
        for change in (
            {"adapters": self.pin["adapters"][::-1]},
            {"dataset_revision": "e" * 40},
            {"base_revision": "f" * 40},
            {"dataset": "fixture/alternate"},
        ):
            self.path.write_text(json.dumps({**self.pin, **change}))
            with self.assertRaisesRegex(ValueError, "pinned inputs"):
                matched_runs.staged_comparison(self.doc, self.inputs, 3)
        self.path.write_text(json.dumps(self.pin))
        self.doc["extra"]["sft_lora_sha"] = "1" * 40
        with self.assertRaisesRegex(ValueError, "pinned inputs"):
            matched_runs.staged_comparison(self.doc, self.inputs, 3)

    def test_changed_missing_extra_and_linked_files_are_rejected(self):
        path = self.inputs / "sft/tokenizer.json"
        source = self.root / "tokenizer.json"
        path.rename(source)
        with self.assertRaisesRegex(ValueError, "missing"):
            matched_runs.staged_comparison(self.doc, self.inputs, 3)
        path.symlink_to(source)
        with self.assertRaisesRegex(ValueError, "Unexpected"):
            matched_runs.staged_comparison(self.doc, self.inputs, 3)
        path.unlink()
        source.rename(path)
        extra = self.inputs / "original/chat_template.jinja"
        extra.write_text("unverified")
        with self.assertRaisesRegex(ValueError, "Unexpected"):
            matched_runs.staged_comparison(self.doc, self.inputs, 3)
        extra.unlink()
        (self.bench / HELD_OUT_FILES[0][1]).write_text("{}\n")
        with self.assertRaisesRegex(ValueError, "SHA-256"):
            matched_runs.staged_comparison(self.doc, self.inputs, 3)

    def test_even_matching_digests_do_not_allow_duplicate_cases(self):
        path = self.bench / HELD_OUT_FILES[0][1]
        path.write_text('{"id": "same"}\n' * 90)
        self.make_manifest()
        with self.assertRaisesRegex(ValueError, "720 distinct"):
            matched_runs.staged_comparison(self.doc, self.inputs, 3)
