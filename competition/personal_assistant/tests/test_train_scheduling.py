import hashlib
import json
import shlex
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import yaml

from competition.personal_assistant import train_scheduling as scheduling


class SchedulingTrainingTests(unittest.TestCase):
    def setUp(self):
        self.spec = json.loads(scheduling.EVIDENCE.read_text())

    def test_train_on_parents_evaluate_on_full_chain(self):
        spec = self.spec
        merge, train = scheduling.commands(spec)
        doc = yaml.safe_load((scheduling.EVIDENCE.parents[1] / "submission.yaml").read_text())
        self.assertEqual(doc["finetune"]["command"], "PYTHONPATH=. python3 -m competition.personal_assistant.train_scheduling")
        self.assertEqual(doc["finetune"]["recipe"], spec["recipe"])
        self.assertEqual(doc["result"]["seed"], spec["seed"])
        self.assertIn(f"--seed={spec['seed']}", train)
        self.assertIn("--push_to_hub=false", train)
        self.assertIn("--report_to=none", train)
        self.assertEqual(spec["stage"], 3)
        self.assertEqual(spec["eval_command"], doc["finetune"]["eval_command"])
        args = shlex.split(spec["eval_command"])
        self.assertEqual(args[args.index("--lora-id") + 1].split(","), spec["adapters"])
        self.assertEqual(merge[merge.index("--lora-id") + 1].split(","), spec["adapters"][:-1])
        self.assertEqual(merge[merge.index("--base-id") + 1], spec["model"])
        self.assertEqual(spec["dataset"], doc["finetune"]["dataset"] + "@" + doc["extra"]["scheduling_dataset_sha"])
        self.assertEqual(spec["split_sizes"], {"train": 1996, "validation": 200})
        pins = json.loads((scheduling.EVIDENCE.parent / "eval-inputs.json").read_text())
        self.assertEqual(pins["adapters"], spec["adapters"])
        self.assertEqual([pins["sha256"][f"{stage}/adapter_model.safetensors"] for stage in ("sft", "first", "original")], spec["adapter_sha256"])

    def test_duplicate_and_incomplete_chains_fail(self):
        for chain in (self.spec["adapters"][:2], self.spec["adapters"][:1] * 3):
            with self.assertRaises(ValueError):
                scheduling.commands({**self.spec, "adapters": chain})

    def test_check_both_files_at_one_revision(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            for name in ("train", "validation"):
                path = root / f"{name}.jsonl"
                path.write_text(name)
                self.spec[name + "_sha256"] = hashlib.sha256(path.read_bytes()).hexdigest()
            with patch.object(scheduling, "hf_hub_download", side_effect=lambda **kw: root / kw["filename"]) as download:
                paths = scheduling.training_files(self.spec)
                self.assertEqual(set(paths), {"train", "validation"})
                for call in download.call_args_list:
                    self.assertEqual(call.kwargs["repo_type"], "dataset")
                    self.assertEqual(call.kwargs["revision"], self.spec["dataset"].split("@")[1])
                (root / "validation.jsonl").write_text("changed")
                with self.assertRaisesRegex(ValueError, "validation"):
                    scheduling.training_files(self.spec)
