import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from competition.personal_assistant.audit_holdout import select
from competition.personal_assistant.eval_standalone import _prepare_local_model_dir
from competition.personal_assistant.hf_eval_all import pa_run_labels, parse_args
from competition.personal_assistant.replication import check_package, prompt_summary, reconcile, verified_count
from competition.personal_assistant.supervised_replay import eligible, sample


class ReplicationTests(unittest.TestCase):
    def test_pa_repetitions_use_disjoint_reports_and_pinned_bases(self):
        args = ["--model-id", "sample/model", "--run-prefix", "side", "--base-revision", "a" * 40]
        self.assertEqual(pa_run_labels("side", parse_args(args).pa_repeats), ["pa720-side"])
        parsed = parse_args([*args, "--run-pa720", "--pa-repeats", "3"])
        self.assertEqual(parsed.base_revision, "a" * 40)
        self.assertEqual(
            pa_run_labels(parsed.run_prefix, parsed.pa_repeats), ["pa720-side-r1", "pa720-side-r2", "pa720-side-r3"]
        )
        for extra in (["--pa-repeats", "0"], ["--pa-repeats", "2"], ["--base-revision", "main"]):
            with patch("sys.stderr"), self.assertRaises(SystemExit):
                parse_args([*args, *extra])

    def test_base_only_and_adapted_downloads_use_same_revision(self):
        with (
            tempfile.TemporaryDirectory() as folder,
            patch("huggingface_hub.snapshot_download") as download,
            patch("competition.personal_assistant.eval_standalone.merge_lora_repos_in_place"),
        ):
            for chain in ([], ["stage"]):
                _prepare_local_model_dir(
                    model_id="example/model",
                    lora_ids=chain,
                    work_dir=Path(folder),
                    hf_token=None,
                    base_revision="a" * 40,
                )
                self.assertEqual(download.call_args.kwargs["revision"], "a" * 40)
            self.assertEqual(download.call_count, 2)

    def test_challenge_excludes_existing_and_near_duplicate_requests_across_surfaces(self):
        prior = {"find all the most recent action items for this project today"}
        cases = [
            {
                "id": "one",
                "surface": "chat",
                "prompt": "Find all the most recent action items for this project tomorrow",
            },
            {"id": "two", "surface": "chat", "prompt": "add a reminder"},
            {"id": "three", "surface": "mail-composer", "prompt": "ADD A Reminder."},
            {"id": "four", "surface": "mail-composer", "prompt": "reply to the invitation"},
        ]
        self.assertEqual(select(cases, prior, {"chat": 1, "mail-composer": 1}), [cases[1], cases[3]])
        with self.assertRaises(ValueError):
            select(cases, prior, {"chat": 2, "mail-composer": 1})

    def test_no_unverified_or_quarantined_replay_examples(self):
        rows = [
            {"id": i, "source_kind": "pa_trajectory", "surface": "chat" if i % 2 else "mail-composer"}
            for i in range(4)
        ]
        decisions = {
            i: {"source": "train", "quarantine": [], "review_only": i == 2, "reconstructed": i != 3} for i in range(4)
        }
        self.assertCountEqual(sample(rows, decisions, 42), rows[:2])
        broad = [*rows, {"id": 4, "source_kind": "general_replay", "surface": "chat"}]
        self.assertEqual(eligible(broad, {**decisions, 4: decisions[0]}, "train", assistant_only=True), rows[:2])
        for key, value in (("source", "validation"), ("quarantine", ["action"])):
            with self.assertRaises(ValueError):
                sample(rows, {**decisions, 0: {**decisions[0], key: value}}, 42)

    def test_equal_prompt_weighting_keeps_different_worlds(self):
        cases = {i: {"prompt": "repeat" if i < 2 else "other", "world": {"n": i}} for i in range(3)}
        checked = {i: {"original": True, "audited": i < 2} for i in range(3)}
        result = prompt_summary(cases, checked)
        self.assertEqual(result["distinct_prompts"], 2)
        self.assertEqual(result["distinct_prompt_world_pairs"], 3)
        self.assertEqual(result["audited_equal_prompt_rate"], 0.5)

    def test_corrupt_totals_and_incomplete_splits_fail(self):
        for count in (True, -1, 1.0, 2):
            with self.assertRaises(ValueError):
                verified_count({"correct": count, "total": 1}, "correct", "total", 1)
        cases = {("a", "0"): {"bucket": "b", "surface": "chat"}}
        checked = {("a", "0"): {"original": True, "api_error": False}}
        yes = {"total": 1, "passed": 1}
        stats = {"overall": yes, "by_surface": {"chat": yes}, "by_split": {"a": yes}, "by_bucket": {"b": yes}}
        report = {"completed_episodes": 1, "api_errors": 0, "aborted_for_budget": False, "pa": stats}
        reconcile(report, checked, cases)
        for key, value in (("completed_episodes", 0), ("aborted_for_budget", True), ("api_errors", 1)):
            with self.assertRaises(ValueError):
                reconcile({**report, key: value}, checked, cases)
        stats["by_bucket"] = {"b": {"total": 1, "passed": 0}}
        with self.assertRaises(ValueError):
            reconcile(report, checked, cases)

    def test_packaging_matches_every_merged_adapter_in_order(self):
        sidecars = ["tokenizer.json", "tokenizer_config.json", "chat_template.jinja"]
        ids = ["/merged/stage", "/merged/final"]
        merged = [{"lora_id": key, "merged_lora_tensors": 16, "copied_sidecars": sidecars.copy()} for key in ids]
        report = {"lora_ids": ids, "lora_merge": merged}
        hashes = {
            f"{Path(uid).name}/{name}": "b" * 64
            for uid in ids
            for name in ["adapter_config.json", "adapter_model.safetensors", *sidecars]
        }
        self.assertEqual(len(check_package(report, hashes, complete=True)), 2)
        with self.assertRaises(ValueError):
            check_package({**report, "lora_merge": merged[::-1]}, hashes, complete=True)
        merged[1]["copied_sidecars"].remove("chat_template.jinja")
        with self.assertRaises(ValueError):
            check_package(report, hashes, complete=False)
        del hashes["final/chat_template.jinja"]
        with self.assertRaises(ValueError):
            check_package(report, hashes, complete=True)
        self.assertEqual(len(check_package(report, hashes, complete=False)), 2)
