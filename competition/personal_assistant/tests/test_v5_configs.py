#!/usr/bin/env python3
"""Validation tests for Stage-2 v5 SFT and Online Env-GRPO YAML configurations."""

from __future__ import annotations

from pathlib import Path
import unittest

import yaml

CONFIGS_DIR = Path(__file__).resolve().parents[2] / "configs"

LOCKED_WAVE12_REPOS = frozenset(
    {
        "bberenberg/qwen35-4b-pa-sft-v2-lora",
        "bberenberg/qwen35-4b-pa-grpo-v2-lora",
        "bberenberg/ministral3-14b-pa-sft-v1-lora",
        "bberenberg/ministral3-14b-pa-grpo-v1-lora",
        "bberenberg/gemma4-26b-a4b-pa-sft-v2-lora",
        "bberenberg/gemma4-26b-a4b-pa-grpo-v2-lora",
        "bberenberg/nemotron35-lightning-pa-sft-v1-lora",
        "bberenberg/nemotron35-lightning-pa-grpo-v1-lora",
    }
)

SFT_V5_FILES = (
    "qwen3.5-4b-pa-sft-v5-lora.yaml",
    "ministral3-14b-pa-sft-v5-lora.yaml",
    "gemma4-26b-a4b-pa-sft-v5-lora.yaml",
    "nemotron-3.5-lightning-pa-sft-v5-lora.yaml",
)

ENV_GRPO_V5_FILES = (
    "qwen3.5-4b-pa-env-grpo-v5-lora.yaml",
    "ministral3-14b-pa-env-grpo-v5-lora.yaml",
)

OFFLINE_GRPO_V5_FILES = (
    "qwen3.5-4b-pa-offline-grpo-v5-lora.yaml",
    "ministral3-14b-pa-offline-grpo-v5-lora.yaml",
    "gemma4-26b-a4b-pa-offline-grpo-v5-lora.yaml",
    "nemotron-3.5-lightning-pa-offline-grpo-v5-lora.yaml",
)


class V5ConfigTests(unittest.TestCase):
    def _load(self, name: str) -> dict:
        path = CONFIGS_DIR / name
        self.assertTrue(path.is_file(), f"Missing config {path}")
        data = yaml.safe_load(path.read_text(encoding="utf-8"))
        self.assertIsInstance(data, dict)
        return data

    def test_sft_v5_configs_and_family_guards(self) -> None:
        hub_ids: list[str] = []
        loaded: dict[str, dict] = {}
        for fname in SFT_V5_FILES:
            cfg = self._load(fname)
            loaded[fname] = cfg
            self.assertEqual(cfg["dataset"], ["bberenberg/personal-assistant-sft-v5"])
            self.assertEqual(cfg["num_train_epochs"], 2.0)
            self.assertIs(cfg["hub_private_repo"], True)
            self.assertIs(cfg["push_to_hub"], True)
            hid = cfg["hub_model_id"]
            self.assertNotIn(hid, LOCKED_WAVE12_REPOS)
            hub_ids.append(hid)

        self.assertEqual(len(set(hub_ids)), len(SFT_V5_FILES))

        # Family-specific architecture and kernel guards
        self.assertIs(loaded["qwen3.5-4b-pa-sft-v5-lora.yaml"]["text_only_model"], True)
        self.assertIs(loaded["ministral3-14b-pa-sft-v5-lora.yaml"]["use_liger_kernel"], False)

        gemma = loaded["gemma4-26b-a4b-pa-sft-v5-lora.yaml"]
        self.assertEqual(gemma["moe_balancing"], "none")
        self.assertEqual(gemma["attn_implementation"], "sdpa")

        nemotron = loaded["nemotron-3.5-lightning-pa-sft-v5-lora.yaml"]
        self.assertEqual(nemotron["moe_balancing"], "bias_update")
        self.assertIs(nemotron["gradient_checkpointing_kwargs"]["use_reentrant"], True)

    def test_env_grpo_v5_configs_and_whitecircle_limits(self) -> None:
        hub_ids: list[str] = []
        loaded: dict[str, dict] = {}
        for fname in ENV_GRPO_V5_FILES:
            cfg = self._load(fname)
            loaded[fname] = cfg
            self.assertEqual(cfg["dataset"], ["bberenberg/personal-assistant-env-rl-v2"])
            self.assertEqual(cfg["rollout_actor_budget"], 3)
            self.assertIs(cfg["hub_private_repo"], True)
            self.assertIs(cfg["push_to_hub"], True)
            hid = cfg["hub_model_id"]
            self.assertNotIn(hid, LOCKED_WAVE12_REPOS)
            hub_ids.append(hid)

            wc_terms = [r for r in cfg["rewards"] if r.get("source") == "whitecircle"]
            self.assertGreaterEqual(len(wc_terms), 1)
            for term in wc_terms:
                self.assertEqual(term["max_concurrency"], 1)

        self.assertEqual(len(set(hub_ids)), len(ENV_GRPO_V5_FILES))
        self.assertIs(loaded["ministral3-14b-pa-env-grpo-v5-lora.yaml"]["use_liger_kernel"], False)

    def test_offline_grpo_v5_configs_and_guards(self) -> None:
        hub_ids: list[str] = []
        loaded: dict[str, dict] = {}
        for fname in OFFLINE_GRPO_V5_FILES:
            cfg = self._load(fname)
            loaded[fname] = cfg
            self.assertEqual(cfg["model_name_or_path"], "/tmp/sft-merged")
            self.assertEqual(cfg["attn_implementation"], "sdpa")
            self.assertEqual(cfg["kl_beta"], 0.04)
            self.assertIs(cfg["hub_private_repo"], True)
            self.assertIs(cfg["push_to_hub"], True)
            self.assertIs(cfg["save_only_model"], True)
            self.assertIsInstance(cfg["dataset"], list)
            self.assertEqual(len(cfg["dataset"]), 1)
            self.assertTrue(cfg["dataset"][0].endswith("-v5"))
            hid = cfg["hub_model_id"]
            self.assertNotIn(hid, LOCKED_WAVE12_REPOS)
            hub_ids.append(hid)

        self.assertEqual(len(set(hub_ids)), len(OFFLINE_GRPO_V5_FILES))
        self.assertIs(loaded["qwen3.5-4b-pa-offline-grpo-v5-lora.yaml"]["text_only_model"], True)
        self.assertIs(loaded["ministral3-14b-pa-offline-grpo-v5-lora.yaml"]["use_liger_kernel"], False)

        gemma = loaded["gemma4-26b-a4b-pa-offline-grpo-v5-lora.yaml"]
        self.assertEqual(gemma["moe_balancing"], "none")
        self.assertEqual(gemma["expert_parallel_size"], 1)
        self.assertEqual(gemma["pad_token"], "<pad>")

        nemotron = loaded["nemotron-3.5-lightning-pa-offline-grpo-v5-lora.yaml"]
        self.assertEqual(nemotron["moe_balancing"], "none")
        self.assertEqual(nemotron["expert_parallel_size"], 1)
        self.assertEqual(nemotron["pad_token"], "<unk>")
        self.assertIs(nemotron["gradient_checkpointing_kwargs"]["use_reentrant"], True)


if __name__ == "__main__":
    unittest.main()
