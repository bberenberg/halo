#!/usr/bin/env python3
"""Unit tests for Offline GRPO contrast-quality filtering, sft-v6 merging, and v6 config guards."""

from __future__ import annotations

import json
from pathlib import Path
import unittest

import yaml

from competition.personal_assistant.build_sft_dataset import UNIFORM_SFT_KEYS
from competition.personal_assistant.build_sft_v6 import merge_sft_datasets
from competition.personal_assistant.grpo_rollout_core import filter_groups_by_contrast_quality
from competition.personal_assistant.schemas import CHAT_TOOLS
from competition.personal_assistant.tests.test_v5_configs import (
    CONFIGS_DIR,
    LOCKED_WAVE12_REPOS,
    OFFLINE_GRPO_V5_FILES,
    SFT_V5_FILES,
)


def _make_group(bucket: str, *, signal: bool, group_id: int) -> dict:
    if signal:
        eps = [
            {"passed": True, "det_obj": 1.0, "forb_pen": 0.0, "hyg_pen": 0.0, "wc_bonus": 0.6},
            {"passed": False, "det_obj": 0.0, "forb_pen": 0.0, "hyg_pen": 0.0, "wc_bonus": 0.6},
        ]
    else:
        eps = [
            {"passed": True, "det_obj": 1.0, "forb_pen": 0.0, "hyg_pen": 0.0, "wc_bonus": 0.6, "eff_bonus": 0.35},
            {"passed": True, "det_obj": 1.0, "forb_pen": 0.0, "hyg_pen": 0.0, "wc_bonus": 0.6, "eff_bonus": 0.15},
        ]
    return {"bucket": bucket, "eps": eps, "gid": group_id}


def _make_sft_row(
    *,
    row_id: str,
    prompt: str,
    teacher_model: str = "zai-org/GLM-5.4",
    source_kind: str = "pa_trajectory",
    bucket: str = "calendar-reads",
    surface: str = "chat",
    reply: str = "Verified schedule output.",
) -> dict:
    return {
        "id": row_id,
        "source_kind": source_kind,
        "bucket": bucket,
        "edge_case": "default",
        "surface": surface,
        "register": "natural",
        "teacher_model": teacher_model,
        "messages": [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": prompt},
            {"role": "assistant", "content": reply},
        ],
        "tools": json.dumps(CHAT_TOOLS[:1]),
    }


class V6PipelineTests(unittest.TestCase):
    def test_filter_groups_by_contrast_quality_caps_pure_eff_at_20_percent(self) -> None:
        signal_groups = [_make_group("cross-domain", signal=True, group_id=i) for i in range(80)]
        pure_eff_groups = [
            _make_group(f"bkt-{i % 4}", signal=False, group_id=100 + i)
            for i in range(120)
        ]
        all_groups = signal_groups + pure_eff_groups

        kept, stats = filter_groups_by_contrast_quality(
            all_groups, max_pure_eff_fraction=0.20, min_total_groups=60, rng_seed=202612
        )
        self.assertEqual(stats["signal_groups"], 80)
        self.assertEqual(stats["pure_eff_total"], 120)
        self.assertEqual(stats["pure_eff_kept"], 20)
        self.assertEqual(stats["pure_eff_dropped"], 100)
        self.assertEqual(len(kept), 100)

        kept_signal_ids = {g["gid"] for g in kept if g["gid"] < 100}
        self.assertEqual(kept_signal_ids, set(range(80)))
        eff_buckets = {g["bucket"] for g in kept if g["gid"] >= 100}
        self.assertEqual(eff_buckets, {"bkt-0", "bkt-1", "bkt-2", "bkt-3"})

        kept_b, _ = filter_groups_by_contrast_quality(
            all_groups, max_pure_eff_fraction=0.20, min_total_groups=60, rng_seed=202612
        )
        self.assertEqual([g["gid"] for g in kept], [g["gid"] for g in kept_b])

    def test_filter_groups_floor_guard_and_passthrough(self) -> None:
        sparse_signal = [_make_group("adversarial", signal=True, group_id=i) for i in range(10)]
        lots_eff = [_make_group(f"bkt-{i % 3}", signal=False, group_id=100 + i) for i in range(90)]
        groups = sparse_signal + lots_eff

        kept, stats = filter_groups_by_contrast_quality(
            groups, max_pure_eff_fraction=0.20, min_total_groups=60, rng_seed=202612
        )
        self.assertEqual(len(kept), 60)
        self.assertEqual(stats["signal_groups"], 10)
        self.assertEqual(stats["pure_eff_kept"], 50)
        self.assertEqual(stats["pure_eff_dropped"], 40)

        kept_all, stats_all = filter_groups_by_contrast_quality(groups, max_pure_eff_fraction=1.0)
        self.assertEqual(len(kept_all), len(groups))
        self.assertEqual(stats_all["pure_eff_kept"], len(lots_eff))
        self.assertEqual(stats_all["pure_eff_dropped"], 0)

    def test_merge_sft_datasets_dedup_decontam_and_teacher_guards(self) -> None:
        v5_tr = [
            _make_sft_row(
                row_id="v5-shared",
                prompt="Check my calendar schedule for next Monday morning meetings.",
                teacher_model="zai-org/GLM-5.4",
                reply="Preferred v5 answer.",
            ),
            _make_sft_row(
                row_id="v5-unique",
                prompt="Summarize any overdue tasks on Project Horizon before Friday.",
                teacher_model="DeepSeek-V4-Pro-0813",
            ),
            _make_sft_row(
                row_id="v5-leaky",
                prompt="Please inspect the Orbit Telemetry partner invoice amount for April 2027 in detail.",
                teacher_model="mistral-large-4",
            ),
        ]
        v5_va = [
            _make_sft_row(
                row_id="v5-val-pref",
                prompt="Cross split unique prompt that belongs to v5 validation split cleanly.",
                teacher_model="Amazon-FMR/Ergo",
            ),
        ]
        v3_tr = [
            _make_sft_row(
                row_id="v3-dup-prompt",
                prompt="check my calendar schedule for next monday morning meetings!",
                teacher_model="muse-ember-1.0",
                reply="Older v3 answer.",
            ),
            _make_sft_row(
                row_id="v3-cross-split-dup",
                prompt="Cross split unique prompt that belongs to v5 validation split cleanly.",
                teacher_model="muse-spark-1.3",
            ),
            _make_sft_row(
                row_id="v3-unique",
                prompt="Draft an agenda note for the quarterly systems reliability sync.",
                teacher_model="Qwen/Qwen3.8-27B",
            ),
        ]
        v3_va = [
            _make_sft_row(
                row_id="v3-val",
                prompt="Check whether my Friday afternoon conflicts with dentist appointment.",
                teacher_model="deepseek-ai/DeepSeek-V4.1-Flash",
            ),
        ]
        held = [{"id": "held-1", "prompt": "Please inspect the Orbit Telemetry partner invoice amount for April 2027 in detail."}]
        merged = merge_sft_datasets(v5_tr, v5_va, v3_tr, v3_va, held_out_episodes=held, ood_episodes=[])

        train_ids = {r["id"] for r in merged["train"]}
        val_ids = {r["id"] for r in merged["validation"]}
        self.assertIn("v5-shared", train_ids)
        self.assertNotIn("v3-dup-prompt", train_ids | val_ids)
        self.assertIn("v5-val-pref", val_ids)
        self.assertNotIn("v3-cross-split-dup", train_ids | val_ids)
        self.assertNotIn("v5-leaky", train_ids | val_ids)
        self.assertIn("v3-unique", train_ids)
        self.assertIn("v3-val", val_ids)
        self.assertEqual(merged["manifest"]["decontam_dropped"], 1)
        for row in merged["train"] + merged["validation"]:
            self.assertEqual(tuple(row.keys()), UNIFORM_SFT_KEYS)

        bad_row = _make_sft_row(
            row_id="bad-teacher",
            prompt="Completely normal user question here.",
            teacher_model="claude-4-sonnet",
        )
        with self.assertRaises(ValueError):
            merge_sft_datasets([bad_row], [], [], [])

    def test_all_v6_configs_and_guards(self) -> None:
        sft_v6_files = (
            "qwen3.5-4b-pa-sft-v6-lora.yaml",
            "ministral3-14b-pa-sft-v6-lora.yaml",
            "gemma4-26b-a4b-pa-sft-v6-lora.yaml",
            "nemotron-3.5-lightning-pa-sft-v6-lora.yaml",
        )
        v5_hubs = {
            yaml.safe_load((CONFIGS_DIR / f).read_text(encoding="utf-8"))["hub_model_id"]
            for f in SFT_V5_FILES + OFFLINE_GRPO_V5_FILES
        }
        v6_hubs: list[str] = []
        loaded_sft: dict[str, dict] = {}
        for fname in sft_v6_files:
            path = CONFIGS_DIR / fname
            self.assertTrue(path.is_file(), f"Missing {path}")
            cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
            loaded_sft[fname] = cfg
            self.assertEqual(cfg["dataset"], ["bberenberg/personal-assistant-sft-v6"])
            self.assertEqual(cfg["num_train_epochs"], 1.5)
            self.assertEqual(cfg["warmup_steps"], 20)
            self.assertIs(cfg["hub_private_repo"], True)
            self.assertIs(cfg["push_to_hub"], True)
            self.assertIs(cfg["train_on_completions_only"], True)
            hid = cfg["hub_model_id"]
            self.assertNotIn(hid, LOCKED_WAVE12_REPOS)
            self.assertNotIn(hid, v5_hubs)
            v6_hubs.append(hid)

        self.assertIs(loaded_sft["qwen3.5-4b-pa-sft-v6-lora.yaml"]["text_only_model"], True)
        self.assertEqual(loaded_sft["qwen3.5-4b-pa-sft-v6-lora.yaml"]["attn_implementation"], "flash_attention_2")

        mistral = loaded_sft["ministral3-14b-pa-sft-v6-lora.yaml"]
        self.assertIs(mistral["use_liger_kernel"], False)
        self.assertEqual(mistral["attn_implementation"], "flash_attention_2")

        gemma = loaded_sft["gemma4-26b-a4b-pa-sft-v6-lora.yaml"]
        self.assertEqual(gemma["moe_balancing"], "none")
        self.assertEqual(gemma["attn_implementation"], "sdpa")
        self.assertEqual(gemma["expert_parallel_size"], 1)
        self.assertEqual(gemma["pad_token"], "<pad>")

        nemotron = loaded_sft["nemotron-3.5-lightning-pa-sft-v6-lora.yaml"]
        self.assertEqual(nemotron["moe_balancing"], "bias_update")
        self.assertEqual(nemotron["expert_parallel_size"], 1)
        self.assertEqual(nemotron["attn_implementation"], "sdpa")
        self.assertEqual(nemotron["pad_token"], "<unk>")
        self.assertIs(nemotron["gradient_checkpointing_kwargs"]["use_reentrant"], True)

        grpo_v6_specs = {
            "qwen3.5-4b-pa-offline-grpo-v6-lora.yaml": (
                "bberenberg/personal-assistant-offline-grpo-qwen35-v6",
                1.0e-05,
                2,
                8,
            ),
            "ministral3-14b-pa-offline-grpo-v6-lora.yaml": (
                "bberenberg/personal-assistant-offline-grpo-ministral3-v6",
                5.0e-06,
                1,
                16,
            ),
            "gemma4-26b-a4b-pa-offline-grpo-v6-lora.yaml": (
                "bberenberg/personal-assistant-offline-grpo-gemma4-v6",
                1.0e-05,
                1,
                16,
            ),
            "nemotron-3.5-lightning-pa-offline-grpo-v6-lora.yaml": (
                "bberenberg/personal-assistant-offline-grpo-nemotron35-v6",
                1.0e-05,
                1,
                16,
            ),
        }
        loaded_grpo: dict[str, dict] = {}
        for fname, (expected_ds, expected_lr, expected_bs, expected_ga) in grpo_v6_specs.items():
            grpo_path = CONFIGS_DIR / fname
            self.assertTrue(grpo_path.is_file(), f"Missing {grpo_path}")
            grpo = yaml.safe_load(grpo_path.read_text(encoding="utf-8"))
            loaded_grpo[fname] = grpo
            self.assertEqual(grpo["model_name_or_path"], "/tmp/sft-merged")
            self.assertEqual(grpo["attn_implementation"], "sdpa")
            self.assertEqual(grpo["kl_beta"], 0.04)
            self.assertEqual(grpo["dataset"], [expected_ds])
            self.assertTrue(grpo["dataset"][0].endswith("-v6"))
            self.assertEqual(grpo["per_device_train_batch_size"], expected_bs)
            self.assertEqual(grpo["per_device_eval_batch_size"], expected_bs)
            self.assertEqual(grpo["gradient_accumulation_steps"], expected_ga)
            self.assertEqual(
                grpo["per_device_train_batch_size"] * grpo["gradient_accumulation_steps"],
                16,
            )
            self.assertEqual(grpo["learning_rate"], expected_lr)
            self.assertIs(grpo["hub_private_repo"], True)
            self.assertIs(grpo["push_to_hub"], True)
            self.assertIs(grpo["save_only_model"], True)
            hid = grpo["hub_model_id"]
            self.assertNotIn(hid, LOCKED_WAVE12_REPOS)
            self.assertNotIn(hid, v5_hubs)
            v6_hubs.append(hid)

        qwen_g = loaded_grpo["qwen3.5-4b-pa-offline-grpo-v6-lora.yaml"]
        self.assertIs(qwen_g["text_only_model"], True)

        mistral_g = loaded_grpo["ministral3-14b-pa-offline-grpo-v6-lora.yaml"]
        self.assertIs(mistral_g["use_liger_kernel"], False)

        gemma_g = loaded_grpo["gemma4-26b-a4b-pa-offline-grpo-v6-lora.yaml"]
        self.assertEqual(gemma_g["moe_balancing"], "none")
        self.assertEqual(gemma_g["expert_parallel_size"], 1)
        self.assertEqual(gemma_g["pad_token"], "<pad>")

        nemotron_g = loaded_grpo["nemotron-3.5-lightning-pa-offline-grpo-v6-lora.yaml"]
        self.assertEqual(nemotron_g["moe_balancing"], "none")
        self.assertEqual(nemotron_g["expert_parallel_size"], 1)
        self.assertEqual(nemotron_g["pad_token"], "<unk>")
        self.assertIs(nemotron_g["gradient_checkpointing_kwargs"]["use_reentrant"], True)

        self.assertEqual(len(set(v6_hubs)), len(sft_v6_files) + len(grpo_v6_specs))


if __name__ == "__main__":
    unittest.main()
