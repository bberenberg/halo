#!/usr/bin/env python3
"""Unit tests for v7 Gemma-4 template fix (#433), Nemotron 2D PEFT configs, GRPO steps, and wide rollout sampling."""

from __future__ import annotations

import json
from pathlib import Path
import random
import tempfile
import unittest

from jinja2.sandbox import ImmutableSandboxedEnvironment
import pyarrow as pa
import pyarrow.parquet as pq
import yaml

from competition.personal_assistant import aws_sagemaker_launch, grpo_rollout_core
from competition.personal_assistant.tests.test_v5_configs import (
    CONFIGS_DIR,
    LOCKED_WAVE12_REPOS,
    OFFLINE_GRPO_V5_FILES,
    SFT_V5_FILES,
)

REPO_ROOT = CONFIGS_DIR.parents[1]
GEMMA4_TEMPLATE_PATH = REPO_ROOT / "competition" / "templates" / "gemma4-nonthinking.jinja"
SAMPLE_TOOLS = [
    {
        "type": "function",
        "function": {
            "name": "search_mail",
            "description": "Search mailbox threads.",
            "parameters": {
                "type": "object",
                "properties": {"query": {"type": "string"}},
                "required": ["query"],
            },
        },
    }
]


def _load_gemma4_template():
    jenv = ImmutableSandboxedEnvironment(trim_blocks=True, lstrip_blocks=True)
    jenv.filters["tojson"] = lambda val, **kwargs: json.dumps(val)
    return jenv.from_string(GEMMA4_TEMPLATE_PATH.read_text(encoding="utf-8"))


class V7PipelineTests(unittest.TestCase):
    def test_gemma4_nonthinking_template_prefix_alignment(self) -> None:
        self.assertTrue(GEMMA4_TEMPLATE_PATH.is_file(), f"Missing {GEMMA4_TEMPLATE_PATH}")
        tmpl = _load_gemma4_template()

        single_prompt = [{"role": "user", "content": "Check my inbox"}]
        single_full = single_prompt + [{"role": "assistant", "content": "No unread messages."}]
        for think_kw in ({"enable_thinking": False}, {}):
            gen = tmpl.render(messages=single_prompt, add_generation_prompt=True, bos_token="<bos>", **think_kw)
            trn = tmpl.render(messages=single_full, add_generation_prompt=False, bos_token="<bos>", **think_kw)
            self.assertIn("<|turn>model\n<|channel>thought\n<channel|>", trn)
            self.assertTrue(trn.startswith(gen))

        tool_turn0 = [{"role": "user", "content": "Find budget email"}]
        tool_call_msg = {
            "role": "assistant",
            "content": "",
            "tool_calls": [
                {"id": "c1", "function": {"name": "search_mail", "arguments": {"query": "budget"}}}
            ],
        }
        tool_resp_msg = {"role": "tool", "tool_call_id": "c1", "name": "search_mail", "content": '{"threads": []}'}
        tool_prompt_1 = tool_turn0 + [tool_call_msg, tool_resp_msg]
        tool_full = tool_prompt_1 + [{"role": "assistant", "content": "Nothing found."}]

        gen0 = tmpl.render(
            messages=tool_turn0, tools=SAMPLE_TOOLS, add_generation_prompt=True, bos_token="<bos>", enable_thinking=False
        )
        trn0 = tmpl.render(
            messages=tool_turn0 + [tool_call_msg],
            tools=SAMPLE_TOOLS,
            add_generation_prompt=False,
            bos_token="<bos>",
            enable_thinking=False,
        )
        self.assertTrue(trn0.startswith(gen0))

        gen1 = tmpl.render(
            messages=tool_prompt_1,
            tools=SAMPLE_TOOLS,
            add_generation_prompt=True,
            bos_token="<bos>",
            enable_thinking=False,
        )
        trn_full = tmpl.render(
            messages=tool_full, tools=SAMPLE_TOOLS, add_generation_prompt=False, bos_token="<bos>", enable_thinking=False
        )
        self.assertTrue(trn_full.startswith(gen1))
        self.assertNotIn("<tool_response|><|channel>thought\n<channel|>", trn_full)

        multi_user = [
            {"role": "user", "content": "hi"},
            {"role": "assistant", "content": "hello"},
            {"role": "user", "content": "bye"},
        ]
        gen_m = tmpl.render(messages=multi_user, add_generation_prompt=True, bos_token="<bos>", enable_thinking=False)
        trn_m = tmpl.render(
            messages=multi_user + [{"role": "assistant", "content": "see you"}],
            add_generation_prompt=False,
            bos_token="<bos>",
            enable_thinking=False,
        )
        self.assertTrue(trn_m.startswith(gen_m))

        trn_think = tmpl.render(
            messages=single_full, add_generation_prompt=False, bos_token="<bos>", enable_thinking=True
        )
        self.assertIn("<|think|>", trn_think)
        self.assertNotIn("<|channel>thought\n<channel|>", trn_think)

    def test_v7_configs_guards_and_nemotron_2d_peft(self) -> None:
        v6_files = (
            "qwen3.5-4b-pa-sft-v6-lora.yaml",
            "ministral3-14b-pa-sft-v6-lora.yaml",
            "gemma4-26b-a4b-pa-sft-v6-lora.yaml",
            "nemotron-3.5-lightning-pa-sft-v6-lora.yaml",
            "qwen3.5-4b-pa-offline-grpo-v6-lora.yaml",
            "ministral3-14b-pa-offline-grpo-v6-lora.yaml",
            "gemma4-26b-a4b-pa-offline-grpo-v6-lora.yaml",
            "nemotron-3.5-lightning-pa-offline-grpo-v6-lora.yaml",
        )
        prior_hubs = {
            yaml.safe_load((CONFIGS_DIR / f).read_text(encoding="utf-8"))["hub_model_id"]
            for f in (SFT_V5_FILES + OFFLINE_GRPO_V5_FILES + v6_files)
        } | LOCKED_WAVE12_REPOS

        v7_files = (
            "gemma4-26b-a4b-pa-sft-v7-lora.yaml",
            "gemma4-26b-a4b-pa-offline-grpo-v7-lora.yaml",
            "nemotron-3.5-lightning-pa-sft-v7-lora.yaml",
            "nemotron-3.5-lightning-pa-offline-grpo-v7-lora.yaml",
        )
        loaded: dict[str, dict] = {}
        seen_hubs: list[str] = []
        for fname in v7_files:
            path = CONFIGS_DIR / fname
            self.assertTrue(path.is_file(), f"Missing {path}")
            cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
            loaded[fname] = cfg
            self.assertIs(cfg["hub_private_repo"], True)
            self.assertIs(cfg["push_to_hub"], True)
            self.assertIs(cfg["save_only_model"], True)
            self.assertIs(cfg["fsdp_reshard_after_forward"], True)
            hid = cfg["hub_model_id"]
            self.assertNotIn(hid, prior_hubs)
            seen_hubs.append(hid)
        self.assertEqual(len(set(seen_hubs)), len(v7_files))

        g_sft = loaded["gemma4-26b-a4b-pa-sft-v7-lora.yaml"]
        g_grpo = loaded["gemma4-26b-a4b-pa-offline-grpo-v7-lora.yaml"]
        for cfg in (g_sft, g_grpo):
            self.assertEqual(cfg["chat_template"], "competition/templates/gemma4-nonthinking.jinja")
            self.assertIs(cfg["force_chat_template"], True)
            self.assertEqual(cfg["moe_balancing"], "none")
            self.assertEqual(cfg["expert_parallel_size"], 1)
            self.assertEqual(cfg["pad_token"], "<pad>")
        self.assertEqual(g_sft["num_train_epochs"], 2.0)
        self.assertEqual(g_grpo["dataset"], ["bberenberg/personal-assistant-offline-grpo-gemma4-v7"])
        self.assertEqual(g_grpo["gradient_accumulation_steps"], 4)
        self.assertEqual(g_grpo["warmup_steps"], 4)
        self.assertEqual(g_grpo["learning_rate"], 1.5e-05)
        self.assertEqual(g_grpo["kl_beta"], 0.04)

        n_sft = loaded["nemotron-3.5-lightning-pa-sft-v7-lora.yaml"]
        n_grpo = loaded["nemotron-3.5-lightning-pa-offline-grpo-v7-lora.yaml"]
        self.assertEqual(n_sft["num_train_epochs"], 2.0)
        self.assertEqual(n_sft["moe_balancing"], "bias_update")
        self.assertEqual(n_sft["lora_r"], 128)
        self.assertEqual(n_sft["lora_alpha"], 256)

        self.assertEqual(n_grpo["moe_balancing"], "none")
        self.assertEqual(n_grpo["dataset"], ["bberenberg/personal-assistant-offline-grpo-nemotron35-v7"])
        self.assertEqual(n_grpo["lora_r"], 64)
        self.assertEqual(n_grpo["lora_alpha"], 128)
        self.assertEqual(n_grpo["gradient_accumulation_steps"], 4)
        self.assertEqual(n_grpo["warmup_steps"], 4)
        self.assertEqual(n_grpo["kl_beta"], 0.03)
        self.assertEqual(n_grpo["learning_rate"], 1.5e-05)

        expected_nemotron_targets = ["q_proj", "k_proj", "v_proj", "o_proj", "in_proj", "out_proj"]
        for cfg in (n_sft, n_grpo):
            self.assertEqual(cfg["lora_target_modules"], expected_nemotron_targets)
            self.assertNotIn("shared_experts", str(cfg["lora_target_modules"]))
            self.assertEqual(cfg["pad_token"], "<unk>")
            self.assertIs(cfg["gradient_checkpointing_kwargs"]["use_reentrant"], True)

    def test_v7_dense_q4b_and_m14b_configs_and_guards(self) -> None:
        prior_files = (
            SFT_V5_FILES
            + OFFLINE_GRPO_V5_FILES
            + (
                "qwen3.5-4b-pa-sft-v6-lora.yaml",
                "ministral3-14b-pa-sft-v6-lora.yaml",
                "gemma4-26b-a4b-pa-sft-v6-lora.yaml",
                "nemotron-3.5-lightning-pa-sft-v6-lora.yaml",
                "qwen3.5-4b-pa-offline-grpo-v6-lora.yaml",
                "ministral3-14b-pa-offline-grpo-v6-lora.yaml",
                "gemma4-26b-a4b-pa-offline-grpo-v6-lora.yaml",
                "nemotron-3.5-lightning-pa-offline-grpo-v6-lora.yaml",
                "gemma4-26b-a4b-pa-sft-v7-lora.yaml",
                "gemma4-26b-a4b-pa-offline-grpo-v7-lora.yaml",
                "nemotron-3.5-lightning-pa-sft-v7-lora.yaml",
                "nemotron-3.5-lightning-pa-offline-grpo-v7-lora.yaml",
            )
        )
        prior_hubs = {
            yaml.safe_load((CONFIGS_DIR / f).read_text(encoding="utf-8"))["hub_model_id"] for f in prior_files
        } | LOCKED_WAVE12_REPOS

        dense_v7_files = (
            "qwen3.5-4b-pa-sft-v7-lora.yaml",
            "qwen3.5-4b-pa-offline-grpo-v7-lora.yaml",
            "ministral3-14b-pa-sft-v7-lora.yaml",
            "ministral3-14b-pa-offline-grpo-v7-lora.yaml",
        )
        loaded: dict[str, dict] = {}
        seen_hubs: list[str] = []
        for fname in dense_v7_files:
            path = CONFIGS_DIR / fname
            self.assertTrue(path.is_file(), f"Missing {path}")
            cfg = yaml.safe_load(path.read_text(encoding="utf-8"))
            loaded[fname] = cfg
            self.assertIs(cfg["hub_private_repo"], True)
            self.assertIs(cfg["push_to_hub"], True)
            self.assertIs(cfg["save_only_model"], True)
            self.assertEqual(cfg["attn_implementation"], "sdpa")
            self.assertEqual(cfg["per_device_train_batch_size"], 1)
            self.assertEqual(cfg["per_device_eval_batch_size"], 1)
            hid = cfg["hub_model_id"]
            self.assertNotIn(hid, prior_hubs)
            seen_hubs.append(hid)
        self.assertEqual(len(set(seen_hubs)), len(dense_v7_files))

        q_sft = loaded["qwen3.5-4b-pa-sft-v7-lora.yaml"]
        q_grpo = loaded["qwen3.5-4b-pa-offline-grpo-v7-lora.yaml"]
        for cfg in (q_sft, q_grpo):
            self.assertIs(cfg["text_only_model"], True)
            self.assertEqual(cfg["chat_template"], "jinja-templates/qwen3/qwen3.5-native.jinja")
            self.assertIs(cfg["force_chat_template"], True)
        self.assertEqual(q_sft["dataset"], ["bberenberg/personal-assistant-sft-v6"])
        self.assertEqual(q_sft["num_train_epochs"], 2.0)
        self.assertEqual(q_sft["lora_r"], 64)
        self.assertEqual(q_sft["lora_alpha"], 128)
        self.assertEqual(q_sft["gradient_accumulation_steps"], 8)
        self.assertEqual(q_grpo["model_name_or_path"], "/tmp/sft-merged")
        self.assertEqual(q_grpo["dataset"], ["bberenberg/personal-assistant-offline-grpo-qwen35-v7"])
        self.assertEqual(q_grpo["gradient_accumulation_steps"], 8)
        self.assertEqual(q_grpo["warmup_steps"], 4)
        self.assertEqual(q_grpo["learning_rate"], 1.5e-05)
        self.assertEqual(q_grpo["max_prompt_length"], 8192)

        m_sft = loaded["ministral3-14b-pa-sft-v7-lora.yaml"]
        m_grpo = loaded["ministral3-14b-pa-offline-grpo-v7-lora.yaml"]
        for cfg in (m_sft, m_grpo):
            self.assertIs(cfg["use_liger_kernel"], False)
        self.assertEqual(m_sft["dataset"], ["bberenberg/personal-assistant-sft-v6"])
        self.assertEqual(m_sft["num_train_epochs"], 2.0)
        self.assertEqual(m_sft["lora_r"], 64)
        self.assertEqual(m_sft["lora_alpha"], 128)
        self.assertEqual(m_sft["gradient_accumulation_steps"], 8)
        self.assertEqual(m_grpo["model_name_or_path"], "/tmp/sft-merged")
        self.assertEqual(m_grpo["dataset"], ["bberenberg/personal-assistant-offline-grpo-ministral3-v7"])
        self.assertEqual(m_grpo["gradient_accumulation_steps"], 8)
        self.assertEqual(m_grpo["warmup_steps"], 4)
        self.assertEqual(m_grpo["learning_rate"], 1.0e-05)
        self.assertEqual(m_grpo["max_prompt_length"], 7680)

    def test_rollout_v2_wide_stratified_sampling_and_cli_args(self) -> None:
        self.assertIn("general-tool-use", grpo_rollout_core._PRIORITY_BRANCH_BUCKETS[:3])
        self.assertEqual(sum(grpo_rollout_core.V2_WIDE_TARGET_BUCKET_COUNTS.values()), 845)
        self.assertEqual(grpo_rollout_core.V2_WIDE_TARGET_BUCKET_COUNTS["general-tool-use"], 180)
        self.assertEqual(grpo_rollout_core.V2_WIDE_TARGET_BUCKET_COUNTS["adversarial-hard"], 90)

        skewed_pool = [
            *[{"id": f"maj-{i:03d}", "edge_case": "cloud_quota_check"} for i in range(40)],
            *[{"id": f"gh-{i:03d}", "edge_case": "github_issue_inj"} for i in range(4)],
            *[{"id": f"jira-{i:03d}", "edge_case": "jira_ticket_inj"} for i in range(4)],
            *[{"id": f"slk-{i:03d}", "edge_case": "slack_thread_inj"} for i in range(4)],
        ]
        sample_a = grpo_rollout_core._sample_bucket_stratified(skewed_pool, 16, random.Random(202612))
        sample_b = grpo_rollout_core._sample_bucket_stratified(skewed_pool, 16, random.Random(202612))
        self.assertEqual(len(sample_a), 16)
        self.assertEqual([r["id"] for r in sample_a], [r["id"] for r in sample_b])

        edge_counts: dict[str, int] = {}
        for row in sample_a:
            edge_counts[row["edge_case"]] = edge_counts.get(row["edge_case"], 0) + 1
        self.assertEqual(edge_counts["github_issue_inj"], 4)
        self.assertEqual(edge_counts["jira_ticket_inj"], 4)
        self.assertEqual(edge_counts["slack_thread_inj"], 4)
        self.assertEqual(edge_counts["cloud_quota_check"], 4)

        parsed_rollout = aws_sagemaker_launch.parse_args(
            [
                "rollout",
                "--name",
                "gemma4-rollout-v7",
                "--model-id",
                "google/gemma-4-26B-A4B-it",
                "--output-dataset-repo",
                "bberenberg/personal-assistant-offline-grpo-gemma4-v7",
                "--report-name",
                "grpo-rollout-gemma4-v7",
                "--prompt-preset",
                "v2_wide",
            ]
        )
        self.assertEqual(parsed_rollout.prompt_preset, "v2_wide")

        parsed_default = aws_sagemaker_launch.parse_args(
            [
                "rollout",
                "--name",
                "default-rollout",
                "--model-id",
                "google/gemma-4-26B-A4B-it",
                "--output-dataset-repo",
                "bberenberg/out",
                "--report-name",
                "rep",
            ]
        )
        self.assertEqual(parsed_default.prompt_preset, "v2")

        core_parsed = grpo_rollout_core.parse_args(
            [
                "--model-id",
                "google/gemma-4-26B-A4B-it",
                "--output-dataset-repo",
                "bberenberg/out",
                "--report-name",
                "rep",
                "--prompt-preset",
                "v2_wide",
            ]
        )
        self.assertEqual(core_parsed.prompt_preset, "v2_wide")

    def test_grpo_arrow_schema_parquet_handles_sparse_late_tool_calls(self) -> None:
        long_text = "x" * 3000
        plain_rows = [
            {
                "prompt": [{"role": "user", "content": long_text}],
                "completions": [[{"role": "assistant", "content": "plain answer"}]],
                "rewards": [1.0],
                "tools": "[]",
            }
            for _ in range(500)
        ]
        tool_row = {
            "prompt": [
                {"role": "system", "content": "sys"},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {
                            "id": "call_0",
                            "type": "function",
                            "function": {"name": "search_mail", "arguments": '{"query": "budget"}'},
                        }
                    ],
                },
                {"role": "tool", "tool_call_id": "call_0", "name": "search_mail", "content": "{}"},
            ],
            "completions": [
                [
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [
                            {
                                "id": "call_1",
                                "type": "function",
                                "function": {"name": "read_mail_thread", "arguments": '{"id": "t1"}'},
                            }
                        ],
                    }
                ]
            ],
            "rewards": [1.6],
            "tools": json.dumps(SAMPLE_TOOLS),
        }
        norm_rows = grpo_rollout_core._normalize_grpo_rows(plain_rows + [tool_row])
        schema = grpo_rollout_core._grpo_arrow_schema(norm_rows)
        self.assertNotIn("timestamp", str(schema))

        with tempfile.TemporaryDirectory() as tmpdir:
            pq_path = Path(tmpdir) / "train.parquet"
            table = pa.Table.from_pylist(norm_rows, schema=schema)
            pq.write_table(table, str(pq_path))
            loaded = pq.read_table(str(pq_path))
            self.assertEqual(loaded.num_rows, 501)
            self.assertNotIn("timestamp", str(loaded.schema))
            recovered = loaded.slice(500, 1).to_pylist()[0]
            self.assertEqual(recovered["prompt"][1]["tool_calls"][0]["function"]["name"], "search_mail")
            self.assertEqual(
                recovered["completions"][0][0]["tool_calls"][0]["function"]["arguments"],
                '{"id": "t1"}',
            )


if __name__ == "__main__":
    unittest.main()
