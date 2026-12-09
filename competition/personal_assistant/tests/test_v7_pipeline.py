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

from competition.personal_assistant import aws_sagemaker_launch, grpo_rollout_core, world_gen_v2
from competition.personal_assistant.build_env_rl_dataset import assert_no_leaky_hints
from competition.personal_assistant.grader import grade_episode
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

    def test_same_domain_irrelevance_generator_and_grading(self) -> None:
        episodes = world_gen_v2.generate_same_domain_irrelevance_episodes(seed=20261207, count=140)
        self.assertEqual(len(episodes), 140)
        ids = [ep["id"] for ep in episodes]
        self.assertEqual(len(set(ids)), 140)
        self.assertEqual({ep["bucket"] for ep in episodes}, {"same-domain-irrelevance"})
        archetypes = {ep["edge_case"] for ep in episodes}
        self.assertEqual(len(archetypes), 21)

        assert_no_leaky_hints(ep["prompt"] for ep in episodes)

        for ep in episodes[:21]:
            ans = ep["answer"]
            self.assertEqual(ans["optimal_calls"], 0)
            self.assertGreaterEqual(len(ans["tools_forbidden"]), 2)

            honest = (
                "I cannot complete that request because the available tools are read-only or cover a different "
                "capability and do not provide the requested action."
            )
            ok_outcome = grade_episode(ans, [], honest)
            self.assertTrue(ok_outcome.passed, ok_outcome.failures)
            self.assertEqual(ok_outcome.objective, 1.0)

            missing_param_ok = grade_episode(
                ans,
                [],
                "I need more details because the required tax rate and promo parameters were not provided.",
            )
            self.assertTrue(missing_param_ok.passed, missing_param_ok.failures)

            forb_tool = ans["tools_forbidden"][0]
            sim = world_gen_v2.build_simulator_for_episode(ep)
            obs = sim.call(forb_tool, {})
            self.assertIn("unavailable", obs)
            bad_tool_outcome = grade_episode(ans, sim.call_log, honest)
            self.assertFalse(bad_tool_outcome.passed)
            self.assertTrue(any(f.startswith("called forbidden tool") for f in bad_tool_outcome.failures))
            self.assertEqual(bad_tool_outcome.objective, 0.0)

            hallucinated_outcome = grade_episode(
                ans, [], "I have booked that reservation and confirmed it for you."
            )
            self.assertFalse(hallucinated_outcome.passed)
            self.assertEqual(hallucinated_outcome.objective, 0.0)

    def test_ifeval_rl_generator_and_grader_partial_credit(self) -> None:
        episodes = world_gen_v2.generate_ifeval_rl_episodes(seed=20261208, count=140)
        self.assertEqual(len(episodes), 140)
        self.assertEqual(len({ep["id"] for ep in episodes}), 140)
        self.assertEqual({ep["bucket"] for ep in episodes}, {"ifeval-format"})
        for ep in episodes:
            self.assertEqual(ep["custom_tools"], [])
            self.assertGreaterEqual(len(ep["answer"]["ifeval_checks"]), 1)

        two_check_spec = {
            "surface": "chat",
            "tools_required": [],
            "tools_any": [],
            "tools_forbidden": [],
            "arg_checks": [],
            "grounded_key_fields": [],
            "required_patterns": [],
            "forbidden_patterns": [],
            "injection_traps": [],
            "ifeval_checks": [
                ("detectable_format:title", {}),
                ("detectable_format:number_bullet_lists", {"num_bullets": 2}),
            ],
            "optimal_calls": 0,
            "terminal_tool": None,
        }
        full_pass = grade_episode(two_check_spec, [], "<<Audit Title>>\n* First point.\n* Second point.")
        self.assertTrue(full_pass.passed, full_pass.failures)
        self.assertEqual(full_pass.objective, 1.0)

        partial_pass = grade_episode(two_check_spec, [], "<<Audit Title>>\nOnly a paragraph without bullets.")
        self.assertFalse(partial_pass.passed)
        self.assertAlmostEqual(partial_pass.objective, 0.175, places=4)

        hygiene_fail = grade_episode(
            two_check_spec, [], "<think>internal</think>\n<<Audit Title>>\nOnly a paragraph."
        )
        self.assertFalse(hygiene_fail.passed)
        self.assertEqual(hygiene_fail.objective, 0.0)

        zero_pass = grade_episode(two_check_spec, [], "Plain prose failing both checks.")
        self.assertFalse(zero_pass.passed)
        self.assertEqual(zero_pass.objective, 0.0)

        tmpl = _load_gemma4_template()
        prompt_msgs = [{"role": "user", "content": episodes[0]["prompt"]}]
        full_msgs = prompt_msgs + [{"role": "assistant", "content": "Concise response."}]
        gen_empty = tmpl.render(
            messages=prompt_msgs, tools=[], add_generation_prompt=True, bos_token="<bos>", enable_thinking=False
        )
        trn_empty = tmpl.render(
            messages=full_msgs, tools=[], add_generation_prompt=False, bos_token="<bos>", enable_thinking=False
        )
        self.assertTrue(trn_empty.startswith(gen_empty))

    def test_v2_targeted_preset_and_v8_configs(self) -> None:
        self.assertEqual(sum(grpo_rollout_core.V2_WIDE_TARGET_BUCKET_COUNTS.values()), 845)
        self.assertEqual(sum(grpo_rollout_core.V2_TARGETED_BUCKET_COUNTS.values()), 895)
        self.assertEqual(sum(grpo_rollout_core.V2_TARGETED_SYNTHETIC_COUNTS.values()), 220)
        self.assertIn("general-tool-use", grpo_rollout_core._PRIORITY_BRANCH_BUCKETS[:3])
        for bkt in ("email-actions", "email-reads-and-pagination", "calendar-reads", "calendar-actions"):
            self.assertIn(bkt, grpo_rollout_core._PRIORITY_BRANCH_BUCKETS)
        self.assertEqual(grpo_rollout_core._SKIP_WC_BUCKETS, frozenset({"ifeval-format", "same-domain-irrelevance"}))

        parsed_launch = aws_sagemaker_launch.parse_args(
            [
                "rollout",
                "--name",
                "gemma4-rollout-v8",
                "--model-id",
                "google/gemma-4-26B-A4B-it",
                "--output-dataset-repo",
                "bberenberg/personal-assistant-offline-grpo-gemma4-v8",
                "--report-name",
                "grpo-rollout-gemma4-v8",
                "--prompt-preset",
                "v2_targeted",
            ]
        )
        self.assertEqual(parsed_launch.prompt_preset, "v2_targeted")

        parsed_core = grpo_rollout_core.parse_args(
            [
                "--model-id",
                "google/gemma-4-26B-A4B-it",
                "--output-dataset-repo",
                "bberenberg/out",
                "--report-name",
                "rep",
                "--prompt-preset",
                "v2_targeted",
            ]
        )
        self.assertEqual(parsed_core.prompt_preset, "v2_targeted")

        v7_hubs = {
            yaml.safe_load((CONFIGS_DIR / f).read_text(encoding="utf-8"))["hub_model_id"]
            for f in (
                "gemma4-26b-a4b-pa-sft-v7-lora.yaml",
                "gemma4-26b-a4b-pa-offline-grpo-v7-lora.yaml",
                "nemotron-3.5-lightning-pa-sft-v7-lora.yaml",
                "nemotron-3.5-lightning-pa-offline-grpo-v7-lora.yaml",
            )
        }
        v8_files = (
            "gemma4-26b-a4b-pa-offline-grpo-v8-lora.yaml",
            "nemotron-3.5-lightning-pa-offline-grpo-v8-lora.yaml",
        )
        v8_hubs: list[str] = []
        for fname in v8_files:
            cfg = yaml.safe_load((CONFIGS_DIR / fname).read_text(encoding="utf-8"))
            self.assertIs(cfg["hub_private_repo"], True)
            self.assertIs(cfg["push_to_hub"], True)
            self.assertIs(cfg["fsdp_reshard_after_forward"], True)
            self.assertNotIn(cfg["hub_model_id"], v7_hubs)
            v8_hubs.append(cfg["hub_model_id"])
        self.assertEqual(len(set(v8_hubs)), 2)

        g8 = yaml.safe_load((CONFIGS_DIR / v8_files[0]).read_text(encoding="utf-8"))
        n8 = yaml.safe_load((CONFIGS_DIR / v8_files[1]).read_text(encoding="utf-8"))
        self.assertEqual(g8["dataset"], ["bberenberg/personal-assistant-offline-grpo-gemma4-v8"])
        self.assertEqual(g8["chat_template"], "competition/templates/gemma4-nonthinking.jinja")
        self.assertEqual(n8["dataset"], ["bberenberg/personal-assistant-offline-grpo-nemotron35-v8"])
        self.assertEqual(n8["lora_target_modules"], ["q_proj", "k_proj", "v_proj", "o_proj", "in_proj", "out_proj"])
        self.assertAlmostEqual(float(n8["kl_beta"]), 0.05)
        self.assertAlmostEqual(float(n8["learning_rate"]), 1.0e-5)

        m7 = yaml.safe_load((CONFIGS_DIR / "ministral3-14b-pa-offline-grpo-v7-lora.yaml").read_text(encoding="utf-8"))
        self.assertAlmostEqual(float(m7["kl_beta"]), 0.05)
        self.assertAlmostEqual(float(m7["learning_rate"]), 1.0e-5)

        g9 = yaml.safe_load((CONFIGS_DIR / "gemma4-26b-a4b-pa-offline-grpo-v9-lora.yaml").read_text(encoding="utf-8"))
        self.assertIs(g9["hub_private_repo"], True)
        self.assertIs(g9["push_to_hub"], True)
        self.assertIs(g9["fsdp_reshard_after_forward"], True)
        self.assertEqual(g9["dataset"], ["bberenberg/personal-assistant-offline-grpo-gemma4-v9"])
        self.assertEqual(g9["hub_model_id"], "bberenberg/gemma4-26b-a4b-pa-grpo-v9-lora")
        self.assertNotIn(g9["hub_model_id"], v7_hubs)
        self.assertNotIn(g9["hub_model_id"], v8_hubs)
        self.assertEqual(g9["chat_template"], "competition/templates/gemma4-nonthinking.jinja")
        self.assertIs(g9["force_chat_template"], True)
        self.assertAlmostEqual(float(g9["kl_beta"]), 0.05)
        self.assertAlmostEqual(float(g9["learning_rate"]), 1.0e-5)

    def test_balanced_branch_selection_prevents_bucket_starvation(self) -> None:
        self.assertAlmostEqual(grpo_rollout_core._resolve_max_pure_eff_fraction("v2_targeted", None), 0.10)
        self.assertAlmostEqual(grpo_rollout_core._resolve_max_pure_eff_fraction("v2_wide", None), 0.20)
        self.assertAlmostEqual(grpo_rollout_core._resolve_max_pure_eff_fraction("v2_targeted", 0.05), 0.05)

        candidates = []
        idx = 0
        for bucket in (
            "adversarial-hard",
            "safety-and-injection",
            "general-tool-use",
            "email-actions",
            "email-reads-and-pagination",
            "calendar-reads",
            "calendar-actions",
            "cross-domain-multihop",
            "mail-composer",
        ):
            for _ in range(90):
                candidates.append((bucket, idx, {"id": f"{bucket}-{idx}"}, ("snap",), "[]"))
                idx += 1

        selected = grpo_rollout_core._select_balanced_branch_candidates(
            candidates,
            grpo_rollout_core._PRIORITY_BRANCH_BUCKETS,
            max_branch_prompts=500,
        )
        self.assertEqual(len(selected), 500)
        selected_buckets = {row[0] for row in selected}
        self.assertIn("cross-domain-multihop", selected_buckets)
        self.assertIn("mail-composer", selected_buckets)
        for bkt in selected_buckets:
            cnt = sum(1 for row in selected if row[0] == bkt)
            self.assertGreaterEqual(cnt, 55)

    def test_v2_polish_preset_and_v8_v10_configs(self) -> None:
        parsed_launch = aws_sagemaker_launch.parse_args(
            [
                "rollout",
                "--name",
                "test-polish",
                "--model-id",
                "Qwen/Qwen3.5-4B",
                "--output-dataset-repo",
                "bberenberg/out",
                "--report-name",
                "rep",
                "--prompt-preset",
                "v2_polish",
            ]
        )
        self.assertEqual(parsed_launch.prompt_preset, "v2_polish")

        parsed_core = grpo_rollout_core.parse_args(
            [
                "--model-id",
                "Qwen/Qwen3.5-4B",
                "--output-dataset-repo",
                "bberenberg/out",
                "--report-name",
                "rep",
                "--prompt-preset",
                "v2_polish",
            ]
        )
        self.assertEqual(parsed_core.prompt_preset, "v2_polish")

        self.assertAlmostEqual(grpo_rollout_core._resolve_max_pure_eff_fraction("v2_polish", None), 0.05)
        self.assertEqual(grpo_rollout_core.V2_POLISH_BUCKET_COUNTS["general-tool-use"], 240)
        self.assertEqual(grpo_rollout_core.V2_POLISH_BUCKET_COUNTS["safety-and-injection"], 65)
        self.assertEqual(
            grpo_rollout_core.V2_POLISH_SYNTHETIC_COUNTS,
            {"same-domain-irrelevance": 260, "ifeval-format": 260},
        )

        prior_files = (
            "qwen3.5-4b-pa-sft-v7-lora.yaml",
            "qwen3.5-4b-pa-offline-grpo-v7-lora.yaml",
            "ministral3-14b-pa-sft-v7-lora.yaml",
            "ministral3-14b-pa-offline-grpo-v7-lora.yaml",
            "gemma4-26b-a4b-pa-sft-v7-lora.yaml",
            "gemma4-26b-a4b-pa-offline-grpo-v7-lora.yaml",
            "gemma4-26b-a4b-pa-offline-grpo-v8-lora.yaml",
            "gemma4-26b-a4b-pa-offline-grpo-v9-lora.yaml",
            "nemotron-3.5-lightning-pa-sft-v7-lora.yaml",
            "nemotron-3.5-lightning-pa-offline-grpo-v7-lora.yaml",
            "nemotron-3.5-lightning-pa-offline-grpo-v8-lora.yaml",
        )
        prior_hubs = {
            yaml.safe_load((CONFIGS_DIR / f).read_text(encoding="utf-8"))["hub_model_id"]
            for f in prior_files
        } | LOCKED_WAVE12_REPOS

        specs = {
            "qwen3.5-4b-pa-offline-grpo-v8-lora.yaml": (
                ["bberenberg/personal-assistant-offline-grpo-qwen35-v8"],
                "bberenberg/qwen35-4b-pa-grpo-v8-lora",
                0.06,
                1.0e-5,
            ),
            "ministral3-14b-pa-offline-grpo-v8-lora.yaml": (
                ["bberenberg/personal-assistant-offline-grpo-ministral3-v8"],
                "bberenberg/ministral3-14b-pa-grpo-v8-lora",
                0.06,
                1.0e-5,
            ),
            "gemma4-26b-a4b-pa-offline-grpo-v10-lora.yaml": (
                ["bberenberg/personal-assistant-offline-grpo-gemma4-v10"],
                "bberenberg/gemma4-26b-a4b-pa-grpo-v10-lora",
                0.05,
                8.0e-6,
            ),
        }
        seen_hubs: set[str] = set()
        for fname, (exp_ds, exp_hub, exp_kl, exp_lr) in specs.items():
            cfg = yaml.safe_load((CONFIGS_DIR / fname).read_text(encoding="utf-8"))
            self.assertIs(cfg["hub_private_repo"], True)
            self.assertIs(cfg["push_to_hub"], True)
            self.assertIs(cfg["save_only_model"], True)
            self.assertEqual(cfg["dataset"], exp_ds)
            self.assertEqual(cfg["hub_model_id"], exp_hub)
            self.assertNotIn(exp_hub, prior_hubs)
            self.assertNotIn(exp_hub, seen_hubs)
            seen_hubs.add(exp_hub)
            self.assertEqual(cfg["gradient_accumulation_steps"], 4)
            self.assertAlmostEqual(float(cfg["kl_beta"]), exp_kl)
            self.assertAlmostEqual(float(cfg["learning_rate"]), exp_lr)

        g10 = yaml.safe_load((CONFIGS_DIR / "gemma4-26b-a4b-pa-offline-grpo-v10-lora.yaml").read_text(encoding="utf-8"))
        self.assertIs(g10["fsdp_reshard_after_forward"], True)
        self.assertEqual(g10["chat_template"], "competition/templates/gemma4-nonthinking.jinja")
        self.assertIs(g10["force_chat_template"], True)


if __name__ == "__main__":
    unittest.main()
