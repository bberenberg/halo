#!/usr/bin/env python3
"""Unit tests for generalized MODEL_PROFILES, Inkling output parser, and Stage 1 SFT v4 configs."""

from __future__ import annotations

import ast
import io
import json
from pathlib import Path
import re
import tarfile
import tempfile
import unittest
from unittest.mock import patch
import urllib.error
import urllib.request

import yaml

from competition.personal_assistant import (
    aws_sagemaker_launch,
    grpo_rollout_core,
    hf_eval_all,
    hf_eval_inkling,
    hf_jobs_launch,
    sagemaker_runner,
)
from competition.personal_assistant.lora_merge import (
    MODEL_PROFILES,
    build_chat_request_overrides,
    build_vllm_cmd,
)
from competition.personal_assistant.modal_eval_inkling import parse_inkling_generation

_REPO_ROOT = Path(__file__).resolve().parents[3]
_CONFIGS_DIR = _REPO_ROOT / "competition" / "configs"

_EXPECTED_SFT_V4_CONFIGS: tuple[str, ...] = (
    "qwen3.5-4b-pa-sft-v4-lora.yaml",
    "ministral3-14b-pa-sft-v4-lora.yaml",
    "gemma4-26b-a4b-pa-sft-v4-lora.yaml",
    "nemotron-3.5-lightning-pa-sft-v4-lora.yaml",
    "muse-glimmer-30b-pa-sft-v4-lora.yaml",
    "gpt-oss-20b-pa-sft-v4-lora.yaml",
    "inkling2-mini-pa-sft-v4-lora.yaml",
    "qwen3.5-2b-pa-sft-v4-lora.yaml",
    "ministral3-3b-pa-sft-v4-lora.yaml",
    "gemma4-e4b-pa-sft-v4-lora.yaml",
)

_EXPECTED_GRPO_V4_CONFIGS: dict[str, bool] = {
    "qwen3.5-4b-pa-offline-grpo-v4-lora.yaml": False,
    "qwen3.5-2b-pa-offline-grpo-v4-lora.yaml": False,
    "ministral3-14b-pa-offline-grpo-v4-lora.yaml": False,
    "muse-glimmer-30b-pa-offline-grpo-v4-lora.yaml": False,
    "gpt-oss-20b-pa-offline-grpo-v4-lora.yaml": True,
    "gemma4-26b-a4b-pa-offline-grpo-v4-lora.yaml": True,
    "nemotron-3.5-lightning-pa-offline-grpo-v4-lora.yaml": True,
}


class ProfileAndConfigTests(unittest.TestCase):
    def test_all_seven_profiles_build_valid_vllm_cmds_and_overrides(self) -> None:
        expected = {"qwen3_5", "gemma4", "gemma4_dense", "nemotron_h", "ministral3", "muse_glimmer", "gpt_oss"}
        self.assertEqual(set(MODEL_PROFILES), expected)

        for profile in sorted(expected):
            cmd_off = build_vllm_cmd("org/model", profile=profile, enable_thinking=False)
            self.assertIn("--enable-auto-tool-choice", cmd_off)
            self.assertIn("--tool-call-parser", cmd_off)

            overrides_off = build_chat_request_overrides(profile, enable_thinking=False)
            overrides_on = build_chat_request_overrides(profile, enable_thinking=True)

            if profile == "muse_glimmer":
                self.assertIn("--reasoning-parser", cmd_off)
                self.assertIn("muse_glimmer", cmd_off)
                self.assertEqual(overrides_off["chat_template_kwargs"], {"reasoning_effort": "low"})
                self.assertEqual(overrides_on["chat_template_kwargs"], {"reasoning_effort": "high"})
                tpl_idx = cmd_off.index("--chat-template") + 1
                self.assertTrue(Path(cmd_off[tpl_idx]).is_file(), f"Missing resolved template: {cmd_off[tpl_idx]}")
            elif profile == "gpt_oss":
                self.assertIn("--reasoning-parser", cmd_off)
                self.assertIn("openai_gptoss", cmd_off)
                self.assertIn("/opt/gpt_oss_text_tool_parser.py", cmd_off)
                self.assertIn("/opt/gpt_oss_reasoning_parser.py", cmd_off)
                self.assertEqual(overrides_off["chat_template_kwargs"], {"reasoning_effort": "low"})
                self.assertEqual(overrides_off["stop"], ["<|call|>"])
                tpl_idx = cmd_off.index("--chat-template") + 1
                self.assertTrue(Path(cmd_off[tpl_idx]).is_file(), f"Missing resolved template: {cmd_off[tpl_idx]}")
            elif profile == "gemma4_dense":
                self.assertEqual(MODEL_PROFILES[profile]["gpu"], "H100")
                self.assertNotIn("--moe-backend", cmd_off)
                self.assertNotIn("--reasoning-parser", cmd_off)
                self.assertEqual(overrides_off["chat_template_kwargs"], {"enable_thinking": False})
                cmd_on = build_vllm_cmd("org/model", profile=profile, enable_thinking=True)
                self.assertIn("--reasoning-parser", cmd_on)
            else:
                self.assertEqual(overrides_off["chat_template_kwargs"], {"enable_thinking": False})
                self.assertEqual(overrides_on["chat_template_kwargs"], {"enable_thinking": True})

    def test_parse_inkling_generation_variants(self) -> None:
        raw_single = (
            '<|message_model|>calendar_list_events<|content_invoke_tool_json|>'
            '{"name":"calendar_list_events","args":{"date":"2026-12-03"}}<|end_message|>'
            '<|content_model_end_sampling|>'
        )
        content, tcs = parse_inkling_generation(raw_single)
        self.assertEqual(content, "")
        self.assertEqual(len(tcs), 1)
        self.assertEqual(tcs[0]["function"]["name"], "calendar_list_events")
        self.assertEqual(tcs[0]["function"]["arguments"], '{"date": "2026-12-03"}')

        raw_multi = (
            '<|message_model|>mail_search<|content_invoke_tool_json|>'
            '{"name":"mail_search","args":{"query":"budget"}}<|end_message|>'
            '<|message_model|>contacts_lookup<|content_invoke_tool_json|>'
            '{"name":"contacts_lookup","args":{"name":"Noor"}}<|end_message|>'
        )
        content_m, tcs_m = parse_inkling_generation(raw_multi)
        self.assertEqual(content_m, "")
        self.assertEqual([t["function"]["name"] for t in tcs_m], ["mail_search", "contacts_lookup"])

        raw_think_text = (
            '<|message_model|><|content_thinking|>checking the date cleanly<|end_message|>'
            '<|message_model|><|content_text|>Your meeting is at 2:00 PM.<|end_message|>'
            '<|content_model_end_sampling|>trailing ignored tokens'
        )
        content_t, tcs_t = parse_inkling_generation(raw_think_text)
        self.assertEqual(tcs_t, [])
        self.assertEqual(content_t, "Your meeting is at 2:00 PM.")

        raw_plain = "<|message_model|>Plain answer without content block tag"
        content_p, tcs_p = parse_inkling_generation(raw_plain)
        self.assertEqual(tcs_p, [])
        self.assertEqual(content_p, "Plain answer without content block tag")

    def test_all_ten_sft_v4_configs_are_valid_and_private(self) -> None:
        for fname in _EXPECTED_SFT_V4_CONFIGS:
            cfg_path = _CONFIGS_DIR / fname
            self.assertTrue(cfg_path.is_file(), f"Missing config: {cfg_path}")
            cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
            self.assertEqual(cfg["dataset"], ["bberenberg/personal-assistant-sft-v4"], fname)
            self.assertEqual(cfg["conversation_field"], "messages", fname)
            self.assertEqual(cfg["tools_field"], "tools", fname)
            self.assertTrue(cfg["train_on_completions_only"], fname)
            if fname == "gpt-oss-20b-pa-sft-v4-lora.yaml":
                self.assertFalse(cfg["packing"], fname)
                self.assertEqual(cfg["max_length"], 4096, fname)
                self.assertEqual(cfg["attn_implementation"], "flex_attention", fname)
                self.assertFalse(cfg["reset_sinks"], fname)
                self.assertEqual(cfg["chat_template"], "jinja-templates/gpt-oss/gpt-oss-harmony-sft.jinja", fname)
                tmpl_txt = (_REPO_ROOT / cfg["chat_template"]).read_text(encoding="utf-8")
                self.assertIn('<|start|>assistant<|channel|>final<|message|>" + message.content + "<|return|>', tmpl_txt)
                self.assertIn('<|start|>assistant<|channel|>final<|message|>" + message.content + "<|end|>', tmpl_txt)
                try:
                    import jinja2
                except ImportError:
                    jinja2 = None
                if jinja2 is not None:
                    env = jinja2.Environment()
                    env.filters["tojson"] = json.dumps
                    env.globals["strftime_now"] = lambda _fmt: "2026-12-03"
                    rendered = env.from_string(tmpl_txt).render(
                        messages=[
                            {"role": "system", "content": "sys"},
                            {"role": "user", "content": "hello"},
                            {"role": "assistant", "content": "first"},
                            {"role": "user", "content": "18*12?"},
                            {"role": "assistant", "content": "216"},
                        ],
                        add_generation_prompt=False,
                    )
                    self.assertIn("<|start|>assistant<|channel|>final<|message|>first<|end|>", rendered)
                    self.assertIn("<|start|>assistant<|channel|>final<|message|>216<|return|>", rendered)
            else:
                self.assertTrue(cfg["packing"], fname)
                self.assertEqual(cfg["max_length"], 8192, fname)
            if "max_steps" in cfg:
                self.assertEqual(cfg["save_strategy"], "steps", fname)
                self.assertEqual(int(cfg["max_steps"]) % int(cfg["save_steps"]), 0, fname)
            self.assertTrue(cfg["push_to_hub"], fname)
            self.assertTrue(cfg["hub_private_repo"], fname)
            self.assertTrue(str(cfg["hub_model_id"]).startswith("bberenberg/"), fname)
            if "chat_template" in cfg:
                self.assertTrue((_REPO_ROOT / cfg["chat_template"]).is_file(), f"Missing template in {fname}")
            if isinstance(cfg.get("lora_target_modules"), str):
                re.compile(cfg["lora_target_modules"])

    def test_hf_jobs_credit_guard_and_redaction(self) -> None:
        ok_payload = json.dumps(
            {
                "billingMode": "prepaid",
                "balanceUsd": 42.5,
                "balances": [{"grantId": "secret-coupon-123", "amountUsd": 42.5}],
            }
        ).encode("utf-8")
        info = hf_jobs_launch.check_hf_credits("hf_test", min_usd=8.0, fetcher=lambda _req, _t: ok_payload)
        self.assertEqual(info["billing_mode"], "prepaid")
        self.assertEqual(info["balance_usd"], 42.5)
        self.assertEqual(info["grant_count"], 1)
        self.assertNotIn("secret-coupon", json.dumps(info))

        low_payload = json.dumps({"billingMode": "prepaid", "balanceUsd": 7.99, "balances": []}).encode("utf-8")
        with self.assertRaises(RuntimeError):
            hf_jobs_launch.check_hf_credits("hf_test", min_usd=8.0, fetcher=lambda _req, _t: low_payload)

        wrong_mode = json.dumps({"billingMode": "postpaid", "balanceUsd": 100.0}).encode("utf-8")
        with self.assertRaises(RuntimeError):
            hf_jobs_launch.check_hf_credits("hf_test", min_usd=8.0, fetcher=lambda _req, _t: wrong_mode)

        def _http_err(_req: urllib.request.Request, _t: float) -> bytes:
            raise urllib.error.HTTPError(hf_jobs_launch.HF_CREDITS_URL, 401, "Unauthorized", {}, io.BytesIO(b""))

        with self.assertRaises(RuntimeError):
            hf_jobs_launch.check_hf_credits("hf_test", min_usd=8.0, fetcher=_http_err)

    def test_hf_jobs_image_cmd_and_bundle_helpers(self) -> None:
        self.assertEqual(hf_jobs_launch.resolve_sft_image("rtx-pro-6000"), hf_jobs_launch.BLACKWELL_IMAGE)
        self.assertEqual(hf_jobs_launch.resolve_sft_image("h200"), hf_jobs_launch.HOPPER_IMAGE)

        sft_no_out = hf_jobs_launch._sft_inner_script("competition/configs/qwen3.5-4b-pa-sft-v4-lora.yaml", "", [])
        self.assertNotIn("--output_dir", sft_no_out)
        self.assertIn("exec python3 -u scripts/training/sft.py", sft_no_out)

        sft_with_out = hf_jobs_launch._sft_inner_script(
            "competition/configs/qwen3.5-4b-pa-sft-v4-lora.yaml", "run1", ["--max_steps=10"]
        )
        self.assertIn("--output_dir=/outputs/run1", sft_with_out)
        self.assertIn("--max_steps=10", sft_with_out)

        cmd = hf_jobs_launch.build_hf_job_cli_cmd(
            name="job-1",
            flavor="h200",
            timeout="4h",
            image=hf_jobs_launch.HOPPER_IMAGE,
            inner_script="echo ok",
            env={"PYTHONUNBUFFERED": "1"},
            secret_names=("HF_TOKEN", "WHITECIRCLE_API_KEY"),
        )
        self.assertIn("hf://buckets/bberenberg/halo-runs:/outputs", cmd)
        self.assertIn("hf://buckets/bberenberg/jobs-artifacts:/job-bundle:ro", cmd)
        self.assertNotIn("hf_secret_value", " ".join(cmd))

        with tempfile.TemporaryDirectory() as tmp:
            fake_root = Path(tmp) / "repo"
            (fake_root / "competition" / "sub").mkdir(parents=True)
            (fake_root / "halo").mkdir()
            (fake_root / "halo" / "mod.py").write_text("x = 1\n", encoding="utf-8")
            (fake_root / "competition" / ".env").write_text("HF_TOKEN=secret\n", encoding="utf-8")
            (fake_root / "competition" / "sub" / "ok.pyc").write_bytes(b"pyc")
            tar_p = Path(tmp) / "out.tar.gz"
            stats = hf_jobs_launch.build_checkout_tarball(fake_root, tar_p)
            self.assertEqual(stats["files"], 1)
            with tarfile.open(tar_p, "r:gz") as tf:
                self.assertEqual(tf.getnames(), ["halo/mod.py"])

    def test_modal_free_evaluators_parse_args_and_inkling(self) -> None:
        args_vllm = hf_eval_all.parse_args(
            ["--model-id", "Qwen/Qwen3.5-2B", "--run-prefix", "q2b", "--run-pa720", "--run-ood160", "--run-external"]
        )
        self.assertTrue(args_vllm.run_pa720)
        self.assertTrue(args_vllm.run_ood160)
        self.assertTrue(args_vllm.run_external)
        self.assertEqual(args_vllm.ood_dataset_repo, "bberenberg/personal-assistant-ood-v1")

        args_ink = hf_eval_inkling.parse_args(
            ["--run-prefix", "ink", "--run-pa720", "--run-ood160", "--run-external", "--bfcl-workers", "4"]
        )
        self.assertTrue(args_ink.run_pa720)
        self.assertTrue(args_ink.run_ood160)
        self.assertTrue(args_ink.run_external)
        self.assertEqual(args_ink.bfcl_workers, 4)
        self.assertEqual(args_ink.ood_dataset_repo, "bberenberg/personal-assistant-ood-v1")
        content, tcs = hf_eval_inkling.parse_inkling_generation("<|message_model|><|content_text|>OK<|end_message|>")
        self.assertEqual((content, tcs), ("OK", []))
        chat_resp = hf_eval_inkling._format_inkling_chat_response(
            '<|message_model|>search<|content_invoke_tool_json|>{"name":"search","args":{"q":"hi"}}<|end_message|>'
        )
        self.assertEqual(chat_resp["choices"][0]["message"]["content"], "")
        self.assertEqual(chat_resp["choices"][0]["message"]["tool_calls"][0]["function"]["name"], "search")

    def test_vllm_tensor_parallel_and_grpo_rollout_core(self) -> None:
        cmd_tp1 = build_vllm_cmd("org/model", profile="qwen3_5")
        self.assertNotIn("--tensor-parallel-size", cmd_tp1)
        cmd_tp2 = build_vllm_cmd("org/model", profile="muse_glimmer", tensor_parallel_size=2)
        tp_idx = cmd_tp2.index("--tensor-parallel-size")
        self.assertEqual(cmd_tp2[tp_idx + 1], "2")
        with self.assertRaises(ValueError):
            build_vllm_cmd("org/model", profile="qwen3_5", tensor_parallel_size=0)

        eval_tp2 = hf_eval_all.parse_args(
            ["--model-id", "meta-models/Muse-Glimmer-30B", "--run-prefix", "mg", "--tensor-parallel-size", "2"]
        )
        self.assertEqual(eval_tp2.tensor_parallel_size, 2)

        core_src = Path(grpo_rollout_core.__file__).read_text(encoding="utf-8")
        tree = ast.parse(core_src)
        imported = {
            node.module
            for node in ast.walk(tree)
            if isinstance(node, ast.ImportFrom) and node.module is not None
        } | {
            alias.name
            for node in ast.walk(tree)
            if isinstance(node, ast.Import)
            for alias in node.names
        }
        self.assertFalse(any(mod == "modal" or mod.startswith("modal.") for mod in imported))
        roll_args = grpo_rollout_core.parse_args(
            [
                "--profile",
                "qwen3_5",
                "--model-id",
                "Qwen/Qwen3.5-4B",
                "--output-dataset-repo",
                "bberenberg/ds",
                "--report-name",
                "rep",
                "--tensor-parallel-size",
                "2",
            ]
        )
        self.assertEqual(roll_args.tensor_parallel_size, 2)
        self.assertTrue(roll_args.branch_post_tool)

    def test_gpt_oss_sft_template_handles_arrow_none_tool_calls(self) -> None:
        try:
            import jinja2
        except ImportError:
            self.skipTest("jinja2 unavailable")
        tmpl_txt = (_REPO_ROOT / "jinja-templates/gpt-oss/gpt-oss-harmony-sft.jinja").read_text(encoding="utf-8")
        env = jinja2.Environment()
        env.filters["tojson"] = json.dumps
        env.globals["strftime_now"] = lambda _fmt: "2026-12-03"
        env.globals["raise_exception"] = lambda msg: (_ for _ in ()).throw(ValueError(msg))
        rows = grpo_rollout_core._normalize_grpo_rows(
            [
                {
                    "prompt": [
                        {"role": "system", "content": "sys"},
                        {"role": "user", "content": "u"},
                    ],
                    "completions": [
                        [{"role": "assistant", "content": "plain reply"}],
                        [
                            {
                                "role": "assistant",
                                "content": "",
                                "tool_calls": [
                                    {"id": "c1", "type": "function", "function": {"name": "get_x", "arguments": "{}"}}
                                ],
                            }
                        ],
                    ],
                    "rewards": [1.0, 0.2],
                    "tools": "[]",
                }
            ]
        )
        pt = env.from_string(tmpl_txt).render(messages=rows[0]["prompt"], add_generation_prompt=False)
        ft = env.from_string(tmpl_txt).render(
            messages=rows[0]["prompt"] + rows[0]["completions"][0], add_generation_prompt=False
        )
        self.assertTrue(ft.startswith(pt))
        self.assertIn("<|start|>assistant<|channel|>final<|message|>plain reply<|return|>", ft)

    def test_aws_sagemaker_launch_and_runner_helpers(self) -> None:
        self.assertLessEqual(len(aws_sagemaker_launch.BOOTSTRAP_CMD), 256)
        jname = aws_sagemaker_launch.sanitize_job_name("qwen3.5_4b.pa-grpo-v4!", now_utc=1764790000)
        self.assertRegex(jname, r"^[a-zA-Z0-9](-*[a-zA-Z0-9]){0,62}$")
        self.assertLessEqual(len(jname), 63)

        with tempfile.TemporaryDirectory() as tmp:
            fake_root = Path(tmp) / "repo"
            (fake_root / "halo").mkdir(parents=True)
            (fake_root / "competition").mkdir(parents=True)
            (fake_root / "halo" / "ok.py").write_text("x = 1\n", encoding="utf-8")
            (fake_root / "competition" / ".env").write_text("SECRET=1\n", encoding="utf-8")
            (fake_root / "competition" / "trace.jsonl").write_text("{}\n", encoding="utf-8")
            (fake_root / "competition" / "w.safetensors").write_bytes(b"123")
            tar_p = Path(tmp) / "repo.tar.gz"
            stats = aws_sagemaker_launch.build_checkout_tarball(fake_root, tar_p)
            self.assertEqual(stats["files"], 1)
            with tarfile.open(tar_p, "r:gz") as tf:
                self.assertEqual(tf.getnames(), ["halo/ok.py"])

        req = aws_sagemaker_launch.build_training_job_request(
            job_name="halo-test-job",
            image_uri="123456789012.dkr.ecr.us-east-1.amazonaws.com/halo-blackwell:1.3.0",
            role_arn="arn:aws:iam::123456789012:role/halo-sagemaker-exec-role",
            bucket="halo-comp-staging-abcd1234",
            instance_type="ml.g7e.12xlarge",
            volume_gb=300,
            max_runtime_s=7200,
            spot=True,
            env={"HF_TOKEN": "hf_secret_abc", "WHITECIRCLE_API_KEY": "wc_secret_xyz", "PYTHONUNBUFFERED": "1"},
        )
        self.assertEqual(req["StoppingCondition"]["MaxWaitTimeInSeconds"], 10800)
        self.assertTrue(req["EnableManagedSpotTraining"])
        red = aws_sagemaker_launch.redact_training_request(req)
        dumped = json.dumps(red)
        self.assertNotIn("123456789012", dumped)
        self.assertNotIn("hf_secret_abc", dumped)
        self.assertNotIn("wc_secret_xyz", dumped)

        cmd_multi = sagemaker_runner._launch_halo_cmd(
            Path("/opt/ml/scratch/repo/scripts/training/sft.py"),
            config="competition/configs/gemma4-26b-a4b-pa-sft-v4-lora.yaml",
            output_dir=Path("/opt/ml/scratch/out"),
            nproc=2,
            extra_args=["--max_steps=600"],
        )
        self.assertEqual(cmd_multi[:3], ["torchrun", "--standalone", "--nproc_per_node=2"])
        self.assertIsInstance(sagemaker_runner.select_largest_scratch_dir(), Path)

        b_east1 = aws_sagemaker_launch.derive_bucket_name("123456789012", "us-east-1")
        b_east2 = aws_sagemaker_launch.derive_bucket_name("123456789012", "us-east-2")
        self.assertRegex(b_east1, r"^halo-comp-staging-[0-9a-f]{8}$")
        self.assertEqual(b_east2, f"{b_east1}-us-east-2")
        self.assertNotIn("123456789012", b_east1)

        tear_args = aws_sagemaker_launch.parse_args(["--region", "us-east-2", "teardown", "--yes", "--include-iam"])
        self.assertEqual(tear_args.cmd, "teardown")
        self.assertEqual(tear_args.region, "us-east-2")
        self.assertTrue(tear_args.yes)
        self.assertTrue(tear_args.include_iam)

        sft_env_args = aws_sagemaker_launch.parse_args(
            ["sft", "--name", "gemma4-sft", "--config", "c.yaml", "--env", "HALO_FLEX_SLIDING=0", "--dry-run"]
        )
        self.assertEqual(sft_env_args.env, ["HALO_FLEX_SLIDING=0"])
        buf = io.StringIO()
        with patch("sys.stdout", buf):
            aws_sagemaker_launch._submit_sagemaker_task(
                args=sft_env_args,
                mode="sft",
                task_payload={"mode": "sft", "config": "c.yaml", "nproc": 1, "extra_args": []},
                repo_name=aws_sagemaker_launch.ECR_BLACKWELL_REPO,
                repo_tag=aws_sagemaker_launch.ECR_BLACKWELL_TAG,
                default_volume_gb=250,
            )
        dry = json.loads(buf.getvalue())
        self.assertEqual(dry["request"]["Environment"]["HALO_FLEX_SLIDING"], "0")

        es_args = aws_sagemaker_launch.parse_args(
            [
                "eval-standalone",
                "--name",
                "smoke-es",
                "--model-id",
                "Qwen/Qwen3.5-4B",
                "--backend",
                "auto",
                "--seed",
                "202601",
                "--max-episodes",
                "4",
                "--no-tokens",
                "--dry-run",
            ]
        )
        self.assertEqual(es_args.cmd, "eval-standalone")
        self.assertEqual(es_args.backend, "auto")
        self.assertEqual(es_args.max_episodes, 4)
        self.assertTrue(es_args.no_tokens)

        spec = aws_sagemaker_launch.build_env_grpo_buildspec(
            region="us-east-1",
            env_grpo_uri="123456789012.dkr.ecr.us-east-1.amazonaws.com/halo-env-grpo:1.3.0",
        )
        parsed_spec = yaml.safe_load(spec)
        self.assertEqual(parsed_spec["version"], 0.2)
        ast.parse(aws_sagemaker_launch._HALO_VLLM_SERVE_SCRIPT)
        self.assertTrue(aws_sagemaker_launch._HALO_VLLM_SERVE_SCRIPT.startswith("#!/usr/bin/env python3\n"))
        self.assertIn("base64.b64decode", spec)
        self.assertIn("IMAGE_LAYERS", spec)

        import base64 as _b64

        b64_matches = re.findall(r"b64decode\('([A-Za-z0-9+/=]+)'\)", spec)
        self.assertEqual(len(b64_matches), 2)
        df_text = _b64.b64decode(b64_matches[1]).decode("utf-8")
        stage1_part = df_text.split(f"FROM {aws_sagemaker_launch.PUBLIC_BLACKWELL_IMAGE}", 1)[1]
        stage1_cmds = [ln.strip() for ln in stage1_part.splitlines() if re.match(r"^(COPY|RUN|ADD)\b", ln.strip())]
        self.assertLessEqual(len(stage1_cmds), 2, stage1_cmds)

        egrpo_args = aws_sagemaker_launch.parse_args(
            [
                "env-grpo",
                "--name",
                "m14b-env",
                "--config",
                "competition/configs/m.yaml",
                "--base-id",
                "mistralai/Ministral-3-14B-Instruct-2512-BF16",
                "--lora-id",
                "bberenberg/ministral3-14b-pa-sft-v1-lora",
                "--profile",
                "ministral3",
                "--spot",
                "--dry-run",
            ]
        )
        self.assertEqual(egrpo_args.cmd, "env-grpo")
        self.assertEqual(egrpo_args.instance_type, "ml.g7e.12xlarge")
        self.assertEqual(egrpo_args.vllm_cuda_devices, "3")
        self.assertEqual(egrpo_args.trainer_cuda_devices, "0,1,2")

        vllm_srv_cmd = sagemaker_runner._build_halo_vllm_serve_cmd(
            "/opt/ml/scratch/sft-merged",
            profile="ministral3",
            max_model_len=32768,
        )
        self.assertEqual(vllm_srv_cmd[0], "/usr/local/bin/halo-vllm-serve")
        self.assertIn("--return-tokens-as-token-ids", vllm_srv_cmd)
        self.assertIn("processed_logprobs", vllm_srv_cmd)
        self.assertNotIn("--moe-backend", vllm_srv_cmd)
        len_idx = vllm_srv_cmd.index("--max-model-len")
        self.assertEqual(vllm_srv_cmd[len_idx + 1], "16384")

        vllm_g4_cmd = sagemaker_runner._build_halo_vllm_serve_cmd(
            "/opt/ml/scratch/sft-merged",
            profile="gemma4",
            max_model_len=16384,
        )
        self.assertIn("--moe-backend", vllm_g4_cmd)

    def test_env_grpo_launches_vllm_serve_with_safepath_outside_repo_root(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_path = Path(tmp)
            fake_root = tmp_path / "repo"
            scratch = tmp_path / "scratch"
            out_dir = tmp_path / "outputs"
            script_path = fake_root / "competition" / "personal_assistant" / "train_env_grpo.py"
            script_path.parent.mkdir(parents=True)
            script_path.write_text("print('stub')\n", encoding="utf-8")

            captured_popen: dict[str, object] = {}

            class _FakeProc:
                pid = 99999

            def _fake_popen(cmd, **kwargs):
                captured_popen["cmd"] = cmd
                captured_popen["kwargs"] = kwargs
                return _FakeProc()

            with (
                patch.object(sagemaker_runner, "_log_diagnostics", return_value=None),
                patch.object(sagemaker_runner, "_maybe_merge_lora_to_scratch", return_value="/tmp/merged"),
                patch.object(sagemaker_runner.subprocess, "Popen", side_effect=_fake_popen),
                patch.object(sagemaker_runner, "_wait_for_local_vllm_health", return_value=None),
                patch.object(sagemaker_runner, "_run_checked", return_value=1.5),
                patch.object(sagemaker_runner, "_terminate_process_group", return_value=None),
            ):
                sagemaker_runner.execute_task(
                    {
                        "mode": "env-grpo",
                        "base_id": "Qwen/Qwen3.5-4B",
                        "lora_id": "bberenberg/lora",
                        "profile": "qwen3_5",
                        "config": "competition/configs/qwen3.5-4b-pa-env-grpo-v3-lora.yaml",
                        "vllm_cuda_devices": "3",
                        "trainer_cuda_devices": "0,1,2",
                        "max_model_len": 16384,
                    },
                    repo_root=fake_root,
                    scratch=scratch,
                    output_data_dir=out_dir,
                )

            popen_kwargs = captured_popen["kwargs"]
            assert isinstance(popen_kwargs, dict)
            vllm_cwd = Path(str(popen_kwargs["cwd"]))
            self.assertEqual(vllm_cwd.name, "vllm-cwd")
            self.assertTrue(vllm_cwd.is_dir())
            self.assertNotEqual(vllm_cwd.resolve(), fake_root.resolve())
            vllm_env = popen_kwargs["env"]
            assert isinstance(vllm_env, dict)
            self.assertEqual(vllm_env.get("PYTHONSAFEPATH"), "1")
            self.assertEqual(vllm_env.get("PYTHONPATH"), "/opt/vllm_patches:/opt/nccl_compat")

    def test_all_seven_grpo_v4_configs_are_valid_and_private(self) -> None:
        for fname, is_moe in _EXPECTED_GRPO_V4_CONFIGS.items():
            cfg_path = _CONFIGS_DIR / fname
            self.assertTrue(cfg_path.is_file(), f"Missing GRPO config: {cfg_path}")
            cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
            self.assertTrue(cfg["push_to_hub"], fname)
            self.assertTrue(cfg["hub_private_repo"], fname)
            self.assertEqual(cfg["report_to"], "none", fname)
            self.assertEqual(cfg["loss_type"], "dapo", fname)
            self.assertEqual(cfg["advantage_method"], "z_norm", fname)
            self.assertTrue(cfg["use_chunked_grpo_logprobs"], fname)
            self.assertTrue(cfg["drop_degenerate_groups"], fname)
            self.assertFalse(cfg["generate_eval_examples"], fname)
            self.assertEqual(cfg["tools_field"], "tools", fname)
            self.assertTrue(str(cfg["hub_model_id"]).startswith("bberenberg/"), fname)
            if is_moe:
                self.assertEqual(cfg["moe_balancing"], "none", fname)
                self.assertEqual(cfg["expert_parallel_size"], 1, fname)
            if fname == "gpt-oss-20b-pa-offline-grpo-v4-lora.yaml":
                self.assertEqual(cfg["attn_implementation"], "flex_attention", fname)
                self.assertFalse(cfg["reset_sinks"], fname)
            else:
                self.assertEqual(cfg["attn_implementation"], "sdpa", fname)
            if "chat_template" in cfg:
                self.assertTrue((_REPO_ROOT / cfg["chat_template"]).is_file(), fname)
            if isinstance(cfg.get("lora_target_modules"), str):
                re.compile(cfg["lora_target_modules"])

    def test_env_grpo_configs_and_whitecircle_rewards_valid(self) -> None:
        wc_cfg = yaml.safe_load((_CONFIGS_DIR / "whitecircle-rewards.yaml").read_text(encoding="utf-8"))
        terms = wc_cfg["rewards"]
        self.assertEqual(len(terms), 3)
        for term in terms[1:]:
            self.assertEqual(term["source"], "whitecircle")
            self.assertEqual(term["view"], "full")
            self.assertEqual(term["allow_unjudged"], ["tool"])
            self.assertEqual(term["on_error"], "neutral")
            self.assertEqual(term["max_concurrency"], 2)

        expected_env_cfgs = {
            "qwen3.5-4b-pa-env-grpo-v3-lora.yaml": (False, "bberenberg/qwen35-4b-pa-env-grpo-v3-lora"),
            "ministral3-14b-pa-env-grpo-v2-lora.yaml": (True, "bberenberg/ministral3-14b-pa-env-grpo-v2-lora"),
        }
        for fname, (thinking, hub_id) in expected_env_cfgs.items():
            cfg_path = _CONFIGS_DIR / fname
            self.assertTrue(cfg_path.is_file(), fname)
            cfg = yaml.safe_load(cfg_path.read_text(encoding="utf-8"))
            self.assertEqual(cfg["environment_type"], "personal_assistant", fname)
            self.assertEqual(cfg["rollout_thinking"], thinking, fname)
            self.assertEqual(cfg["hub_model_id"], hub_id, fname)
            self.assertTrue(cfg["push_to_hub"], fname)
            self.assertTrue(cfg["hub_private_repo"], fname)
            self.assertEqual(cfg["report_to"], "none", fname)
            self.assertNotIn("text_only_model", cfg, fname)
            self.assertNotIn("max_completion_length", cfg, fname)
            self.assertEqual(cfg["dataset"], ["bberenberg/personal-assistant-env-rl-v1"], fname)
            self.assertEqual(len(cfg["rewards"]), 3, fname)
            if "chat_template" in cfg:
                self.assertTrue((_REPO_ROOT / cfg["chat_template"]).is_file(), fname)
            re.compile(cfg["lora_target_modules"])

    def test_max_model_len_plumbing_across_lora_merge_eval_and_sagemaker(self) -> None:
        cmd_default = build_vllm_cmd("org/model", profile="gemma4")
        idx_def = cmd_default.index("--max-model-len")
        self.assertEqual(cmd_default[idx_def + 1], "16384")

        cmd_24k = build_vllm_cmd("org/model", profile="gemma4", max_model_len=24576)
        idx_24k = cmd_24k.index("--max-model-len")
        self.assertEqual(cmd_24k[idx_24k + 1], "24576")

        with self.assertRaises(ValueError):
            build_vllm_cmd("org/model", profile="gemma4", max_model_len=512)

        hf_args = hf_eval_all.parse_args(
            [
                "--model-id",
                "google/gemma-4-26B-A4B-it",
                "--profile",
                "gemma4",
                "--run-prefix",
                "g4-ood24k",
                "--run-ood160",
                "--max-model-len",
                "24576",
            ]
        )
        self.assertEqual(hf_args.max_model_len, 24576)

        sm_args = aws_sagemaker_launch.parse_args(
            [
                "eval",
                "--name",
                "g4-ood24k",
                "--profile",
                "gemma4",
                "--model-id",
                "google/gemma-4-26B-A4B-it",
                "--run-prefix",
                "g4-ood24k",
                "--run-ood160",
                "--max-model-len",
                "24576",
                "--dry-run",
            ]
        )
        self.assertEqual(sm_args.max_model_len, 24576)
        with patch("sys.stdout", io.StringIO()) as cap_out:
            aws_sagemaker_launch.main(
                [
                    "eval",
                    "--name",
                    "g4-ood24k",
                    "--profile",
                    "gemma4",
                    "--model-id",
                    "google/gemma-4-26B-A4B-it",
                    "--run-prefix",
                    "g4-ood24k",
                    "--run-ood160",
                    "--max-model-len",
                    "24576",
                    "--dry-run",
                ]
            )
            dry_eval = json.loads(cap_out.getvalue())
        self.assertIn("--max-model-len", dry_eval["task"]["args"])
        mml_idx = dry_eval["task"]["args"].index("--max-model-len")
        self.assertEqual(dry_eval["task"]["args"][mml_idx + 1], "24576")


if __name__ == "__main__":
    unittest.main()
