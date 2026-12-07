#!/usr/bin/env python3
"""Unit tests for Google Colab Halo runner command construction, CUDA selection, and exec args."""

from __future__ import annotations

import ast
from pathlib import Path
import subprocess
import unittest
from unittest.mock import patch

from competition.personal_assistant import colab_runner


class ColabRunnerTests(unittest.TestCase):
    def test_select_torch_index_url_and_cuda_parsing(self) -> None:
        self.assertEqual(colab_runner.select_torch_index_url((13, 0)), "https://download.pytorch.org/whl/cu130")
        self.assertEqual(colab_runner.select_torch_index_url((13, 2)), "https://download.pytorch.org/whl/cu130")
        self.assertEqual(colab_runner.select_torch_index_url((12, 8)), "https://download.pytorch.org/whl/cu128")
        self.assertEqual(colab_runner.select_torch_index_url((12, 9)), "https://download.pytorch.org/whl/cu128")
        self.assertEqual(colab_runner.select_torch_index_url((12, 6)), "https://download.pytorch.org/whl/cu126")
        self.assertEqual(colab_runner.select_torch_index_url((12, 4)), "https://download.pytorch.org/whl/cu126")

        sample_smi = "| NVIDIA-SMI 570.124.06     Driver Version: 570.124.06     CUDA Version: 12.8     |"
        self.assertEqual(colab_runner.parse_cuda_version(sample_smi), (12, 8))
        with self.assertRaises(ValueError):
            colab_runner.parse_cuda_version("no cuda version")

    def test_build_remote_task_command_all_modes(self) -> None:
        repo = Path("/content/repo")
        scratch = Path("/content/scratch")
        out = Path("/content/jobs/job1/out")
        halo_venv = Path("/content/venvs/halo")
        vllm_venv = Path("/content/venvs/vllm")

        sft_cmd, sft_env = colab_runner.build_remote_task_command(
            {"mode": "sft", "config": "competition/configs/qwen3.5-4b-pa-sft-v7-lora.yaml", "nproc": 1},
            repo_dir=repo,
            scratch_dir=scratch,
            out_dir=out,
            halo_venv=halo_venv,
            vllm_venv=vllm_venv,
        )
        self.assertEqual(
            sft_cmd,
            [
                "/content/venvs/halo/bin/python",
                "-u",
                "/content/repo/scripts/training/sft.py",
                "competition/configs/qwen3.5-4b-pa-sft-v7-lora.yaml",
                "--output_dir=/content/scratch/out",
            ],
        )
        self.assertTrue(sft_env["PATH"].startswith("/content/venvs/halo/bin:"))
        self.assertEqual(sft_env["PYTHONPATH"], "/content/repo")
        self.assertEqual(sft_env["HF_HOME"], "/content/scratch/hf")
        self.assertEqual(sft_env["TMPDIR"], "/content/scratch/tmp")

        grpo_task = {
            "mode": "grpo",
            "config": "competition/configs/qwen3.5-4b-pa-offline-grpo-v7-lora.yaml",
            "base_id": "Qwen/Qwen3.5-4B",
            "lora_id": "bberenberg/qwen35-4b-pa-sft-v7-lora",
            "extra_args": ["--gradient_accumulation_steps=4"],
        }
        merge_cmd, merge_env = colab_runner.build_remote_merge_command(
            grpo_task, repo_dir=repo, scratch_dir=scratch, halo_venv=halo_venv
        )
        self.assertEqual(
            merge_cmd,
            [
                "/content/venvs/halo/bin/python",
                "-u",
                "-m",
                "competition.personal_assistant.lora_merge",
                "--base-id",
                "Qwen/Qwen3.5-4B",
                "--lora-id",
                "bberenberg/qwen35-4b-pa-sft-v7-lora",
                "--out-dir",
                "/content/scratch/sft-merged",
                "--device",
                "cuda",
            ],
        )
        self.assertTrue(merge_env["PATH"].startswith("/content/venvs/halo/bin:"))

        grpo_cmd, grpo_env = colab_runner.build_remote_task_command(
            grpo_task,
            repo_dir=repo,
            scratch_dir=scratch,
            out_dir=out,
            halo_venv=halo_venv,
            vllm_venv=vllm_venv,
        )
        self.assertEqual(
            grpo_cmd,
            [
                "/content/venvs/halo/bin/python",
                "-u",
                "/content/repo/scripts/training/grpo/offline.py",
                "competition/configs/qwen3.5-4b-pa-offline-grpo-v7-lora.yaml",
                "--output_dir=/content/scratch/out",
                "--model_name_or_path=/content/scratch/sft-merged",
                "--gradient_accumulation_steps=4",
            ],
        )
        self.assertTrue(grpo_env["PATH"].startswith("/content/venvs/halo/bin:"))

        rollout_cmd, rollout_env = colab_runner.build_remote_task_command(
            {"mode": "rollout", "args": ["--profile", "qwen3_5", "--prompt-preset", "v2_wide"]},
            repo_dir=repo,
            scratch_dir=scratch,
            out_dir=out,
            halo_venv=halo_venv,
            vllm_venv=vllm_venv,
        )
        self.assertEqual(
            rollout_cmd,
            [
                "/content/venvs/vllm/bin/python",
                "-u",
                "-m",
                "competition.personal_assistant.grpo_rollout_core",
                "--work-dir",
                "/content/scratch/work",
                "--out-dir",
                "/content/jobs/job1/out",
                "--env-file",
                "",
                "--profile",
                "qwen3_5",
                "--prompt-preset",
                "v2_wide",
            ],
        )
        self.assertTrue(rollout_env["PATH"].startswith("/content/venvs/vllm/bin:"))

        eval_cmd, eval_env = colab_runner.build_remote_task_command(
            {"mode": "eval", "args": ["--profile", "ministral3", "--run-pa720"]},
            repo_dir=repo,
            scratch_dir=scratch,
            out_dir=out,
            halo_venv=halo_venv,
            vllm_venv=vllm_venv,
        )
        self.assertEqual(
            eval_cmd,
            [
                "/content/venvs/vllm/bin/python",
                "-u",
                "-m",
                "competition.personal_assistant.hf_eval_all",
                "--work-dir",
                "/content/scratch/work",
                "--out-dir",
                "/content/jobs/job1/out",
                "--env-file",
                "",
                "--profile",
                "ministral3",
                "--run-pa720",
            ],
        )
        self.assertTrue(eval_env["PATH"].startswith("/content/venvs/vllm/bin:"))

    def test_build_colab_exec_cmd_and_launch_cli(self) -> None:
        exec_cmd = colab_runner.build_colab_exec_cmd(
            "halo-q4b",
            Path("/tmp/run.py"),
            env_vars={"WHITECIRCLE_API_KEY": "wc_test", "HF_TOKEN": "hf_test"},
            timeout=0,
        )
        self.assertEqual(
            exec_cmd,
            [
                "colab",
                "exec",
                "-s",
                "halo-q4b",
                "--timeout",
                "0",
                "--env",
                "HF_TOKEN=hf_test",
                "--env",
                "WHITECIRCLE_API_KEY=wc_test",
                "-f",
                "/tmp/run.py",
            ],
        )

        parsed = colab_runner.parse_args(
            [
                "launch",
                "--session",
                "halo-q4b",
                "--job-name",
                "q4b-sft-v7-eval",
                "--mode",
                "eval",
                "--",
                "--model-id",
                "Qwen/Qwen3.5-4B",
                "--run-pa720",
            ]
        )
        self.assertEqual(parsed.command, "launch")
        self.assertEqual(parsed.session, "halo-q4b")
        self.assertEqual(parsed.mode, "eval")
        self.assertEqual(parsed.task_args, ["--", "--model-id", "Qwen/Qwen3.5-4B", "--run-pa720"])

    def test_generated_remote_scripts_parse_and_probe_failover(self) -> None:
        for env_name in ("halo", "vllm"):
            src = colab_runner._bootstrap_worker_script(
                env_name=env_name,
                with_causal_conv1d=(env_name == "halo"),
                job_dir=Path(f"/content/jobs/bootstrap-{env_name}"),
                halo_venv=Path("/content/venvs/halo"),
                vllm_venv=Path("/content/venvs/vllm"),
                repo_dir=Path("/content/repo"),
            )
            ast.parse(src)

        worker_src = colab_runner._build_remote_worker_source(
            {
                "job_name": "q4b-sft-v7",
                "mode": "sft",
                "job_dir": "/content/jobs/q4b-sft-v7",
                "out_dir": "/content/jobs/q4b-sft-v7/out",
                "scratch_dir": "/content/scratch",
                "repo_dir": "/content/repo",
                "task_cmd": ["/content/venvs/halo/bin/python", "-u", "/content/repo/scripts/training/sft.py", "cfg.yaml"],
                "task_env": {"PYTHONPATH": "/content/repo"},
                "merge_cmd": None,
                "merge_env": None,
            }
        )
        ast.parse(worker_src)

        self.assertEqual(
            colab_runner.probe_gpu_attempts(["G4", "A100", "H100", "L4"]),
            [("G4", False), ("A100", True), ("A100", False), ("H100", False), ("L4", False)],
        )

        calls: list[tuple[list[str], float | None]] = []

        def fake_run(cmd, **kwargs):
            if cmd[:2] == ["colab", "new"]:
                calls.append((list(cmd), kwargs.get("timeout")))
                if "G4" in cmd:
                    raise subprocess.TimeoutExpired(cmd=cmd, timeout=60.0)
                if "--high-mem" in cmd:
                    return subprocess.CompletedProcess(cmd, 1, stdout="", stderr="no high mem")
                return subprocess.CompletedProcess(cmd, 0, stdout="ok", stderr="")
            if cmd[:2] == ["colab", "usage"]:
                return subprocess.CompletedProcess(cmd, 0, stdout="Current balance: 2660", stderr="")
            raise AssertionError(f"Unexpected subprocess.run: {cmd}")

        with (
            patch.object(colab_runner.subprocess, "run", side_effect=fake_run),
            patch.object(
                colab_runner,
                "_run_colab_script",
                return_value=subprocess.CompletedProcess(["colab", "exec"], 0, stdout='{"gpu_query": "A100"}', stderr=""),
            ),
        ):
            parsed_probe = colab_runner.parse_args(["probe", "--session", "halo-q4b", "--assign-timeout", "45"])
            colab_runner._cmd_probe(parsed_probe)

        self.assertEqual(
            calls,
            [
                (["colab", "new", "-s", "halo-q4b", "--gpu", "G4"], 45.0),
                (["colab", "new", "-s", "halo-q4b", "--gpu", "A100", "--high-mem"], 45.0),
                (["colab", "new", "-s", "halo-q4b", "--gpu", "A100"], 45.0),
            ],
        )


if __name__ == "__main__":
    unittest.main()
