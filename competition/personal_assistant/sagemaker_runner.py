#!/usr/bin/env python3
"""In-container SageMaker entrypoint executing Halo SFT/GRPO or vLLM/Inkling PA tasks on /opt/ml/scratch."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any

DEFAULT_TASK_PATH = Path("/opt/ml/input/data/task/task.json")
DEFAULT_SCRATCH_DIR = Path("/opt/ml/scratch")
DEFAULT_TMP_SCRATCH_DIR = Path("/tmp/halo-sm-scratch")
DEFAULT_OUTPUT_DATA_DIR = Path("/opt/ml/output/data")


def _free_bytes_for_candidate(path: Path) -> int:
    probe = path
    while not probe.exists() and probe != probe.parent:
        probe = probe.parent
    try:
        return int(shutil.disk_usage(probe).free)
    except OSError:
        return -1


def select_largest_scratch_dir(
    candidates: tuple[Path, ...] = (DEFAULT_SCRATCH_DIR, DEFAULT_TMP_SCRATCH_DIR),
) -> Path:
    """Pick the candidate scratch directory located on the mount with the most free bytes."""
    env_override = os.environ.get("HALO_SM_SCRATCH", "").strip()
    if env_override:
        return Path(env_override)
    return max(candidates, key=_free_bytes_for_candidate)


def _resolve_repo_root() -> Path:
    here_repo = Path(__file__).resolve().parents[2]
    if (here_repo / "competition").is_dir():
        return here_repo
    return Path.cwd()


def _resolve_halo_script(repo_root: Path, rel_script: str) -> Path:
    candidates = (
        repo_root / rel_script,
        Path("/workspace") / rel_script,
        Path("/opt/halo") / rel_script,
        Path("/app") / rel_script,
    )
    for cand in candidates:
        if cand.is_file():
            return cand
    raise FileNotFoundError(
        f"Could not locate Halo training script {rel_script!r}; tried {[str(c) for c in candidates]}"
    )


def _configure_scratch_env(repo_root: Path, scratch: Path) -> dict[str, str]:
    hf_dir = scratch / "hf"
    tmp_dir = scratch / "tmp"
    out_dir = scratch / "out"
    work_dir = scratch / "work"
    merged_dir = scratch / "sft-merged"
    for p in (hf_dir, hf_dir / "hub", hf_dir / "datasets", tmp_dir, out_dir, work_dir, merged_dir):
        p.mkdir(parents=True, exist_ok=True)

    env = dict(os.environ)
    env["HF_HOME"] = str(hf_dir)
    env["HF_HUB_CACHE"] = str(hf_dir / "hub")
    env["HUGGINGFACE_HUB_CACHE"] = str(hf_dir / "hub")
    env["HF_DATASETS_CACHE"] = str(hf_dir / "datasets")
    env["TMPDIR"] = str(tmp_dir)
    env["PYTORCH_CUDA_ALLOC_CONF"] = "expandable_segments:True"
    env["TOKENIZERS_PARALLELISM"] = "false"
    env["PYTHONUNBUFFERED"] = "1"
    prev_py = env.get("PYTHONPATH", "").strip()
    env["PYTHONPATH"] = f"{repo_root}:{prev_py}" if prev_py else str(repo_root)
    return env


def _cleanup_scratch(scratch: Path) -> None:
    for sub in ("hf", "sft-merged", "out", "work", "tmp"):
        target = scratch / sub
        if target.exists():
            shutil.rmtree(target, ignore_errors=True)


def _run_checked(cmd: list[str], *, cwd: Path, env: dict[str, str], label: str) -> float:
    print(f"[sagemaker-runner] starting {label}: {' '.join(cmd)}", flush=True)
    t0 = time.monotonic()
    subprocess.run(cmd, cwd=str(cwd), env=env, check=True)
    elapsed = round(time.monotonic() - t0, 2)
    print(f"[sagemaker-runner] completed {label} in {elapsed}s", flush=True)
    return elapsed


def _log_diagnostics() -> None:
    for cmd in (["nvidia-smi", "-L"], ["df", "-h", "/", "/tmp", "/opt/ml"]):
        res = subprocess.run(cmd, capture_output=True, text=True, check=False)
        out = (res.stdout or res.stderr or "").strip()
        if out:
            print(f"[sagemaker-runner] $ {' '.join(cmd)}\n{out}", flush=True)


def _launch_halo_cmd(script_path: Path, *, config: str, output_dir: Path, nproc: int, extra_args: list[str]) -> list[str]:
    if nproc > 1:
        head = ["torchrun", "--standalone", f"--nproc_per_node={int(nproc)}"]
    else:
        head = [sys.executable, "-u"]
    return [*head, str(script_path), config, f"--output_dir={output_dir}", *extra_args]


def execute_task(
    task: dict[str, Any],
    *,
    repo_root: Path | None = None,
    scratch: Path = DEFAULT_SCRATCH_DIR,
    output_data_dir: Path = DEFAULT_OUTPUT_DATA_DIR,
) -> dict[str, Any]:
    """Execute one SageMaker task specification and persist summary JSON into ``output_data_dir``."""
    root = repo_root or _resolve_repo_root()
    scratch.mkdir(parents=True, exist_ok=True)
    output_data_dir.mkdir(parents=True, exist_ok=True)
    env = _configure_scratch_env(root, scratch)
    mode = str(task["mode"])
    timings: dict[str, float] = {}

    _log_diagnostics()
    try:
        if mode == "sft":
            script = _resolve_halo_script(root, "scripts/training/sft.py")
            nproc = int(task.get("nproc") or 1)
            extra = [str(x) for x in (task.get("extra_args") or ())]
            cmd = _launch_halo_cmd(
                script,
                config=str(task["config"]),
                output_dir=scratch / "out",
                nproc=nproc,
                extra_args=extra,
            )
            timings["sft"] = _run_checked(cmd, cwd=root, env=env, label="sft")
        elif mode == "grpo":
            script = _resolve_halo_script(root, "scripts/training/grpo/offline.py")
            base_id = str(task["base_id"])
            lora_id = str(task.get("lora_id") or "").strip()
            model_path_arg = base_id
            if lora_id:
                merged_dir = scratch / "sft-merged"
                merge_cmd = [
                    sys.executable,
                    "-u",
                    "-m",
                    "competition.personal_assistant.lora_merge",
                    "--base-id",
                    base_id,
                    "--lora-id",
                    lora_id,
                    "--out-dir",
                    str(merged_dir),
                    "--device",
                    "cuda",
                ]
                timings["lora_merge"] = _run_checked(merge_cmd, cwd=root, env=env, label="lora_merge")
                model_path_arg = str(merged_dir)

            nproc = int(task.get("nproc") or 1)
            extra = [f"--model_name_or_path={model_path_arg}", *(str(x) for x in (task.get("extra_args") or ()))]
            cmd = _launch_halo_cmd(
                script,
                config=str(task["config"]),
                output_dir=scratch / "out",
                nproc=nproc,
                extra_args=extra,
            )
            timings["grpo"] = _run_checked(cmd, cwd=root, env=env, label="offline_grpo")
        elif mode == "rollout":
            cli_args = [str(x) for x in (task.get("args") or ())]
            cmd = [
                sys.executable,
                "-u",
                "-m",
                "competition.personal_assistant.grpo_rollout_core",
                "--work-dir",
                str(scratch / "work"),
                "--out-dir",
                str(output_data_dir),
                "--env-file",
                "",
                *cli_args,
            ]
            timings["rollout"] = _run_checked(cmd, cwd=root, env=env, label="grpo_rollout")
        elif mode == "eval":
            cli_args = [str(x) for x in (task.get("args") or ())]
            cmd = [
                sys.executable,
                "-u",
                "-m",
                "competition.personal_assistant.hf_eval_all",
                "--work-dir",
                str(scratch / "work"),
                "--out-dir",
                str(output_data_dir),
                "--env-file",
                "",
                *cli_args,
            ]
            timings["eval"] = _run_checked(cmd, cwd=root, env=env, label="hf_eval_all")
        elif mode == "eval-inkling":
            chk = subprocess.run(
                [sys.executable, "-c", "import whitecircle, datasets"],
                env=env,
                capture_output=True,
                text=True,
                check=False,
            )
            if chk.returncode != 0:
                timings["pip_deps"] = _run_checked(
                    [
                        sys.executable,
                        "-m",
                        "pip",
                        "install",
                        "--no-cache-dir",
                        "-q",
                        "whitecircle>=0.1.0,<0.2.0",
                        "datasets>=3.0",
                    ],
                    cwd=root,
                    env=env,
                    label="install_inkling_eval_deps",
                )
            cli_args = [str(x) for x in (task.get("args") or ())]
            cmd = [
                sys.executable,
                "-u",
                "-m",
                "competition.personal_assistant.hf_eval_inkling",
                "--work-dir",
                str(scratch / "work"),
                "--out-dir",
                str(output_data_dir),
                "--env-file",
                "",
                *cli_args,
            ]
            timings["eval_inkling"] = _run_checked(cmd, cwd=root, env=env, label="hf_eval_inkling")
        elif mode == "eval-standalone":
            cli_args = [str(x) for x in (task.get("args") or ())]
            sub_env = dict(env)
            if task.get("no_tokens"):
                for tok_key in ("HF_TOKEN", "HUGGINGFACE_HUB_TOKEN", "WHITECIRCLE_API_KEY"):
                    sub_env.pop(tok_key, None)
            out_name = str(task.get("out_name") or "standalone-eval.json")
            cmd = [
                sys.executable,
                "-u",
                "-m",
                "competition.personal_assistant.eval_standalone",
                "--work-dir",
                str(scratch / "work"),
                "--out",
                str(output_data_dir / out_name),
                "--env-file",
                "",
                *cli_args,
            ]
            timings["eval_standalone"] = _run_checked(cmd, cwd=root, env=sub_env, label="eval_standalone")
        else:
            raise ValueError(f"Unsupported SageMaker task mode: {mode!r}")

        summary = {"ok": True, "mode": mode, "task": task, "timings_s": timings}
        (output_data_dir / f"sm-task-{mode}-summary.json").write_text(
            json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8"
        )
        return summary
    finally:
        _cleanup_scratch(scratch)


def main() -> None:
    task_file = Path(os.environ.get("HALO_SM_TASK_PATH", str(DEFAULT_TASK_PATH)))
    if not task_file.is_file():
        raise FileNotFoundError(f"Missing SageMaker task file: {task_file}")
    scratch_dir = select_largest_scratch_dir()
    print(
        f"[sagemaker-runner] selected scratch={scratch_dir} "
        f"(free_gb={round(_free_bytes_for_candidate(scratch_dir) / 1e9, 1)})",
        flush=True,
    )
    task = json.loads(task_file.read_text(encoding="utf-8"))
    summary = execute_task(task, scratch=scratch_dir)
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
