#!/usr/bin/env python3
"""In-container SageMaker entrypoint executing Halo SFT/GRPO or vLLM/Inkling PA tasks on /opt/ml/scratch."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import sys
import time
from typing import Any
import urllib.request

from competition.personal_assistant.lora_merge import MODEL_PROFILES, _TOKENIZER_SIDECAR_FILES, build_vllm_cmd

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


def _maybe_merge_lora_to_scratch(
    *,
    root: Path,
    scratch: Path,
    env: dict[str, str],
    base_id: str,
    lora_id: str,
    timings: dict[str, float],
) -> str:
    """Fold optional comma-separated LoRAs into ``scratch / 'sft-merged'`` on CUDA and return path."""
    cleaned = str(lora_id or "").strip()
    if not cleaned:
        return base_id
    merged_dir = scratch / "sft-merged"
    if merged_dir.exists():
        shutil.rmtree(merged_dir)
    merge_cmd = [
        sys.executable,
        "-u",
        "-m",
        "competition.personal_assistant.lora_merge",
        "--base-id",
        base_id,
        "--lora-id",
        cleaned,
        "--out-dir",
        str(merged_dir),
        "--device",
        "cuda",
    ]
    timings["lora_merge"] = _run_checked(merge_cmd, cwd=root, env=env, label="lora_merge")
    return str(merged_dir)


def _build_halo_vllm_serve_cmd(
    model_id: str,
    *,
    profile: str = "qwen3_5",
    enable_thinking: bool = False,
    served_model_name: str | None = None,
    tensor_parallel_size: int = 1,
    max_model_len: int = 16384,
    gpu_memory_utilization: float = 0.85,
    port: int = 8000,
    binary: str = "/usr/local/bin/halo-vllm-serve",
) -> list[str]:
    """Build ``halo-vllm-serve`` CLI command with NCCL weight sync and Halo preflight flags."""
    if profile not in MODEL_PROFILES:
        raise ValueError(f"Unknown model profile {profile!r}. Supported: {sorted(MODEL_PROFILES)}")
    eff_max_len = int(max_model_len)
    if profile == "ministral3" and eff_max_len > 16384:
        eff_max_len = 16384

    base_cmd = build_vllm_cmd(
        model_id,
        profile=profile,
        enable_thinking=enable_thinking,
        served_model_name=served_model_name or model_id,
        tensor_parallel_size=tensor_parallel_size,
    )
    # Replace leading ['vllm', 'serve'] with isolated launcher binary and tune server flags.
    args = list(base_cmd[2:])
    out: list[str] = [binary]
    i = 0
    while i < len(args):
        tok = args[i]
        if tok == "--port" and i + 1 < len(args):
            out.extend(["--port", str(int(port))])
            i += 2
        elif tok == "--max-model-len" and i + 1 < len(args):
            out.extend(["--max-model-len", str(eff_max_len)])
            i += 2
        elif tok == "--gpu-memory-utilization" and i + 1 < len(args):
            out.extend(["--gpu-memory-utilization", str(gpu_memory_utilization)])
            i += 2
        else:
            out.append(tok)
            i += 1
    out.extend(
        [
            "--weight-transfer-config",
            '{"backend":"nccl"}',
            "--return-tokens-as-token-ids",
            "--logprobs-mode",
            "processed_logprobs",
        ]
    )
    if profile in ("gemma4", "nemotron_h", "gpt_oss", "muse_glimmer") and "--moe-backend" not in out:
        out.extend(["--moe-backend", "triton"])
    return out


def _wait_for_local_vllm_health(
    base_url: str,
    proc: subprocess.Popen[str],
    log_path: Path,
    timeout_s: float = 600.0,
) -> None:
    deadline = time.monotonic() + timeout_s
    health_url = f"{base_url.rstrip('/')}/health"
    while time.monotonic() < deadline:
        rc = proc.poll()
        if rc is not None:
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-8000:] if log_path.exists() else ""
            raise RuntimeError(f"halo-vllm-serve exited early with code {rc}.\nLog tail:\n{tail}")
        try:
            with urllib.request.urlopen(urllib.request.Request(health_url, method="GET"), timeout=3.0) as resp:
                if resp.status == 200:
                    return
        except Exception:
            pass
        time.sleep(2.0)
    tail = log_path.read_text(encoding="utf-8", errors="replace")[-8000:] if log_path.exists() else ""
    raise TimeoutError(f"halo-vllm-serve failed to become healthy within {timeout_s}s.\nLog tail:\n{tail}")


def _terminate_process_group(proc: subprocess.Popen[str]) -> None:
    if proc.poll() is not None:
        return
    try:
        os.killpg(proc.pid, signal.SIGTERM)
    except ProcessLookupError:
        return
    try:
        proc.wait(timeout=15)
    except subprocess.TimeoutExpired:
        try:
            os.killpg(proc.pid, signal.SIGKILL)
        except ProcessLookupError:
            pass


def _copy_env_grpo_artifacts(out_dir: Path, vllm_log_path: Path, dest_dir: Path) -> None:
    dest_dir.mkdir(parents=True, exist_ok=True)
    if vllm_log_path.is_file():
        shutil.copy2(vllm_log_path, dest_dir / vllm_log_path.name)
    for rel in ("trainer_state.json", "adapter_config.json", "README.md"):
        src = out_dir / rel
        if src.is_file():
            shutil.copy2(src, dest_dir / rel)
    log_dir = out_dir / "log"
    if log_dir.is_dir():
        shutil.copytree(log_dir, dest_dir / "log", dirs_exist_ok=True)
    comp_dir = out_dir / "completions"
    if comp_dir.is_dir():
        kept = dest_dir / "completions"
        kept.mkdir(parents=True, exist_ok=True)
        for p in sorted(comp_dir.iterdir())[:10]:
            if p.is_file() and p.stat().st_size <= 2 * 1024 * 1024:
                shutil.copy2(p, kept / p.name)


def export_adapter(source: Path, destination: Path) -> None:
    names = ("adapter_config.json", "adapter_model.safetensors")
    if not any((source / name).exists() for name in names):
        checkpoints = {
            int(p.name.removeprefix("checkpoint-")): p
            for p in source.glob("checkpoint-*")
            if p.is_dir() and p.name.removeprefix("checkpoint-").isdigit()
        }
        if checkpoints:
            source = checkpoints[max(checkpoints)]
    if not all((source / name).is_file() and (source / name).stat().st_size for name in names):
        raise ValueError("Training did not produce a complete adapter")
    for name in (*names, *_TOKENIZER_SIDECAR_FILES, "trainer_state.json"):
        if (source / name).is_file():
            shutil.copy2(source / name, destination / name)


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
            model_path_arg = _maybe_merge_lora_to_scratch(
                root=root,
                scratch=scratch,
                env=env,
                base_id=str(task["base_id"]),
                lora_id=str(task.get("lora_id") or ""),
                timings=timings,
            )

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
        elif mode == "env-grpo":
            base_id = str(task["base_id"])
            lora_id = str(task.get("lora_id") or "").strip()
            profile = str(task.get("profile") or "ministral3")
            enable_thinking = bool(task.get("enable_thinking", False))
            max_model_len = int(task.get("max_model_len") or 16384)
            vllm_gpus = str(task.get("vllm_cuda_devices") or "3").strip()
            trainer_gpus = str(task.get("trainer_cuda_devices") or "0,1,2").strip()
            vllm_tp = max(1, len([g for g in vllm_gpus.split(",") if g.strip()]))
            trainer_nproc = max(1, len([g for g in trainer_gpus.split(",") if g.strip()]))

            model_path_arg = _maybe_merge_lora_to_scratch(
                root=root,
                scratch=scratch,
                env=env,
                base_id=base_id,
                lora_id=lora_id,
                timings=timings,
            )
            vllm_cmd = _build_halo_vllm_serve_cmd(
                model_path_arg,
                profile=profile,
                enable_thinking=enable_thinking,
                served_model_name=model_path_arg,
                tensor_parallel_size=vllm_tp,
                max_model_len=max_model_len,
                gpu_memory_utilization=float(task.get("gpu_memory_utilization") or 0.85),
                port=8000,
            )
            vllm_log_path = scratch / "halo-vllm-serve.log"
            # Run halo-vllm-serve outside repo root with PYTHONSAFEPATH=1 so /opt/nccl_compat shadows repo halo/.
            vllm_workdir = scratch / "vllm-cwd"
            vllm_workdir.mkdir(parents=True, exist_ok=True)
            vllm_env = dict(env)
            vllm_env["CUDA_VISIBLE_DEVICES"] = vllm_gpus
            vllm_env["PYTHONPATH"] = "/opt/vllm_patches:/opt/nccl_compat"
            vllm_env["PYTHONSAFEPATH"] = "1"
            vllm_env["NCCL_IB_DISABLE"] = "1"
            vllm_env["NCCL_SOCKET_IFNAME"] = "^docker,veth"
            vllm_env["VLLM_ENFORCE_STRICT_TOOL_CALLING"] = "0"

            out_dir = scratch / "out"
            log_file = vllm_log_path.open("w", encoding="utf-8")
            print(f"[sagemaker-runner] starting halo-vllm-serve (CUDA={vllm_gpus}): {' '.join(vllm_cmd)}", flush=True)
            t_srv = time.monotonic()
            proc = subprocess.Popen(
                vllm_cmd,
                cwd=str(vllm_workdir),
                env=vllm_env,
                stdout=log_file,
                stderr=subprocess.STDOUT,
                text=True,
                start_new_session=True,
            )
            try:
                _wait_for_local_vllm_health("http://127.0.0.1:8000", proc, vllm_log_path, timeout_s=600.0)
                timings["vllm_startup"] = round(time.monotonic() - t_srv, 2)

                trainer_env = dict(env)
                trainer_env["CUDA_VISIBLE_DEVICES"] = trainer_gpus
                trainer_env["DIST_NCCL_TIMEOUT_MINUTES"] = "60"
                trainer_env["NCCL_IB_DISABLE"] = "1"
                trainer_env["NCCL_SOCKET_IFNAME"] = "^docker,veth"

                script = _resolve_halo_script(root, "competition/personal_assistant/train_env_grpo.py")
                extra = [
                    f"--model_name_or_path={model_path_arg}",
                    "--rollout_server_url=http://127.0.0.1:8000",
                    *(str(x) for x in (task.get("extra_args") or ())),
                ]
                cmd = _launch_halo_cmd(
                    script,
                    config=str(task["config"]),
                    output_dir=out_dir,
                    nproc=trainer_nproc,
                    extra_args=extra,
                )
                timings["env_grpo"] = _run_checked(cmd, cwd=root, env=trainer_env, label="env_grpo")
            finally:
                _terminate_process_group(proc)
                log_file.close()
                _copy_env_grpo_artifacts(out_dir, vllm_log_path, output_data_dir / "env-grpo-logs")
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

        if task.get("save_adapter") and mode in {"grpo", "sft"}:
            export_adapter(scratch / "out", output_data_dir)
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
