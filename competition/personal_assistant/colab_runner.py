#!/usr/bin/env python3
"""Local CLI and remote task orchestrator for running Halo v7 pipelines on Google Colab."""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import sys
import tarfile
import tempfile
import time
from typing import Any

_PA_DIR = Path(__file__).resolve().parent
_COMP_DIR = _PA_DIR.parent
_REPO_ROOT = _COMP_DIR.parent

if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from competition.personal_assistant.aws_sagemaker_launch import build_checkout_tarball
from competition.personal_assistant.eval_api_model import resolve_optional_env_key

DEFAULT_REMOTE_REPO_DIR = Path("/content/repo")
DEFAULT_REMOTE_SCRATCH_DIR = Path("/content/scratch")
DEFAULT_REMOTE_JOBS_DIR = Path("/content/jobs")
DEFAULT_HALO_VENV = Path("/content/venvs/halo")
DEFAULT_VLLM_VENV = Path("/content/venvs/vllm")
DEFAULT_REMOTE_PATH = "/usr/local/sbin:/usr/local/bin:/usr/sbin:/usr/bin:/sbin:/bin"
DEFAULT_PROBE_GPUS: tuple[str, ...] = ("G4", "A100", "H100", "L4")
_HIGH_MEM_GPUS: frozenset[str] = frozenset({"A100", "T4"})

HALO_TORCH_PACKAGES: tuple[str, ...] = (
    "torch~=2.11.0",
    "torchvision~=0.26.0",
)

HALO_TRAINING_PACKAGES: tuple[str, ...] = (
    "accelerate>=1.11.0,<1.12.0",
    "backoff>=2.2.1,<3.0.0",
    "bitsandbytes>=0.49.2,<0.50.0",
    "boto3>=1.35.0,<2.0.0",
    "clearml>=2.0.2,<3.0.0",
    "click>=8.1.0,<9.0.0",
    "datasets>=5.0.1,<6.0.0",
    "ddgs>=9.10.0,<10.0.0",
    "faiss-cpu>=1.10.0,<2.0.0",
    "flash-linear-attention>=0.6.0,<0.7.0",
    "gradio>=6.15.1,<7.0.0",
    "huggingface-hub>=1.0.0,<2.0.0",
    "jinja2",
    "liger-kernel>=0.8.4,<0.9.0",
    "mcp>=1.30.0,<2.0.0",
    "multiprocess>=0.70.19,<0.71.0",
    "ninja",
    "openai>=1.44.1,<2.0.0",
    "packaging",
    "pandas>=2.2.1,<3.0.0",
    "peft>=0.22.0,<0.23.0",
    "pyarrow>=24.0.0,<25.0.0",
    "pydantic>=2.6.4,<3.0.0",
    "pyyaml",
    "ray[default]>=2.58.0,<2.59.0",
    "ruamel-yaml>=0.19.1,<0.20.0",
    "s3fs>=2024.6.0",
    "safetensors",
    "scipy",
    "sentence-transformers>=6.1.0,<7.0.0",
    "setuptools",
    "tabulate>=0.9.0,<0.10.0",
    "tokenizers>=0.23.1,<0.24.0",
    "transformers>=5.24.1,<5.25.0",
    "trl>=1.14.2,<1.15.0",
    "typer>=0.25.1,<0.26.0",
    "wandb>=0.25.0,<0.26.0",
    "wheel",
)

VLLM_EVAL_PACKAGES: tuple[str, ...] = (
    "vllm==0.32.0",
    "datasets>=3.0",
    "whitecircle>=0.1.0,<0.2.0",
    "grpclib>=0.4.7,<0.4.10",
    "cbor2>=5.6",
    "protobuf>=3.19,<7.0,!=4.24.0",
    "aiohttp>=3.10",
    "certifi",
    "toml",
    "pyarrow",
    "huggingface_hub>=0.28",
    "safetensors",
    "pyyaml",
    "jinja2",
)


def select_torch_index_url(cuda_major_minor: tuple[int, int]) -> str:
    """Select PyTorch CUDA wheel index URL matching the VM driver CUDA capability."""
    if cuda_major_minor >= (13, 0):
        return "https://download.pytorch.org/whl/cu130"
    if cuda_major_minor >= (12, 8):
        return "https://download.pytorch.org/whl/cu128"
    return "https://download.pytorch.org/whl/cu126"


def parse_cuda_version(nvidia_smi_output: str) -> tuple[int, int]:
    """Parse ``(major, minor)`` CUDA version from ``nvidia-smi`` output."""
    match = re.search(r"CUDA Version:\s*(\d+)\.(\d+)", nvidia_smi_output)
    if not match:
        raise ValueError(f"Could not parse CUDA version from nvidia-smi output: {nvidia_smi_output[:300]!r}")
    return int(match.group(1)), int(match.group(2))


def build_remote_merge_command(
    task: Mapping[str, Any],
    *,
    repo_dir: Path,
    scratch_dir: Path,
    halo_venv: Path,
    base_path: str = DEFAULT_REMOTE_PATH,
) -> tuple[list[str], dict[str, str]]:
    """Build remote ``lora_merge`` command and environment for Stage-2 GRPO pre-merging."""
    base_id = str(task.get("base_id") or "").strip()
    lora_id = str(task.get("lora_id") or "").strip()
    if not base_id or not lora_id:
        raise ValueError("base_id and lora_id are required to build lora_merge command")
    cmd = [
        str(halo_venv / "bin" / "python"),
        "-u",
        "-m",
        "competition.personal_assistant.lora_merge",
        "--base-id",
        base_id,
        "--lora-id",
        lora_id,
        "--out-dir",
        str(scratch_dir / "sft-merged"),
        "--device",
        "cuda",
    ]
    env = _build_remote_env(active_venv=halo_venv, repo_dir=repo_dir, scratch_dir=scratch_dir, base_path=base_path)
    return cmd, env


def _build_remote_env(*, active_venv: Path, repo_dir: Path, scratch_dir: Path, base_path: str) -> dict[str, str]:
    hf_dir = scratch_dir / "hf"
    return {
        "PATH": f"{active_venv / 'bin'}:{base_path}",
        "PYTHONPATH": str(repo_dir),
        "HF_HOME": str(hf_dir),
        "HF_HUB_CACHE": str(hf_dir / "hub"),
        "HUGGINGFACE_HUB_CACHE": str(hf_dir / "hub"),
        "HF_DATASETS_CACHE": str(hf_dir / "datasets"),
        "TMPDIR": str(scratch_dir / "tmp"),
        "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
        "TOKENIZERS_PARALLELISM": "false",
        "PYTHONUNBUFFERED": "1",
    }


def build_remote_task_command(
    task: Mapping[str, Any],
    *,
    repo_dir: Path,
    scratch_dir: Path,
    out_dir: Path,
    halo_venv: Path,
    vllm_venv: Path,
    base_path: str = DEFAULT_REMOTE_PATH,
) -> tuple[list[str], dict[str, str]]:
    """Build remote command argv and isolated environment for ``sft``, ``grpo``, ``rollout``, or ``eval``."""
    mode = str(task["mode"])
    if mode in ("sft", "grpo"):
        active_venv = halo_venv
        nproc = int(task.get("nproc") or 1)
        head = (
            [str(halo_venv / "bin" / "torchrun"), "--standalone", f"--nproc_per_node={nproc}"]
            if nproc > 1
            else [str(halo_venv / "bin" / "python"), "-u"]
        )
        config = str(task["config"])
        extra_args = [str(x) for x in (task.get("extra_args") or ())]
        if mode == "sft":
            script = repo_dir / "scripts" / "training" / "sft.py"
            cmd = [*head, str(script), config, f"--output_dir={scratch_dir / 'out'}", *extra_args]
        else:
            script = repo_dir / "scripts" / "training" / "grpo" / "offline.py"
            lora_id = str(task.get("lora_id") or "").strip()
            model_arg = str(scratch_dir / "sft-merged") if lora_id else str(task["base_id"])
            cmd = [
                *head,
                str(script),
                config,
                f"--output_dir={scratch_dir / 'out'}",
                f"--model_name_or_path={model_arg}",
                *extra_args,
            ]
    elif mode == "rollout":
        active_venv = vllm_venv
        cli_args = [str(x) for x in (task.get("args") or ())]
        cmd = [
            str(vllm_venv / "bin" / "python"),
            "-u",
            "-m",
            "competition.personal_assistant.grpo_rollout_core",
            "--work-dir",
            str(scratch_dir / "work"),
            "--out-dir",
            str(out_dir),
            "--env-file",
            "",
            *cli_args,
        ]
    elif mode == "eval":
        active_venv = vllm_venv
        cli_args = [str(x) for x in (task.get("args") or ())]
        cmd = [
            str(vllm_venv / "bin" / "python"),
            "-u",
            "-m",
            "competition.personal_assistant.hf_eval_all",
            "--work-dir",
            str(scratch_dir / "work"),
            "--out-dir",
            str(out_dir),
            "--env-file",
            "",
            *cli_args,
        ]
    else:
        raise ValueError(f"Unsupported Colab task mode: {mode!r}")

    env = _build_remote_env(active_venv=active_venv, repo_dir=repo_dir, scratch_dir=scratch_dir, base_path=base_path)
    return cmd, env


def build_colab_exec_cmd(
    session: str,
    script_path: Path,
    *,
    env_vars: Mapping[str, str],
    timeout: float = 0,
) -> list[str]:
    """Build ``colab exec`` invocation with explicit ``--timeout`` and ``--env`` entries."""
    cmd = ["colab", "exec", "-s", session, "--timeout", str(timeout)]
    for key in sorted(env_vars):
        cmd.extend(["--env", f"{key}={env_vars[key]}"])
    cmd.extend(["-f", str(script_path)])
    return cmd


def _run_colab_script(
    session: str,
    script_body: str,
    *,
    env_vars: Mapping[str, str] | None = None,
    timeout: float = 0,
    capture_output: bool = True,
) -> subprocess.CompletedProcess[str]:
    with tempfile.NamedTemporaryFile("w", suffix=".py", delete=False, encoding="utf-8") as fh:
        fh.write(script_body)
        script_path = Path(fh.name)
    try:
        cmd = build_colab_exec_cmd(session, script_path, env_vars=env_vars or {}, timeout=timeout)
        return subprocess.run(cmd, text=True, capture_output=capture_output, check=True)
    finally:
        script_path.unlink(missing_ok=True)


def _parse_gpu_list(raw: str) -> list[str]:
    gpus = [g.strip().upper() for g in raw.split(",") if g.strip()]
    if not gpus:
        raise ValueError("GPU list cannot be empty")
    return gpus


def probe_gpu_attempts(gpus: Sequence[str]) -> list[tuple[str, bool]]:
    """Build ``(gpu, high_mem)`` attempts, trying ``--high-mem`` only on multi-shape GPUs."""
    attempts: list[tuple[str, bool]] = []
    for gpu in gpus:
        g = gpu.strip().upper()
        if g in _HIGH_MEM_GPUS:
            attempts.append((g, True))
            attempts.append((g, False))
        else:
            attempts.append((g, False))
    return attempts


def _cmd_probe(args: argparse.Namespace) -> None:
    session = args.session
    gpus = _parse_gpu_list(args.gpus)
    assign_timeout = max(5.0, float(args.assign_timeout))
    selected_gpu: str | None = None
    last_err = ""

    for gpu_name, high_mem in probe_gpu_attempts(gpus):
        cmd = ["colab", "new", "-s", session, "--gpu", gpu_name]
        if high_mem:
            cmd.append("--high-mem")
        try:
            res = subprocess.run(cmd, text=True, capture_output=True, check=False, timeout=assign_timeout)
        except subprocess.TimeoutExpired:
            last_err = f"{gpu_name}{'+high-mem' if high_mem else ''} timed out after {assign_timeout}s"
            print(f"[colab_runner] {last_err}; trying next GPU...", flush=True)
            continue
        if res.returncode == 0:
            selected_gpu = f"{gpu_name}{'+high-mem' if high_mem else ''}"
            break
        last_err = (res.stderr or res.stdout or "").strip()
        print(f"[colab_runner] {gpu_name}{'+high-mem' if high_mem else ''} failed: {last_err[:200]}", flush=True)

    if selected_gpu is None:
        raise RuntimeError(f"Failed to allocate Colab session {session!r} on {gpus}: {last_err}")

    probe_script = """
import json, os, re, shutil, subprocess

def _run(cmd):
    res = subprocess.run(cmd, capture_output=True, text=True, check=False)
    return (res.stdout or res.stderr or "").strip()

smi_full = _run(["nvidia-smi"])
smi_query = _run(["nvidia-smi", "--query-gpu=name,memory.total,driver_version", "--format=csv,noheader"])
m = re.search(r"CUDA Version:\\s*(\\d+)\\.(\\d+)", smi_full)
cuda_ver = [int(m.group(1)), int(m.group(2))] if m else None
du = shutil.disk_usage("/content")
info = {
    "gpu_query": smi_query,
    "cuda_version": cuda_ver,
    "df_content_free_gb": round(du.free / 1e9, 2),
    "df_content_total_gb": round(du.total / 1e9, 2),
    "df_summary": _run(["df", "-h", "/", "/content", "/tmp"]),
    "free_h": _run(["free", "-h"]),
    "nproc": os.cpu_count(),
    "python": _run(["python3", "--version"]),
    "which_uv": shutil.which("uv"),
    "which_nvcc": shutil.which("nvcc"),
}
print(json.dumps(info, indent=2, sort_keys=True))
"""
    probe_res = _run_colab_script(session, probe_script, timeout=120)
    usage_res = subprocess.run(["colab", "usage"], text=True, capture_output=True, check=False)
    print(f"[colab_runner] provisioned session={session} target={selected_gpu}", flush=True)
    print(probe_res.stdout.strip(), flush=True)
    if usage_res.stdout.strip():
        print("[colab_runner] usage:\n" + usage_res.stdout.strip(), flush=True)


def _cmd_sync(args: argparse.Namespace) -> None:
    session = args.session
    with tempfile.TemporaryDirectory() as tmpdir:
        tar_path = Path(tmpdir) / "repo.tar.gz"
        stats = build_checkout_tarball(_REPO_ROOT, tar_path)
        print(f"[colab_runner] packed tarball: {stats}", flush=True)
        subprocess.run(
            ["colab", "upload", "-s", session, str(tar_path), "/content/repo.tar.gz"],
            check=True,
        )
    extract_script = f"""
import pathlib, shutil, tarfile
repo = pathlib.Path({str(DEFAULT_REMOTE_REPO_DIR)!r})
staging = pathlib.Path("/content/repo.staging")
if staging.exists():
    shutil.rmtree(staging)
staging.mkdir(parents=True, exist_ok=True)
with tarfile.open("/content/repo.tar.gz", "r:gz") as tf:
    tf.extractall(staging, filter="data")
if repo.exists():
    shutil.rmtree(repo)
staging.rename(repo)
pathlib.Path("/content/repo.tar.gz").unlink(missing_ok=True)
assert (repo / "competition" / "personal_assistant" / "colab_runner.py").is_file()
assert (repo / "scripts" / "training" / "sft.py").is_file()
print("SYNC_OK", sum(1 for _ in repo.rglob("*") if _.is_file()), "files")
"""
    res = _run_colab_script(session, extract_script, timeout=120)
    print(res.stdout.strip(), flush=True)


def _bootstrap_worker_script(
    *,
    env_name: str,
    with_causal_conv1d: bool,
    job_dir: Path,
    halo_venv: Path,
    vllm_venv: Path,
    repo_dir: Path,
) -> str:
    torch_pkgs_json = json.dumps(list(HALO_TORCH_PACKAGES))
    halo_pkgs_json = json.dumps(list(HALO_TRAINING_PACKAGES))
    vllm_pkgs_json = json.dumps(list(VLLM_EVAL_PACKAGES))
    return f"""
import json, os, pathlib, re, shutil, subprocess, sys, time

ENV_NAME = {env_name!r}
WITH_CONV = {bool(with_causal_conv1d)!r}
JOB_DIR = pathlib.Path({str(job_dir)!r})
HALO_VENV = pathlib.Path({str(halo_venv)!r})
VLLM_VENV = pathlib.Path({str(vllm_venv)!r})
REPO_DIR = pathlib.Path({str(repo_dir)!r})
TORCH_PKGS = {torch_pkgs_json}
HALO_PKGS = {halo_pkgs_json}
VLLM_PKGS = {vllm_pkgs_json}

JOB_DIR.mkdir(parents=True, exist_ok=True)
STATUS_PATH = JOB_DIR / "status.json"
LOG_PATH = JOB_DIR / "run.log"

def _write_status(state, **extra):
    payload = {{"job_name": f"bootstrap-{{ENV_NAME}}", "mode": "bootstrap", "env": ENV_NAME, "state": state, **extra}}
    STATUS_PATH.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\\n", encoding="utf-8")

def _run_checked(cmd, *, env=None):
    print(f"[bootstrap] $ {{' '.join(cmd)}}", flush=True)
    subprocess.run(cmd, env=env, check=True)

started = time.time()
_write_status("running", pid=os.getpid(), started_at=started)
try:
    uv_bin = shutil.which("uv") or "/root/.local/bin/uv"
    if not pathlib.Path(uv_bin).is_file():
        _run_checked([sys.executable, "-m", "pip", "install", "-q", "uv>=0.10.5"])
        uv_bin = shutil.which("uv") or str(pathlib.Path(sys.executable).parent / "uv")

    smi = subprocess.run(["nvidia-smi"], capture_output=True, text=True, check=True).stdout
    m = re.search(r"CUDA Version:\\s*(\\d+)\\.(\\d+)", smi)
    cuda_ver = (int(m.group(1)), int(m.group(2))) if m else (12, 6)
    if cuda_ver >= (13, 0):
        torch_idx = "https://download.pytorch.org/whl/cu130"
    elif cuda_ver >= (12, 8):
        torch_idx = "https://download.pytorch.org/whl/cu128"
    else:
        torch_idx = "https://download.pytorch.org/whl/cu126"
    print(f"[bootstrap] cuda_driver={{cuda_ver}} torch_index={{torch_idx}}", flush=True)

    target_venv = HALO_VENV if ENV_NAME == "halo" else VLLM_VENV
    target_venv.parent.mkdir(parents=True, exist_ok=True)
    if not (target_venv / "bin" / "python").is_file():
        _run_checked([uv_bin, "venv", "--python", "3.12", "--seed", str(target_venv)])
    vpy = str(target_venv / "bin" / "python")

    if ENV_NAME == "halo":
        _run_checked([uv_bin, "pip", "install", "--python", vpy, "--index-url", torch_idx, *TORCH_PKGS])
        _run_checked(
            [
                uv_bin,
                "pip",
                "install",
                "--python",
                vpy,
                "--extra-index-url",
                torch_idx,
                "--index-strategy",
                "unsafe-best-match",
                *TORCH_PKGS,
                *HALO_PKGS,
            ]
        )
        _run_checked([uv_bin, "pip", "install", "--python", vpy, "-e", str(REPO_DIR), "--no-deps"])
        if WITH_CONV:
            conv_env = dict(os.environ)
            conv_env["MAX_JOBS"] = str(max(1, min(8, os.cpu_count() or 4)))
            cuda_home = "/usr/local/cuda"
            if pathlib.Path(cuda_home).is_dir():
                conv_env.setdefault("CUDA_HOME", cuda_home)
                conv_env["PATH"] = f"{{target_venv / 'bin'}}:{{cuda_home}}/bin:{{conv_env.get('PATH', '')}}"
            else:
                conv_env["PATH"] = f"{{target_venv / 'bin'}}:{{conv_env.get('PATH', '')}}"
            try:
                _run_checked([uv_bin, "pip", "install", "--python", vpy, "causal-conv1d>=1.6.0,<2.0.0"], env=conv_env)
            except subprocess.CalledProcessError:
                _run_checked(
                    [vpy, "-m", "pip", "install", "--no-build-isolation", "--no-deps", "causal-conv1d==1.6.2.post1"],
                    env=conv_env,
                )
        verify_code = (
            "import torch, transformers, trl, peft, halo; "
            "assert torch.cuda.is_available(), 'CUDA unavailable'; "
            "assert transformers.__version__.startswith('5.24'), transformers.__version__; "
            "print('HALO_VENV_OK', torch.__version__, transformers.__version__, torch.cuda.get_device_name(0))"
        )
        if WITH_CONV:
            verify_code += (
                "; from transformers.utils.import_utils import is_causal_conv1d_available, is_flash_linear_attention_available; "
                "assert is_causal_conv1d_available(), 'causal_conv1d unavailable'; "
                "assert is_flash_linear_attention_available(), 'flash_linear_attention unavailable'; "
                "print('GDN_KERNELS_OK')"
            )
        _run_checked([vpy, "-c", verify_code])
    else:
        _run_checked([uv_bin, "pip", "install", "--python", vpy, *VLLM_PKGS])
        verify_code = (
            "import torch, vllm, transformers, whitecircle, datasets, pyarrow; "
            "assert torch.cuda.is_available(), 'CUDA unavailable'; "
            "print('VLLM_VENV_OK', vllm.__version__, transformers.__version__, torch.__version__, torch.cuda.get_device_name(0))"
        )
        _run_checked([vpy, "-c", verify_code])

    _write_status("completed", pid=os.getpid(), started_at=started, finished_at=time.time(), returncode=0)
    print("[bootstrap] COMPLETED", flush=True)
except Exception as exc:
    _write_status("failed", pid=os.getpid(), started_at=started, finished_at=time.time(), returncode=1, error=str(exc))
    raise
"""


def _cmd_bootstrap(args: argparse.Namespace) -> None:
    session = args.session
    env_name = args.env
    job_name = f"bootstrap-{env_name}"
    job_dir = DEFAULT_REMOTE_JOBS_DIR / job_name
    worker_body = _bootstrap_worker_script(
        env_name=env_name,
        with_causal_conv1d=bool(args.with_causal_conv1d),
        job_dir=job_dir,
        halo_venv=DEFAULT_HALO_VENV,
        vllm_venv=DEFAULT_VLLM_VENV,
        repo_dir=DEFAULT_REMOTE_REPO_DIR,
    )
    spawn_script = f"""
import json, pathlib, subprocess, sys, time

job_dir = pathlib.Path({str(job_dir)!r})
job_dir.mkdir(parents=True, exist_ok=True)
worker_path = job_dir / "worker.py"
log_path = job_dir / "run.log"
status_path = job_dir / "status.json"
worker_path.write_text({worker_body!r}, encoding="utf-8")
status_path.write_text(json.dumps({{"job_name": {job_name!r}, "mode": "bootstrap", "state": "starting"}}), encoding="utf-8")

with log_path.open("w", encoding="utf-8") as log_fh:
    proc = subprocess.Popen(
        [sys.executable, "-u", str(worker_path)],
        stdout=log_fh,
        stderr=subprocess.STDOUT,
        start_new_session=True,
        close_fds=True,
    )
print(f"BOOTSTRAP_SPAWNED pid={{proc.pid}} job={{job_dir}}", flush=True)
"""
    if args.detached:
        res = _run_colab_script(session, spawn_script, timeout=120)
        print(res.stdout.strip(), flush=True)
        return

    wait_script = spawn_script + """
last_pos = 0
while True:
    time.sleep(10)
    if log_path.is_file():
        text = log_path.read_text(encoding="utf-8", errors="replace")
        if len(text) > last_pos:
            print(text[last_pos:], end="", flush=True)
            last_pos = len(text)
    st = json.loads(status_path.read_text(encoding="utf-8"))
    if st.get("state") in ("completed", "failed"):
        print(json.dumps(st, indent=2, sort_keys=True), flush=True)
        if st.get("state") != "completed":
            raise SystemExit(int(st.get("returncode") or 1))
        break
"""
    res = _run_colab_script(session, wait_script, timeout=0, capture_output=False)
    if res.returncode != 0:
        raise SystemExit(res.returncode)


def _load_secrets_for_mode(mode: str, env_file: Path | None) -> dict[str, str]:
    hf_token = resolve_optional_env_key("HF_TOKEN", env_file)
    if not hf_token:
        raise RuntimeError(f"HF_TOKEN is required (not found in env or {env_file})")
    secrets = {"HF_TOKEN": hf_token, "HUGGINGFACE_HUB_TOKEN": hf_token}
    if mode in ("rollout", "eval"):
        wc_key = resolve_optional_env_key("WHITECIRCLE_API_KEY", env_file)
        if not wc_key:
            raise RuntimeError(f"WHITECIRCLE_API_KEY is required for mode={mode!r}")
        secrets["WHITECIRCLE_API_KEY"] = wc_key
    return secrets


def _build_remote_worker_source(plan: Mapping[str, Any]) -> str:
    plan_json = json.dumps(plan)
    return f"""
import json, os, pathlib, shutil, subprocess, time

PLAN = json.loads({plan_json!r})
JOB_DIR = pathlib.Path(PLAN["job_dir"])
OUT_DIR = pathlib.Path(PLAN["out_dir"])
SCRATCH_DIR = pathlib.Path(PLAN["scratch_dir"])
STATUS_PATH = JOB_DIR / "status.json"
MODE = PLAN["mode"]
JOB_NAME = PLAN["job_name"]

def _write_status(state, **extra):
    payload = {{"job_name": JOB_NAME, "mode": MODE, "state": state, **extra}}
    STATUS_PATH.write_text(json.dumps(payload, indent=2, sort_keys=True) + "\\n", encoding="utf-8")

def _copy_training_artifacts(src_dir, dst_dir):
    dst_dir.mkdir(parents=True, exist_ok=True)
    for name in ("trainer_state.json", "adapter_config.json", "README.md", "training_metrics.json"):
        src = src_dir / name
        if src.is_file():
            shutil.copy2(src, dst_dir / name)
    for pat in ("*.log", "*.json"):
        for src in src_dir.glob(pat):
            if src.is_file() and src.stat().st_size <= 5 * 1024 * 1024:
                shutil.copy2(src, dst_dir / src.name)

def _cleanup_transient_scratch():
    for sub in ("sft-merged", "out", "work", "tmp"):
        p = SCRATCH_DIR / sub
        if p.exists():
            shutil.rmtree(p, ignore_errors=True)

started = time.time()
timings = {{}}
_write_status("running", pid=os.getpid(), started_at=started, timings_s=timings)

try:
    for sub in ("hf", "hf/hub", "hf/datasets", "tmp", "out", "work"):
        (SCRATCH_DIR / sub).mkdir(parents=True, exist_ok=True)
    OUT_DIR.mkdir(parents=True, exist_ok=True)

    base_env = dict(os.environ)
    if PLAN.get("merge_cmd"):
        merge_env = {{**base_env, **PLAN["merge_env"]}}
        print(f"[worker] starting lora_merge: {{' '.join(PLAN['merge_cmd'])}}", flush=True)
        t0 = time.monotonic()
        subprocess.run(PLAN["merge_cmd"], cwd=PLAN["repo_dir"], env=merge_env, check=True)
        timings["lora_merge"] = round(time.monotonic() - t0, 2)
        print(f"[worker] lora_merge completed in {{timings['lora_merge']}}s", flush=True)

    task_env = {{**base_env, **PLAN["task_env"]}}
    print(f"[worker] starting {{MODE}}: {{' '.join(PLAN['task_cmd'])}}", flush=True)
    t1 = time.monotonic()
    subprocess.run(PLAN["task_cmd"], cwd=PLAN["repo_dir"], env=task_env, check=True)
    timings[MODE] = round(time.monotonic() - t1, 2)
    print(f"[worker] {{MODE}} completed in {{timings[MODE]}}s", flush=True)

    if MODE in ("sft", "grpo"):
        _copy_training_artifacts(SCRATCH_DIR / "out", OUT_DIR)
    _write_status("completed", pid=os.getpid(), started_at=started, finished_at=time.time(), returncode=0, timings_s=timings)
except subprocess.CalledProcessError as exc:
    _write_status(
        "failed",
        pid=os.getpid(),
        started_at=started,
        finished_at=time.time(),
        returncode=int(exc.returncode or 1),
        error=str(exc),
        timings_s=timings,
    )
    raise
except Exception as exc:
    _write_status(
        "failed",
        pid=os.getpid(),
        started_at=started,
        finished_at=time.time(),
        returncode=1,
        error=str(exc),
        timings_s=timings,
    )
    raise
finally:
    _cleanup_transient_scratch()
"""


def _cmd_launch(args: argparse.Namespace) -> None:
    mode = args.mode
    job_name = args.job_name
    task_args = list(args.task_args or ())
    if task_args and task_args[0] == "--":
        task_args = task_args[1:]

    task: dict[str, Any] = {"mode": mode, "nproc": args.nproc}
    if mode in ("sft", "grpo"):
        if not args.config:
            raise ValueError(f"--config is required for mode={mode!r}")
        task["config"] = args.config
        if args.extra_arg:
            task["extra_args"] = list(args.extra_arg)
        if task_args:
            task["extra_args"] = [*task.get("extra_args", []), *task_args]
        if mode == "grpo":
            if not args.base_id:
                raise ValueError("--base-id is required for mode='grpo'")
            task["base_id"] = args.base_id
            task["lora_id"] = args.lora_id
    else:
        if not task_args and args.extra_arg:
            task_args = list(args.extra_arg)
        task["args"] = task_args

    job_dir = DEFAULT_REMOTE_JOBS_DIR / job_name
    out_dir = job_dir / "out"
    task_cmd, task_env = build_remote_task_command(
        task,
        repo_dir=DEFAULT_REMOTE_REPO_DIR,
        scratch_dir=DEFAULT_REMOTE_SCRATCH_DIR,
        out_dir=out_dir,
        halo_venv=DEFAULT_HALO_VENV,
        vllm_venv=DEFAULT_VLLM_VENV,
    )
    merge_cmd: list[str] | None = None
    merge_env: dict[str, str] | None = None
    if mode == "grpo" and str(task.get("lora_id") or "").strip():
        merge_cmd, merge_env = build_remote_merge_command(
            task,
            repo_dir=DEFAULT_REMOTE_REPO_DIR,
            scratch_dir=DEFAULT_REMOTE_SCRATCH_DIR,
            halo_venv=DEFAULT_HALO_VENV,
        )

    plan = {
        "job_name": job_name,
        "mode": mode,
        "job_dir": str(job_dir),
        "out_dir": str(out_dir),
        "scratch_dir": str(DEFAULT_REMOTE_SCRATCH_DIR),
        "repo_dir": str(DEFAULT_REMOTE_REPO_DIR),
        "task_cmd": task_cmd,
        "task_env": task_env,
        "merge_cmd": merge_cmd,
        "merge_env": merge_env,
    }
    worker_source = _build_remote_worker_source(plan)
    task_json = json.dumps(task, indent=2, sort_keys=True) + "\n"

    env_file = Path(args.env_file) if args.env_file else (_REPO_ROOT / ".env")
    secrets = _load_secrets_for_mode(mode, env_file if env_file.is_file() else None)

    spawn_script = f"""
import json, os, pathlib, subprocess, sys

job_dir = pathlib.Path({str(job_dir)!r})
out_dir = pathlib.Path({str(out_dir)!r})
job_dir.mkdir(parents=True, exist_ok=True)
out_dir.mkdir(parents=True, exist_ok=True)
(job_dir / "task.json").write_text({task_json!r}, encoding="utf-8")
worker_path = job_dir / "worker.py"
worker_path.write_text({worker_source!r}, encoding="utf-8")
status_path = job_dir / "status.json"
status_path.write_text(json.dumps({{"job_name": {job_name!r}, "mode": {mode!r}, "state": "starting"}}), encoding="utf-8")

child_env = dict(os.environ)
for k in ("HF_TOKEN", "HUGGINGFACE_HUB_TOKEN", "WHITECIRCLE_API_KEY"):
    v = os.environ.get(k, "").strip()
    if v:
        child_env[k] = v

log_path = job_dir / "run.log"
with log_path.open("w", encoding="utf-8") as log_fh:
    proc = subprocess.Popen(
        [sys.executable, "-u", str(worker_path)],
        env=child_env,
        stdout=log_fh,
        stderr=subprocess.STDOUT,
        start_new_session=True,
        close_fds=True,
    )
print(json.dumps({{"launched": True, "job_name": {job_name!r}, "mode": {mode!r}, "pid": proc.pid, "job_dir": str(job_dir)}}, indent=2))
"""
    res = _run_colab_script(args.session, spawn_script, env_vars=secrets, timeout=120)
    print(res.stdout.strip(), flush=True)


def _cmd_status(args: argparse.Namespace) -> None:
    job_dir = DEFAULT_REMOTE_JOBS_DIR / args.job_name
    tail_n = max(1, int(args.tail))
    status_script = f"""
import json, os, pathlib, shutil, subprocess

job_dir = pathlib.Path({str(job_dir)!r})
status_path = job_dir / "status.json"
log_path = job_dir / "run.log"

status = json.loads(status_path.read_text(encoding="utf-8")) if status_path.is_file() else {{"state": "missing"}}
pid = status.get("pid")
alive = False
if isinstance(pid, int) and pid > 0:
    try:
        os.kill(pid, 0)
        alive = True
    except OSError:
        alive = False
status["process_alive"] = alive

smi = subprocess.run(
    ["nvidia-smi", "--query-gpu=name,utilization.gpu,memory.used,memory.total", "--format=csv,noheader"],
    capture_output=True,
    text=True,
    check=False,
).stdout.strip()
du = shutil.disk_usage("/content")
lines = log_path.read_text(encoding="utf-8", errors="replace").splitlines() if log_path.is_file() else []
out = {{
    "status": status,
    "gpu": smi,
    "df_content_free_gb": round(du.free / 1e9, 2),
    "log_lines": len(lines),
    "tail": lines[-{tail_n}:],
}}
print(json.dumps(out, indent=2))
"""
    res = _run_colab_script(args.session, status_script, timeout=120)
    print(res.stdout.strip(), flush=True)


def _cmd_pull(args: argparse.Namespace) -> None:
    job_dir = DEFAULT_REMOTE_JOBS_DIR / args.job_name
    remote_tar = job_dir / "artifacts.tar.gz"
    pack_script = f"""
import pathlib, tarfile

job_dir = pathlib.Path({str(job_dir)!r})
out_dir = job_dir / "out"
remote_tar = pathlib.Path({str(remote_tar)!r})
with tarfile.open(remote_tar, "w:gz") as tf:
    for fname in ("status.json", "task.json", "run.log"):
        fpath = job_dir / fname
        if fpath.is_file():
            tf.add(fpath, arcname=fname)
    if out_dir.is_dir():
        for p in sorted(out_dir.rglob("*")):
            if p.is_file():
                tf.add(p, arcname=p.relative_to(out_dir).as_posix())
print("PACKED", remote_tar.stat().st_size)
"""
    res = _run_colab_script(args.session, pack_script, timeout=180)
    print(res.stdout.strip(), flush=True)

    dest = Path(args.dest)
    dest.mkdir(parents=True, exist_ok=True)
    local_tar = dest / "artifacts.tar.gz"
    subprocess.run(
        ["colab", "download", "-s", args.session, str(remote_tar), str(local_tar)],
        check=True,
    )
    with tarfile.open(local_tar, "r:gz") as tf:
        tf.extractall(dest, filter="data")
    local_tar.unlink(missing_ok=True)
    extracted = sorted(str(p.relative_to(dest)) for p in dest.rglob("*") if p.is_file())
    print(json.dumps({"dest": str(dest), "files": extracted}, indent=2), flush=True)


def _cmd_cleanup_scratch(args: argparse.Namespace) -> None:
    subs = ["sft-merged", "out", "work", "tmp"]
    if args.include_hf:
        subs.append("hf")
    subs_json = json.dumps(subs)
    clean_script = f"""
import json, pathlib, shutil
scratch = pathlib.Path({str(DEFAULT_REMOTE_SCRATCH_DIR)!r})
removed = []
for sub in {subs_json}:
    p = scratch / sub
    if p.exists():
        shutil.rmtree(p, ignore_errors=True)
        removed.append(sub)
du = shutil.disk_usage("/content")
print(json.dumps({{"removed": removed, "df_content_free_gb": round(du.free / 1e9, 2)}}, indent=2))
"""
    res = _run_colab_script(args.session, clean_script, timeout=120)
    print(res.stdout.strip(), flush=True)


def parse_args(argv: Sequence[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for the Google Colab Halo runner."""
    parser = argparse.ArgumentParser(description=__doc__)
    sub = parser.add_subparsers(dest="command", required=True)

    p_probe = sub.add_parser("probe", help="Provision a Colab GPU VM and report GPU/CUDA/disk/CU stats.")
    p_probe.add_argument("--session", required=True)
    p_probe.add_argument("--gpus", default=",".join(DEFAULT_PROBE_GPUS))
    p_probe.add_argument("--assign-timeout", type=float, default=60.0)

    p_sync = sub.add_parser("sync", help="Archive Halo source + competition configs and upload to /content/repo.")
    p_sync.add_argument("--session", required=True)

    p_boot = sub.add_parser("bootstrap", help="Create isolated /content/venvs/{halo,vllm} Python 3.12 environments.")
    p_boot.add_argument("--session", required=True)
    p_boot.add_argument("--env", required=True, choices=("halo", "vllm"))
    p_boot.add_argument("--with-causal-conv1d", action="store_true")
    p_boot.add_argument("--detached", action="store_true")

    p_launch = sub.add_parser("launch", help="Launch a detached SFT, GRPO, rollout, or eval job on Colab.")
    p_launch.add_argument("--session", required=True)
    p_launch.add_argument("--job-name", required=True)
    p_launch.add_argument("--mode", required=True, choices=("sft", "grpo", "rollout", "eval"))
    p_launch.add_argument("--config", default="")
    p_launch.add_argument("--base-id", default="")
    p_launch.add_argument("--lora-id", default="")
    p_launch.add_argument("--nproc", type=int, default=1)
    p_launch.add_argument("--env-file", default="")
    p_launch.add_argument("--extra-arg", action="append", default=[])
    p_launch.add_argument("task_args", nargs=argparse.REMAINDER)

    p_status = sub.add_parser("status", help="Inspect detached Colab job state, GPU utilization, disk, and log tail.")
    p_status.add_argument("--session", required=True)
    p_status.add_argument("--job-name", required=True)
    p_status.add_argument("--tail", type=int, default=40)

    p_pull = sub.add_parser("pull", help="Archive and download Colab job outputs and logs locally.")
    p_pull.add_argument("--session", required=True)
    p_pull.add_argument("--job-name", required=True)
    p_pull.add_argument("--dest", required=True)

    p_clean = sub.add_parser("cleanup-scratch", help="Clean /content/scratch transient directories on Colab.")
    p_clean.add_argument("--session", required=True)
    p_clean.add_argument("--include-hf", action="store_true")

    return parser.parse_args(argv)


def main(argv: Sequence[str] | None = None) -> None:
    """Entrypoint for the Google Colab Halo orchestrator CLI."""
    args = parse_args(argv)
    dispatch = {
        "probe": _cmd_probe,
        "sync": _cmd_sync,
        "bootstrap": _cmd_bootstrap,
        "launch": _cmd_launch,
        "status": _cmd_status,
        "pull": _cmd_pull,
        "cleanup-scratch": _cmd_cleanup_scratch,
    }
    dispatch[args.command](args)


if __name__ == "__main__":
    main()
