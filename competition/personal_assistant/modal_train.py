#!/usr/bin/env python3
"""Unified Modal B200/H200/H100 training runner for Halo SFT and Offline GRPO."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import time
from typing import Any

import modal

_PA_DIR = Path(__file__).resolve().parent
_COMP_DIR = _PA_DIR.parent
_REPO_ROOT = _COMP_DIR.parent

if Path("/workspace/competition").is_dir() and "/workspace" not in sys.path:
    sys.path.insert(0, "/workspace")
elif str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from competition.personal_assistant.lora_merge import merge_lora_repos_in_place, parse_lora_ids

app = modal.App("halo-pa-train")

_SHARED_ENV = {
    "PYTHONPATH": "/workspace",
    "CUDA_DEVICE_MAX_CONNECTIONS": "1",
    "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
    "HF_HOME": "/tmp/hf",
    "HF_DATASETS_CACHE": "/tmp/hf/datasets",
    "TMPDIR": "/tmp/tmp",
    "HALO_DATA_ROOT": "/tmp/halo",
    "TOKENIZERS_PARALLELISM": "false",
}

_MODAL_PIP_GLUE = (
    "python3 -m pip install --no-cache-dir --upgrade "
    "'typing_extensions>=4.14' 'aiohttp>=3.12' 'grpclib>=0.4.7,<0.4.10' "
    "'cbor2>=5.6' 'protobuf>=3.19,<7.0,!=4.24.0' 'certifi' 'toml'"
)


def _build_training_image(registry_tag: str) -> modal.Image:
    return (
        modal.Image.from_registry(
            registry_tag,
            setup_dockerfile_commands=[
                'RUN ln -sf "$(command -v python3)" /usr/local/bin/python',
            ],
        )
        .entrypoint([])
        .run_commands(_MODAL_PIP_GLUE)
        .env(_SHARED_ENV)
        .add_local_dir(str(_REPO_ROOT / "halo"), "/workspace/halo", ignore=["__pycache__", "*.pyc"])
        .add_local_dir(str(_REPO_ROOT / "scripts"), "/workspace/scripts", ignore=["__pycache__", "*.pyc"])
        .add_local_dir(str(_REPO_ROOT / "jinja-templates"), "/workspace/jinja-templates")
        .add_local_dir(str(_COMP_DIR), "/workspace/competition", ignore=["__pycache__", "*.pyc"])
    )


blackwell_image = _build_training_image("public.ecr.aws/whitecircle/halo:blackwell-1.3.0")
hopper_image = _build_training_image("public.ecr.aws/whitecircle/halo:hopper-1.3.0")


@app.function(
    image=blackwell_image,
    gpu="B200",
    max_containers=2,
    single_use_containers=True,
    retries=0,
    startup_timeout=360,
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=10 * 60,
)
def smoke_b200() -> dict[str, Any]:
    """Verify B200 GPU runtime, Transformers 5.x model classes, and mounted checkout paths."""
    import torch
    import transformers
    from transformers import (
        Gemma4ForConditionalGeneration,
        GptOssForCausalLM,
        Inkling2LoopForConditionalGeneration,
        MuseGlimmerForConditionalGeneration,
    )

    if "/workspace" not in sys.path:
        sys.path.insert(0, "/workspace")
    import halo

    props = torch.cuda.get_device_properties(0)
    return {
        "ok": True,
        "gpu_name": str(props.name),
        "vram_gb": round(float(props.total_memory) / 1e9, 2),
        "torch": str(torch.__version__),
        "transformers": str(transformers.__version__),
        "halo_file": str(getattr(halo, "__file__", "")),
        "configs_mounted": len(list(Path("/workspace/competition/configs").glob("*.yaml"))),
        "classes": [
            str(MuseGlimmerForConditionalGeneration.__name__),
            str(GptOssForCausalLM.__name__),
            str(Inkling2LoopForConditionalGeneration.__name__),
            str(Gemma4ForConditionalGeneration.__name__),
        ],
    }


def _run_train_impl(
    *,
    mode: str,
    config_relpath: str,
    gpu_label: str,
    base_model_id: str = "",
    merge_lora_id: str = "",
    extra_args: list[str] | None = None,
) -> dict[str, Any]:
    """Run Halo SFT or Offline GRPO (with optional GPU pre-merge) inside Modal."""
    if "/workspace" not in sys.path:
        sys.path.insert(0, "/workspace")
    from huggingface_hub import HfApi, snapshot_download
    import yaml

    for d in ("/tmp/hf", "/tmp/hf/datasets", "/tmp/tmp", "/tmp/halo", "/tmp/out"):
        Path(d).mkdir(parents=True, exist_ok=True)
    os.chdir("/workspace")

    cfg_path = Path(config_relpath)
    if not cfg_path.is_file():
        raise FileNotFoundError(f"Missing Halo training config at /workspace/{config_relpath}")
    cfg_data = yaml.safe_load(cfg_path.read_text(encoding="utf-8")) or {}
    hf_token = os.environ.get("HF_TOKEN", "").strip()
    if not hf_token:
        raise RuntimeError("HF_TOKEN is required inside Modal training container")

    merge_s = 0.0
    merge_stats: list[dict[str, Any]] | None = None
    parsed_loras = parse_lora_ids(merge_lora_id)
    if parsed_loras:
        resolved_base = base_model_id.strip() or str(cfg_data.get("model_name_or_path") or "").strip()
        if not resolved_base or resolved_base.startswith("/tmp"):
            raise ValueError("--base-model-id is required when --merge-lora-id is set and config uses /tmp/sft-merged")
        merged_dir = Path("/tmp/sft-merged")
        if merged_dir.exists():
            shutil.rmtree(merged_dir)
        t_merge = time.monotonic()
        snapshot_download(
            repo_id=resolved_base,
            local_dir=str(merged_dir),
            ignore_patterns=["consolidated*.safetensors"],
            token=hf_token,
        )
        merge_stats = merge_lora_repos_in_place(
            merged_dir, parsed_loras, hf_token=hf_token, device="cuda", work_root=Path("/tmp")
        )
        merge_s = round(time.monotonic() - t_merge, 2)
        print(f"[pre-merge completed in {merge_s}s] {merge_stats}", flush=True)

    script_map = {
        "sft": "scripts/training/sft.py",
        "offline_grpo": "scripts/training/grpo/offline.py",
    }
    if mode not in script_map:
        raise ValueError(f"Unsupported mode {mode!r}; expected one of {sorted(script_map)}")

    cmd = ["python3", script_map[mode], config_relpath, *(extra_args or [])]
    print(f"[modal_train] gpu={gpu_label} cmd={' '.join(cmd)}", flush=True)
    t0 = time.monotonic()
    subprocess.run(cmd, check=True)
    wall_s = round(time.monotonic() - t0, 2)

    hub_model_id = str(cfg_data.get("hub_model_id") or "").strip()
    hub_sha: str | None = None
    hub_private: bool | None = None
    if hub_model_id:
        api = HfApi(token=hf_token)
        info = api.model_info(hub_model_id)
        hub_sha = info.sha
        hub_private = bool(info.private)

    result: dict[str, Any] = {
        "mode": mode,
        "config": config_relpath,
        "gpu": gpu_label,
        "wall_s": wall_s,
        "merge_s": merge_s,
        "hub_model_id": hub_model_id,
        "hub_sha": hub_sha,
        "hub_private": hub_private,
    }
    if merge_stats is not None:
        result["merge_stats"] = merge_stats
    return result


@app.function(
    image=blackwell_image,
    gpu="B200",
    max_containers=6,
    single_use_containers=True,
    retries=0,
    startup_timeout=360,
    ephemeral_disk=524288,
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=6 * 3600,
)
def train_b200(
    mode: str,
    config_relpath: str,
    base_model_id: str = "",
    merge_lora_id: str = "",
    extra_args: list[str] | None = None,
) -> dict[str, Any]:
    """Run Halo SFT or Offline GRPO on 1x NVIDIA B200 (180 GB)."""
    return _run_train_impl(
        mode=mode,
        config_relpath=config_relpath,
        gpu_label="B200",
        base_model_id=base_model_id,
        merge_lora_id=merge_lora_id,
        extra_args=extra_args,
    )


@app.function(
    image=hopper_image,
    gpu="H200",
    max_containers=6,
    single_use_containers=True,
    retries=0,
    startup_timeout=360,
    ephemeral_disk=524288,
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=6 * 3600,
)
def train_h200(
    mode: str,
    config_relpath: str,
    base_model_id: str = "",
    merge_lora_id: str = "",
    extra_args: list[str] | None = None,
) -> dict[str, Any]:
    """Run Halo SFT or Offline GRPO on 1x NVIDIA H200 (141 GB)."""
    return _run_train_impl(
        mode=mode,
        config_relpath=config_relpath,
        gpu_label="H200",
        base_model_id=base_model_id,
        merge_lora_id=merge_lora_id,
        extra_args=extra_args,
    )


@app.function(
    image=hopper_image,
    gpu="H100",
    max_containers=6,
    single_use_containers=True,
    retries=0,
    startup_timeout=360,
    ephemeral_disk=524288,
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=4 * 3600,
)
def train_h100(
    mode: str,
    config_relpath: str,
    base_model_id: str = "",
    merge_lora_id: str = "",
    extra_args: list[str] | None = None,
) -> dict[str, Any]:
    """Run Halo SFT or Offline GRPO on 1x NVIDIA H100 (80 GB)."""
    return _run_train_impl(
        mode=mode,
        config_relpath=config_relpath,
        gpu_label="H100",
        base_model_id=base_model_id,
        merge_lora_id=merge_lora_id,
        extra_args=extra_args,
    )


@app.local_entrypoint()
def main(
    mode: str = "sft",
    config: str = "",
    gpu: str = "b200",
    base_model_id: str = "",
    merge_lora_id: str = "",
    extra: str = "",
    out: str = "",
    smoke_only: bool = False,
) -> None:
    if smoke_only:
        print(json.dumps(smoke_b200.remote(), indent=2, sort_keys=True))
        return
    if not config:
        raise ValueError("--config is required unless --smoke-only is set")
    gpu_key = gpu.strip().lower()
    runners = {"b200": train_b200, "h200": train_h200, "h100": train_h100}
    if gpu_key not in runners:
        raise ValueError(f"Unsupported --gpu {gpu!r}; expected one of {sorted(runners)}")

    extra_list = shlex.split(extra) if extra.strip() else []
    summary = runners[gpu_key].remote(
        mode=mode,
        config_relpath=config,
        base_model_id=base_model_id,
        merge_lora_id=merge_lora_id,
        extra_args=extra_list,
    )
    if out:
        out_p = Path(out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True))
