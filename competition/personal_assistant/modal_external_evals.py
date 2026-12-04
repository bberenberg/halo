#!/usr/bin/env python3
"""Modal GPU runner for independent public third-party evaluations (BFCL v3, IFEval, MMLU-Pro, InjecAgent)."""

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

import modal

_PA_DIR = Path(__file__).resolve().parent
_COMP_DIR = _PA_DIR.parent
_REPO_ROOT = _COMP_DIR.parent

if Path("/app/competition").is_dir() and "/app" not in sys.path:
    sys.path.insert(0, "/app")
elif str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from competition.personal_assistant.external_evals import run_all_external_evals
from competition.personal_assistant.lora_merge import (
    MODEL_PROFILES,
    build_chat_request_overrides,
    build_vllm_cmd,
    merge_lora_repos_in_place,
    parse_lora_ids,
)
from competition.personal_assistant.modal_eval import eval_volume, vllm_image
from competition.personal_assistant.modal_grpo_rollout import _wait_for_vllm

app = modal.App("halo-pa-external-evals")


def _run_external_impl(
    *,
    profile: str,
    model_id: str,
    lora_id: str,
    report_name: str,
    enable_thinking: bool,
    startup_timeout_s: float,
) -> dict[str, Any]:
    if "/app" not in sys.path:
        sys.path.insert(0, "/app")
    from huggingface_hub import snapshot_download

    parsed_loras = parse_lora_ids(lora_id)
    os.environ["HF_HOME"] = "/tmp/hf"
    os.environ["HF_HUB_CACHE"] = "/tmp/hf/hub"
    os.environ["HUGGINGFACE_HUB_CACHE"] = "/tmp/hf/hub"
    os.environ["HF_DATASETS_CACHE"] = "/tmp/hf/datasets"

    hf_token = os.environ.get("HF_TOKEN", "").strip() or None
    model_arg = model_id
    served_name = parsed_loras[-1] if parsed_loras else model_id
    merge_stats = None
    if parsed_loras:
        merged_dir = Path("/tmp/ext-merged")
        if merged_dir.exists():
            shutil.rmtree(merged_dir)
        snapshot_download(
            repo_id=model_id,
            local_dir=str(merged_dir),
            ignore_patterns=["consolidated*.safetensors"],
            token=hf_token,
        )
        merge_stats = merge_lora_repos_in_place(
            merged_dir, parsed_loras, hf_token=hf_token, device="cuda", work_root=Path("/tmp")
        )
        model_arg = str(merged_dir)

    cmd = build_vllm_cmd(
        model_arg, profile=profile, enable_thinking=enable_thinking, served_model_name=served_name
    )
    log_path = Path(f"/tmp/vllm-ext-{report_name}.log")
    log_file = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT, text=True)
    t0 = time.monotonic()
    try:
        _wait_for_vllm("http://127.0.0.1:8000", proc, log_path, timeout_s=startup_timeout_s)
        rep = run_all_external_evals(
            v1_url="http://127.0.0.1:8000/v1",
            model_id=served_name,
            hf_token=hf_token,
            enable_thinking=enable_thinking,
            request_overrides=build_chat_request_overrides(profile, enable_thinking),
            bfcl_workers=16,
        )
    finally:
        if proc.poll() is None:
            proc.send_signal(signal.SIGTERM)
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
        log_file.close()

    rep["base_model"] = model_id
    rep["lora_id"] = lora_id
    rep["profile"] = profile
    rep["merge_stats"] = merge_stats
    rep["total_wall_s"] = round(time.monotonic() - t0, 2)
    eval_volume.reload()
    out_p = Path("/eval-cache/reports") / f"{report_name}.json"
    out_p.parent.mkdir(parents=True, exist_ok=True)
    out_p.write_text(json.dumps(rep, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    eval_volume.commit()
    return rep


@app.function(
    image=vllm_image,
    gpu="H100",
    max_containers=4,
    single_use_containers=True,
    retries=0,
    startup_timeout=360,
    volumes={"/eval-cache": eval_volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=30 * 60,
)
def eval_external_h100(
    profile: str = "qwen3_5",
    model_id: str = "Qwen/Qwen3.5-4B",
    lora_id: str = "",
    report_name: str = "ext-eval",
    enable_thinking: bool = False,
) -> dict[str, Any]:
    return _run_external_impl(
        profile=profile,
        model_id=model_id,
        lora_id=lora_id,
        report_name=report_name,
        enable_thinking=enable_thinking,
        startup_timeout_s=360.0,
    )


@app.function(
    image=vllm_image,
    gpu="H200",
    max_containers=4,
    single_use_containers=True,
    retries=0,
    startup_timeout=720,
    volumes={"/eval-cache": eval_volume},
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=40 * 60,
)
def eval_external_h200(
    profile: str = "gemma4",
    model_id: str = "google/gemma-4-26B-A4B-it",
    lora_id: str = "",
    report_name: str = "ext-eval",
    enable_thinking: bool = False,
) -> dict[str, Any]:
    return _run_external_impl(
        profile=profile,
        model_id=model_id,
        lora_id=lora_id,
        report_name=report_name,
        enable_thinking=enable_thinking,
        startup_timeout_s=720.0,
    )


@app.local_entrypoint()
def main(
    profile: str = "qwen3_5",
    model_id: str = "Qwen/Qwen3.5-4B",
    lora_id: str = "",
    report_name: str = "ext-eval",
    enable_thinking: bool = False,
    out: str = "",
) -> None:
    if profile not in MODEL_PROFILES:
        raise ValueError(f"Unknown profile {profile!r}")
    runner = eval_external_h200 if MODEL_PROFILES[profile]["gpu"] == "H200" else eval_external_h100
    rep = runner.remote(
        profile=profile,
        model_id=model_id,
        lora_id=lora_id,
        report_name=report_name,
        enable_thinking=enable_thinking,
    )
    if out:
        p = Path(out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(rep, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(rep, indent=2, sort_keys=True))
