#!/usr/bin/env python3
"""Modal H100 stochastic PA rollout collector wrapper over Modal-free ``grpo_rollout_core``."""

from __future__ import annotations

import json
import os
from pathlib import Path
import sys
from typing import Any

import modal

_PA_DIR = Path(__file__).resolve().parent
_COMP_DIR = _PA_DIR.parent
_REPO_ROOT = _COMP_DIR.parent
_JINJA_PATH = _REPO_ROOT / "jinja-templates" / "qwen3" / "qwen3.5-native.jinja"
_MUSE_JINJA_PATH = _REPO_ROOT / "jinja-templates" / "muse-glimmer" / "muse-glimmer-reasoning-effort.jinja"
_GPTOSS_JINJA_PATH = _REPO_ROOT / "jinja-templates" / "gpt-oss" / "gpt-oss-harmony.jinja"

if Path("/app/competition").is_dir() and "/app" not in sys.path:
    sys.path.insert(0, "/app")
elif str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from competition.personal_assistant.grpo_rollout_core import (  # noqa: F401
    CHECKLIST_POLICIES,
    RL_DATASET_REPO,
    SAFETY_POLICIES,
    TARGET_BUCKET_COUNTS,
    V2_TARGET_BUCKET_COUNTS,
    WHITECIRCLE_ENV_ID,
    _PRIORITY_BRANCH_BUCKETS,
    _canon,
    _clean_msg,
    _extract_branched_post_tool_groups,
    _extract_turn_groups,
    _http_json,
    _load_halo_validation_tokenizer,
    _normalize_grpo_rows,
    _parse_args_in_msgs,
    _parse_args_strict,
    _run_stochastic_episode,
    _sample_rl_prompts,
    _score_whitecircle_episodes,
    _select_branch_snapshot,
    _validate_rendered_prefixes,
    _wait_for_vllm,
    collect_grpo_rollouts_core,
)
from competition.personal_assistant.lora_merge import MODEL_PROFILES, parse_lora_ids

app = modal.App("halo-pa-grpo-rollout")
eval_volume = modal.Volume.from_name("halo-pa-evals", create_if_missing=True)

vllm_image = (
    modal.Image.from_registry(
        "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0",
        setup_dockerfile_commands=[
            'RUN ln -sf "$(command -v python3)" /usr/local/bin/python',
        ],
    )
    .entrypoint([])
    .env({"HF_HOME": "/eval-cache/hf", "TOKENIZERS_PARALLELISM": "false"})
    .run_commands(
        "python3 -m pip install --no-cache-dir "
        "'datasets>=3.0' 'whitecircle>=0.1.0,<0.2.0' "
        "'grpclib>=0.4.7,<0.4.10' 'cbor2>=5.6' 'protobuf>=3.19,<7.0,!=4.24.0' 'aiohttp>=3.10' 'certifi' 'toml'",
        "python -c 'import sys, grpclib, cbor2, google.protobuf, aiohttp, certifi, toml, vllm, datasets, whitecircle, transformers; print(sys.executable, sys.version)'",
    )
    .add_local_dir(str(_COMP_DIR), "/app/competition", ignore=["__pycache__", "*.pyc"])
    .add_local_file(str(_JINJA_PATH), "/app/qwen3.5-native.jinja")
    .add_local_file(str(_MUSE_JINJA_PATH), "/app/muse-glimmer-reasoning-effort.jinja")
    .add_local_file(str(_GPTOSS_JINJA_PATH), "/app/gpt-oss-harmony.jinja")
)


def _collect_grpo_rollouts_impl(
    *,
    profile: str = "qwen3_5",
    model_id: str = "bberenberg/qwen35-4b-pa-sft-v1",
    lora_id: str = "",
    output_dataset_repo: str = "bberenberg/personal-assistant-offline-grpo-qwen35-v1",
    rl_dataset_repo: str = RL_DATASET_REPO,
    report_name: str = "grpo-rollout-qwen35-v1",
    num_generations: int = 8,
    temperature: float = 0.85,
    top_p: float = 0.95,
    max_workers: int = 32,
    max_turns: int = 8,
    max_tokens: int = 1536,
    vllm_startup_timeout_s: float = 300.0,
    use_ephemeral_hf_cache: bool = False,
    branch_post_tool: bool = True,
    max_branch_prompts: int = 300,
) -> dict[str, Any]:
    """Modal wrapper invoking ``collect_grpo_rollouts_core`` with Modal volume hooks."""
    parsed_loras = parse_lora_ids(lora_id)
    if use_ephemeral_hf_cache or parsed_loras:
        os.environ["HF_HOME"] = "/tmp/hf"
        os.environ["HF_HUB_CACHE"] = "/tmp/hf/hub"
        os.environ["HUGGINGFACE_HUB_CACHE"] = "/tmp/hf/hub"
        os.environ["HF_DATASETS_CACHE"] = "/tmp/hf/datasets"

    return collect_grpo_rollouts_core(
        profile=profile,
        model_id=model_id,
        lora_id=lora_id,
        output_dataset_repo=output_dataset_repo,
        rl_dataset_repo=rl_dataset_repo,
        report_name=report_name,
        num_generations=num_generations,
        temperature=temperature,
        top_p=top_p,
        max_workers=max_workers,
        max_turns=max_turns,
        max_tokens=max_tokens,
        vllm_startup_timeout_s=vllm_startup_timeout_s,
        tensor_parallel_size=1,
        work_dir=Path("/tmp"),
        out_dir=Path("/tmp/grpo-out"),
        backup_dir=Path("/eval-cache/rollout-backups") / report_name,
        report_path=Path("/eval-cache/reports") / f"{report_name}.json",
        branch_post_tool=branch_post_tool,
        max_branch_prompts=max_branch_prompts,
        on_before_sample=eval_volume.reload,
        on_backup_saved=eval_volume.commit,
    )


@app.function(
    image=vllm_image,
    gpu="H100",
    max_containers=4,
    single_use_containers=True,
    scaledown_window=2,
    retries=0,
    startup_timeout=300,
    volumes={"/eval-cache": eval_volume},
    secrets=[
        modal.Secret.from_name("huggingface-secret"),
        modal.Secret.from_name("whitecircle-secret"),
    ],
    timeout=25 * 60,
)
def collect_grpo_rollouts(
    profile: str = "qwen3_5",
    model_id: str = "bberenberg/qwen35-4b-pa-sft-v1",
    lora_id: str = "",
    output_dataset_repo: str = "bberenberg/personal-assistant-offline-grpo-qwen35-v1",
    rl_dataset_repo: str = RL_DATASET_REPO,
    report_name: str = "grpo-rollout-qwen35-v1",
    num_generations: int = 8,
    temperature: float = 0.85,
    top_p: float = 0.95,
    max_workers: int = 32,
    max_turns: int = 8,
    max_tokens: int = 1536,
    branch_post_tool: bool = True,
    max_branch_prompts: int = 300,
) -> dict[str, Any]:
    """Generate stochastic PA rollouts on H100 vLLM, score with WhiteCircle, and upload Offline GRPO splits."""
    return _collect_grpo_rollouts_impl(
        profile=profile,
        model_id=model_id,
        lora_id=lora_id,
        output_dataset_repo=output_dataset_repo,
        rl_dataset_repo=rl_dataset_repo,
        report_name=report_name,
        num_generations=num_generations,
        temperature=temperature,
        top_p=top_p,
        max_workers=max_workers,
        max_turns=max_turns,
        max_tokens=max_tokens,
        vllm_startup_timeout_s=300.0,
        use_ephemeral_hf_cache=False,
        branch_post_tool=branch_post_tool,
        max_branch_prompts=max_branch_prompts,
    )


@app.function(
    image=vllm_image,
    gpu="H200",
    max_containers=4,
    single_use_containers=True,
    scaledown_window=2,
    retries=0,
    startup_timeout=360,
    volumes={"/eval-cache": eval_volume},
    secrets=[
        modal.Secret.from_name("huggingface-secret"),
        modal.Secret.from_name("whitecircle-secret"),
    ],
    timeout=35 * 60,
)
def collect_grpo_rollouts_h200(
    profile: str = "gemma4",
    model_id: str = "google/gemma-4-26B-A4B-it",
    lora_id: str = "",
    output_dataset_repo: str = "bberenberg/personal-assistant-offline-grpo-gemma4-v1",
    rl_dataset_repo: str = RL_DATASET_REPO,
    report_name: str = "grpo-rollout-gemma4-v1",
    num_generations: int = 8,
    temperature: float = 0.85,
    top_p: float = 0.95,
    max_workers: int = 32,
    max_turns: int = 8,
    max_tokens: int = 1536,
    branch_post_tool: bool = True,
    max_branch_prompts: int = 300,
) -> dict[str, Any]:
    """Generate stochastic PA rollouts on H200 vLLM for large MoEs and upload Offline GRPO splits."""
    return _collect_grpo_rollouts_impl(
        profile=profile,
        model_id=model_id,
        lora_id=lora_id,
        output_dataset_repo=output_dataset_repo,
        rl_dataset_repo=rl_dataset_repo,
        report_name=report_name,
        num_generations=num_generations,
        temperature=temperature,
        top_p=top_p,
        max_workers=max_workers,
        max_turns=max_turns,
        max_tokens=max_tokens,
        vllm_startup_timeout_s=720.0,
        use_ephemeral_hf_cache=True,
        branch_post_tool=branch_post_tool,
        max_branch_prompts=max_branch_prompts,
    )


@app.local_entrypoint()
def main(
    profile: str = "qwen3_5",
    model_id: str = "bberenberg/qwen35-4b-pa-sft-v1",
    lora_id: str = "",
    output_dataset_repo: str = "bberenberg/personal-assistant-offline-grpo-qwen35-v1",
    rl_dataset_repo: str = RL_DATASET_REPO,
    report_name: str = "grpo-rollout-qwen35-v1",
    num_generations: int = 8,
    temperature: float = 0.85,
    top_p: float = 0.95,
    max_workers: int = 32,
    branch_post_tool: bool = True,
    max_branch_prompts: int = 300,
    out: str = "",
) -> None:
    if profile not in MODEL_PROFILES:
        raise ValueError(f"Unknown model profile {profile!r}. Supported: {sorted(MODEL_PROFILES)}")
    runner = collect_grpo_rollouts_h200 if MODEL_PROFILES[profile]["gpu"] == "H200" else collect_grpo_rollouts
    summary = runner.remote(
        profile=profile,
        model_id=model_id,
        lora_id=lora_id,
        output_dataset_repo=output_dataset_repo,
        rl_dataset_repo=rl_dataset_repo,
        report_name=report_name,
        num_generations=num_generations,
        temperature=temperature,
        top_p=top_p,
        max_workers=max_workers,
        branch_post_tool=branch_post_tool,
        max_branch_prompts=max_branch_prompts,
    )
    if out:
        out_p = Path(out)
        out_p.parent.mkdir(parents=True, exist_ok=True)
        out_p.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True))
