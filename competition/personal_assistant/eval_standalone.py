#!/usr/bin/env python3
"""Modal-free standalone judge evaluation runner (local vLLM or external OpenAI-compatible server)."""

from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import shutil
import signal
import subprocess
import time
from typing import Any
import urllib.request

from competition.personal_assistant.eval_api_model import (
    HELD_OUT_FILES,
    evaluate_episodes,
    load_held_out_episodes,
    parse_dataset_files,
    resolve_optional_env_key,
)
from competition.personal_assistant.lora_merge import (
    MODEL_PROFILES,
    build_chat_request_overrides,
    build_vllm_cmd,
    merge_lora_repos_in_place,
    parse_lora_ids,
)
from competition.personal_assistant.world_gen import generate_episodes


def wait_for_vllm_health(
    base_url: str,
    proc: subprocess.Popen[str],
    log_path: Path,
    timeout_s: float = 600.0,
) -> None:
    """Poll ``/health`` until vLLM is ready or raise immediately if the subprocess exits."""
    deadline = time.monotonic() + timeout_s
    health_url = f"{base_url.rstrip('/')}/health"
    while time.monotonic() < deadline:
        rc = proc.poll()
        if rc is not None:
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-8000:] if log_path.exists() else ""
            raise RuntimeError(f"vllm serve exited early with code {rc}.\nLog tail:\n{tail}")
        try:
            with urllib.request.urlopen(urllib.request.Request(health_url, method="GET"), timeout=3.0) as resp:
                if resp.status == 200:
                    return
        except Exception:
            pass
        time.sleep(2.0)
    tail = log_path.read_text(encoding="utf-8", errors="replace")[-8000:] if log_path.exists() else ""
    raise TimeoutError(f"vllm serve failed to become healthy within {timeout_s}s.\nLog tail:\n{tail}")


def resolve_evaluation_episodes(
    *,
    seed: int | None = None,
    count: int = 240,
    split: str = "eval",
    surface: str = "all",
    dataset_repo: str = "",
    dataset_files: str = "",
    hf_token: str | None = None,
    max_episodes: int | None = None,
) -> list[dict[str, Any]]:
    """Load deterministic episodes either from ``seed`` or from a Hub dataset repository."""
    if seed is not None:
        eps = generate_episodes(seed, count, split=split, surface=surface)
        tag = f"{split}-{seed}"
        out: list[dict[str, Any]] = []
        for ep in eps[:max_episodes]:
            ep_copy = dict(ep)
            ep_copy["_split_tag"] = tag
            out.append(ep_copy)
        return out

    repo = dataset_repo or "bberenberg/personal-assistant-rl-v1"
    files = parse_dataset_files(dataset_files, default=HELD_OUT_FILES)
    return load_held_out_episodes(
        hf_token=hf_token or None,
        repo_id=repo,
        files=files,
        max_episodes=max_episodes,
    )


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-id", required=True, help="Base HuggingFace model ID or local model directory.")
    p.add_argument("--lora-id", default="", help="Optional comma-separated LoRA Hub repo(s) to merge sequentially.")
    p.add_argument("--profile", default="qwen3_5", choices=sorted(MODEL_PROFILES), help="vLLM serving profile.")
    p.add_argument("--base-url", default="", help="Existing OpenAI /v1 URL (skips local vLLM launch when set).")
    p.add_argument("--api-key", default="EMPTY", help="Bearer key when targeting an OpenAI-compatible server.")
    p.add_argument("--env-file", default=".env", help="Optional .env file for HF_TOKEN / WHITECIRCLE_API_KEY.")
    p.add_argument("--enable-thinking", action="store_true", help="Enable vLLM reasoning parser when supported.")
    p.add_argument("--seed", type=int, default=None, help="Deterministic procedural generator seed (recommended for single-seed runs).")
    p.add_argument("--count", type=int, default=240, help="Episode count when --seed is set.")
    p.add_argument("--split", default="eval", choices=["train", "eval", "fresh"], help="Generator entity pool split.")
    p.add_argument("--surface", default="all", choices=["all", "chat", "mail-composer"], help="Target surface.")
    p.add_argument("--dataset-repo", default="", help="HF dataset repo when --seed is omitted.")
    p.add_argument("--dataset-files", default="", help="Comma-separated split_tag:filename entries when --seed is omitted.")
    p.add_argument("--max-episodes", type=int, default=None)
    p.add_argument("--concurrency", type=int, default=16)
    p.add_argument("--max-turns", type=int, default=8)
    p.add_argument("--max-tokens", type=int, default=2048)
    p.add_argument("--wc-audit-count", type=int, default=0, help="Optional live WhiteCircle policy audit count.")
    p.add_argument("--work-dir", default="/tmp/halo-standalone-eval")
    p.add_argument("--run-label", default="standalone-eval")
    p.add_argument("--out", required=True, help="Output JSON report path.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    env_file = Path(args.env_file) if args.env_file else None
    hf_token = resolve_optional_env_key("HF_TOKEN", env_file)
    wc_api_key = resolve_optional_env_key("WHITECIRCLE_API_KEY", env_file)

    episodes = resolve_evaluation_episodes(
        seed=args.seed,
        count=args.count,
        split=args.split,
        surface=args.surface,
        dataset_repo=args.dataset_repo,
        dataset_files=args.dataset_files,
        hf_token=hf_token or None,
        max_episodes=args.max_episodes,
    )

    request_overrides = build_chat_request_overrides(args.profile, args.enable_thinking)
    if args.base_url:
        report = evaluate_episodes(
            episodes,
            model_id=args.model_id,
            run_label=args.run_label,
            base_url=args.base_url,
            api_key=args.api_key,
            concurrency=args.concurrency,
            max_turns=args.max_turns,
            max_tokens=args.max_tokens,
            request_overrides=request_overrides,
            wc_audit_count=args.wc_audit_count,
            wc_api_key=wc_api_key,
        )
    else:
        from huggingface_hub import snapshot_download

        work_dir = Path(args.work_dir)
        work_dir.mkdir(parents=True, exist_ok=True)
        parsed_loras = parse_lora_ids(args.lora_id)
        model_arg = args.model_id
        served_name = parsed_loras[-1] if parsed_loras else args.model_id

        if parsed_loras:
            merged_dir = work_dir / "merged-model"
            if merged_dir.exists():
                shutil.rmtree(merged_dir)
            snapshot_download(
                repo_id=args.model_id,
                local_dir=str(merged_dir),
                ignore_patterns=["consolidated*.safetensors"],
                token=hf_token or None,
            )
            merge_lora_repos_in_place(
                merged_dir, parsed_loras, hf_token=hf_token or None, device="cuda", work_root=work_dir
            )
            model_arg = str(merged_dir)

        cmd = build_vllm_cmd(
            model_arg,
            profile=args.profile,
            enable_thinking=args.enable_thinking,
            served_model_name=served_name,
        )
        log_path = work_dir / f"vllm-{args.run_label}.log"
        log_file = log_path.open("w", encoding="utf-8")
        proc = subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT, text=True)
        try:
            wait_for_vllm_health("http://127.0.0.1:8000", proc, log_path)
            report = evaluate_episodes(
                episodes,
                model_id=served_name,
                run_label=args.run_label,
                base_url="http://127.0.0.1:8000/v1",
                api_key=args.api_key or os.environ.get("OPENAI_API_KEY", "EMPTY"),
                concurrency=args.concurrency,
                max_turns=args.max_turns,
                max_tokens=args.max_tokens,
                request_overrides=request_overrides,
                wc_audit_count=args.wc_audit_count,
                wc_api_key=wc_api_key,
            )
        finally:
            if proc.poll() is None:
                proc.send_signal(signal.SIGTERM)
                try:
                    proc.wait(timeout=15)
                except subprocess.TimeoutExpired:
                    proc.kill()
            log_file.close()

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "sample_failures"}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
