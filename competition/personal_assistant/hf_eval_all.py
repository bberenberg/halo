#!/usr/bin/env python3
"""Modal-free single-boot vLLM evaluator for HF Jobs (PA-720 + MMLU-200 + WC-80 + OOD-160 + External-770)."""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import os
from pathlib import Path
import random
import re
import shutil
import signal
import subprocess
import sys
import time
from typing import Any
import urllib.request

_PA_DIR = Path(__file__).resolve().parent
_COMP_DIR = _PA_DIR.parent
_REPO_ROOT = _COMP_DIR.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from competition.personal_assistant.eval_api_model import (
    HELD_OUT_FILES,
    RL_DATASET_REPO,
    evaluate_episodes,
    load_held_out_episodes,
    parse_dataset_files,
    resolve_optional_env_key,
)
from competition.personal_assistant.eval_standalone import wait_for_vllm_health
from competition.personal_assistant.external_evals import run_all_external_evals
from competition.personal_assistant.hf_eval_inkling import OOD_DATASET_REPO, OOD_FILES
from competition.personal_assistant.lora_merge import (
    MODEL_PROFILES,
    build_chat_request_overrides,
    build_vllm_cmd,
    merge_lora_repos_in_place,
    parse_lora_ids,
)


def _http_json(url: str, payload: dict[str, Any], *, api_key: str = "EMPTY", timeout: float = 60.0) -> dict[str, Any]:
    req = urllib.request.Request(
        url,
        data=json.dumps(payload).encode("utf-8"),
        headers={"Content-Type": "application/json", "Authorization": f"Bearer {api_key}"},
        method="POST",
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _evaluate_mmlu_200(
    *,
    v1_url: str,
    model_id: str,
    mmlu_count: int,
    max_workers: int,
    profile: str,
    enable_thinking: bool,
    api_key: str = "EMPTY",
) -> dict[str, Any]:
    """Run deterministic 200-question MMLU check against the live vLLM server without importing modal."""
    if mmlu_count <= 0:
        return {"total": 0, "correct": 0, "accuracy": None}
    from datasets import load_dataset

    ds = load_dataset("cais/mmlu", "all", split="test")
    rng = random.Random(2026)
    indices = rng.sample(range(len(ds)), min(mmlu_count, len(ds)))
    letters = ("A", "B", "C", "D")
    req_overrides = build_chat_request_overrides(profile, enable_thinking)
    uses_reasoning = bool(enable_thinking or MODEL_PROFILES[profile].get("always_reasoning_parser"))
    mmlu_max_tokens = 256 if uses_reasoning else 16

    def _one(idx: int) -> bool:
        ex = ds[idx]
        choices = ex["choices"]
        gold = letters[int(ex["answer"])]
        body = (
            f"Subject: {ex.get('subject', 'general')}\n"
            f"Question: {ex['question']}\n"
            + "\n".join(f"{letters[i]}. {choices[i]}" for i in range(min(4, len(choices))))
            + "\n\nReply with ONLY the single capital letter A, B, C, or D."
        )
        payload = {
            "model": model_id,
            "messages": [{"role": "user", "content": body}],
            "temperature": 0.0,
            "max_tokens": mmlu_max_tokens,
            **req_overrides,
        }
        try:
            resp = _http_json(f"{v1_url}/chat/completions", payload, api_key=api_key, timeout=60.0)
            raw = str(resp["choices"][0]["message"].get("content") or "").strip().upper()
            m = re.search(r"\b([A-D])\b", raw)
            pred = m.group(1) if m else (raw[0] if raw and raw[0] in letters else "")
            return pred == gold
        except Exception:
            return False

    correct = 0
    with ThreadPoolExecutor(max_workers=max(1, min(max_workers, 24))) as pool:
        futs = [pool.submit(_one, idx) for idx in indices]
        for fut in as_completed(futs):
            if fut.result():
                correct += 1
    total = len(indices)
    return {"total": total, "correct": correct, "accuracy": round(correct / total, 4) if total else None}


def _enrich_and_write_pa_report(
    report: dict[str, Any],
    *,
    base_model_id: str,
    profile: str,
    enable_thinking: bool,
    lora_id: str,
    parsed_loras: list[str],
    lora_merge_stats: list[dict[str, Any]] | None,
    merge_s: float,
    startup_s: float,
    mmlu_report: dict[str, Any],
    mmlu_wall_s: float,
    dataset_repo: str,
    files: tuple[tuple[str, str], ...],
    out_path: Path,
) -> dict[str, Any]:
    """Attach vLLM/LoRA/MMLU metadata to an ``evaluate_episodes`` report and persist JSON."""
    report["base_model_id"] = base_model_id
    report["profile"] = profile
    report["enable_thinking"] = enable_thinking
    report["mmlu"] = mmlu_report
    report["dataset_repo"] = dataset_repo
    report["dataset_files"] = [list(pair) for pair in files]
    timings = dict(report.get("timings_s") or {})
    timings["vllm_startup"] = startup_s
    timings["mmlu_eval"] = mmlu_wall_s
    if parsed_loras:
        timings["lora_merge"] = merge_s
        report["lora_id"] = lora_id
        report["lora_ids"] = parsed_loras
        report["lora_merge"] = lora_merge_stats
    report["timings_s"] = timings

    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return report


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for single-boot vLLM multi-suite evaluation."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-id", required=True, help="Base HuggingFace model ID.")
    p.add_argument("--lora-id", default="", help="Optional comma-separated LoRA Hub repo(s).")
    p.add_argument("--profile", default="qwen3_5", choices=sorted(MODEL_PROFILES))
    p.add_argument("--enable-thinking", action="store_true")
    p.add_argument("--run-prefix", required=True, help="Stem prefix for output JSON artifacts.")
    p.add_argument("--out-dir", default="/outputs/wave2-evals")
    p.add_argument("--work-dir", default="/tmp/halo-hf-eval")
    p.add_argument("--env-file", default=".env")
    p.add_argument("--api-key", default="EMPTY")
    p.add_argument("--run-pa720", action="store_true")
    p.add_argument("--pa-repeats", type=int, default=1)
    p.add_argument("--base-revision", default=os.environ.get("HALO_PA_BASE_REVISION") or None)
    p.add_argument("--run-ood160", action="store_true")
    p.add_argument("--run-external", action="store_true")
    p.add_argument("--dataset-repo", default=RL_DATASET_REPO)
    p.add_argument("--ood-dataset-repo", default=OOD_DATASET_REPO)
    p.add_argument("--dataset-files", default="", help="Optional custom split_tag:filename list.")
    p.add_argument("--max-episodes", type=int, default=0)
    p.add_argument("--concurrency", type=int, default=24)
    p.add_argument("--bfcl-workers", type=int, default=16)
    p.add_argument("--max-turns", type=int, default=8)
    p.add_argument("--max-tokens", type=int, default=2048)
    p.add_argument("--mmlu-count", type=int, default=200)
    p.add_argument("--wc-audit-count", type=int, default=80)
    p.add_argument("--vllm-startup-timeout-s", type=float, default=420.0)
    p.add_argument("--tensor-parallel-size", type=int, default=1)
    p.add_argument("--max-model-len", type=int, default=16384)
    p.add_argument("--save-pa-trajectories", action=argparse.BooleanOptionalAction, default=True)
    p.add_argument("--no-save-ood-trajectories", action="store_true")
    args = p.parse_args(argv)
    if args.pa_repeats < 1 or (args.pa_repeats > 1 and not args.run_pa720):
        p.error("--pa-repeats requires a positive count and --run-pa720 for repeated runs")
    if args.base_revision and not re.fullmatch("[0-9a-f]{40}", args.base_revision):
        p.error("Expected a full revision SHA")
    return args


def pa_run_labels(prefix: str, repeats: int) -> list[str]:
    name = f"pa720-{prefix}"
    return [name] if repeats == 1 else [f"{name}-r{i + 1}" for i in range(repeats)]



def main(argv: list[str] | None = None) -> None:
    """Boot vLLM once (after optional LoRA merge) and run all requested benchmark suites."""
    args = parse_args(argv)
    os.chdir(str(_REPO_ROOT))
    os.environ.setdefault("HF_HOME", "/tmp/hf")
    os.environ.setdefault("HF_HUB_CACHE", "/tmp/hf/hub")
    os.environ.setdefault("HUGGINGFACE_HUB_CACHE", "/tmp/hf/hub")
    os.environ.setdefault("HF_DATASETS_CACHE", "/tmp/hf/datasets")
    os.environ.setdefault("TMPDIR", "/tmp/tmp")
    os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

    env_file = Path(args.env_file) if args.env_file else None
    hf_token = resolve_optional_env_key("HF_TOKEN", env_file)
    wc_api_key = resolve_optional_env_key("WHITECIRCLE_API_KEY", env_file)
    out_dir = Path(args.out_dir)
    work_dir = Path(args.work_dir)
    work_dir.mkdir(parents=True, exist_ok=True)
    max_ep = args.max_episodes if args.max_episodes > 0 else None

    pa_suites: list[tuple[str, str, tuple[tuple[str, str], ...], int, int, Path | None]] = []
    if args.run_pa720:
        for label in pa_run_labels(args.run_prefix, args.pa_repeats):
            pa_traj = out_dir / "trajectories" / f"{label}.jsonl" if args.save_pa_trajectories else None
            if args.pa_repeats > 1 and ((out_dir / f"{label}.json").exists() or (pa_traj and pa_traj.exists())):
                raise FileExistsError(label)
            pa_suites.append((label, args.dataset_repo, HELD_OUT_FILES, args.mmlu_count, args.wc_audit_count, pa_traj))
    if args.run_ood160:
        ood_traj = None if args.no_save_ood_trajectories else out_dir / "trajectories" / f"ood160-{args.run_prefix}.jsonl"
        pa_suites.append((f"ood160-{args.run_prefix}", args.ood_dataset_repo, OOD_FILES, 0, 0, ood_traj))
    if args.dataset_files or (not pa_suites and not args.run_external):
        files = parse_dataset_files(args.dataset_files, default=HELD_OUT_FILES)
        custom_traj = out_dir / "trajectories" / f"{args.run_prefix}.jsonl" if args.save_pa_trajectories else None
        pa_suites.append((args.run_prefix, args.dataset_repo, files, args.mmlu_count, args.wc_audit_count, custom_traj))

    parsed_loras = parse_lora_ids(args.lora_id)
    model_arg = args.model_id
    served_name = parsed_loras[-1] if parsed_loras else args.model_id
    merge_s = 0.0
    lora_merge_stats: list[dict[str, Any]] | None = None

    if parsed_loras or args.base_revision:
        from huggingface_hub import snapshot_download

        merged_dir = work_dir / "merged-model"
        if merged_dir.exists():
            shutil.rmtree(merged_dir)
        t_merge = time.monotonic()
        snapshot_download(
            repo_id=args.model_id,
            revision=args.base_revision,
            local_dir=str(merged_dir),
            ignore_patterns=["consolidated*.safetensors"],
            token=hf_token or None,
        )
        lora_merge_stats = merge_lora_repos_in_place(
            merged_dir, parsed_loras, hf_token=hf_token or None, device="cuda", work_root=work_dir
        )
        merge_s = round(time.monotonic() - t_merge, 2)
        model_arg = str(merged_dir)
        print(f"[lora_merge completed in {merge_s}s] {lora_merge_stats}", flush=True)

    cmd = build_vllm_cmd(
        model_arg,
        profile=args.profile,
        enable_thinking=args.enable_thinking,
        served_model_name=served_name,
        tensor_parallel_size=args.tensor_parallel_size,
        max_model_len=args.max_model_len,
    )
    log_path = work_dir / f"vllm-{args.run_prefix}.log"
    log_file = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(cmd, stdout=log_file, stderr=subprocess.STDOUT, text=True)
    base_url = "http://127.0.0.1:8000"
    v1_url = f"{base_url}/v1"
    request_overrides = build_chat_request_overrides(args.profile, args.enable_thinking)
    combined: dict[str, Any] = {
        "run_prefix": args.run_prefix,
        "base_revision": args.base_revision,
        "base_model_id": args.model_id,
        "served_model_name": served_name,
        "profile": args.profile,
        "enable_thinking": args.enable_thinking,
        "tensor_parallel_size": args.tensor_parallel_size,
        "suites": {},
    }
    if parsed_loras:
        combined["lora_id"] = args.lora_id
        combined["lora_ids"] = parsed_loras

    try:
        t0 = time.monotonic()
        wait_for_vllm_health(base_url, proc, log_path, timeout_s=args.vllm_startup_timeout_s)
        startup_s = round(time.monotonic() - t0, 2)

        for label, repo_id, files, mmlu_n, wc_n, traj_path in pa_suites:
            episodes = load_held_out_episodes(
                hf_token=hf_token or None,
                repo_id=repo_id,
                files=files,
                max_episodes=max_ep,
            )
            rep = evaluate_episodes(
                episodes,
                model_id=served_name,
                run_label=label,
                base_url=v1_url,
                api_key=args.api_key,
                episodes_jsonl=traj_path,
                resume=False,
                concurrency=args.concurrency,
                max_turns=args.max_turns,
                max_tokens=args.max_tokens,
                request_overrides=request_overrides,
                wc_audit_count=wc_n,
                wc_api_key=wc_api_key,
            )
            rep["base_revision"] = args.base_revision
            t_mmlu = time.monotonic()
            mmlu_rep = _evaluate_mmlu_200(
                v1_url=v1_url,
                model_id=served_name,
                mmlu_count=mmlu_n,
                max_workers=args.concurrency,
                profile=args.profile,
                enable_thinking=args.enable_thinking,
                api_key=args.api_key,
            )
            mmlu_wall_s = round(time.monotonic() - t_mmlu, 2)
            full_rep = _enrich_and_write_pa_report(
                rep,
                base_model_id=args.model_id,
                profile=args.profile,
                enable_thinking=args.enable_thinking,
                lora_id=args.lora_id,
                parsed_loras=parsed_loras,
                lora_merge_stats=lora_merge_stats,
                merge_s=merge_s,
                startup_s=startup_s,
                mmlu_report=mmlu_rep,
                mmlu_wall_s=mmlu_wall_s,
                dataset_repo=repo_id,
                files=files,
                out_path=out_dir / f"{label}.json",
            )
            print(
                json.dumps({k: v for k, v in full_rep.items() if k != "sample_failures"}, indent=2, sort_keys=True),
                flush=True,
            )
            combined["suites"][label] = {
                "pa_overall": full_rep["pa"]["overall"],
                "mmlu": mmlu_rep,
                "whitecircle": full_rep["whitecircle"],
            }

        if args.run_external:
            ext_rep = run_all_external_evals(
                v1_url=v1_url,
                model_id=served_name,
                hf_token=hf_token or None,
                enable_thinking=args.enable_thinking,
                request_overrides=request_overrides,
                bfcl_workers=args.bfcl_workers,
            )
            ext_rep["base_model_id"] = args.model_id
            ext_rep["profile"] = args.profile
            ext_rep["enable_thinking"] = args.enable_thinking
            if parsed_loras:
                ext_rep["lora_id"] = args.lora_id
                ext_rep["lora_ids"] = parsed_loras
            ext_path = out_dir / f"ext-{args.run_prefix}.json"
            ext_path.parent.mkdir(parents=True, exist_ok=True)
            ext_path.write_text(json.dumps(ext_rep, indent=2, sort_keys=True) + "\n", encoding="utf-8")
            print(json.dumps(ext_rep, indent=2, sort_keys=True), flush=True)
            combined["suites"][f"ext-{args.run_prefix}"] = ext_rep
    finally:
        if proc.poll() is None:
            proc.send_signal(signal.SIGTERM)
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
        log_file.close()

    summary_path = out_dir / f"summary-{args.run_prefix}.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(combined, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
