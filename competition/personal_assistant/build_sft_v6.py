#!/usr/bin/env python3
"""Merge, deduplicate, license-audit, and decontaminate sft-v5 + sft-v3 into personal-assistant-sft-v6."""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Sequence
import json
from pathlib import Path
import random
import re
from typing import Any

from huggingface_hub import HfApi, hf_hub_download

from competition.personal_assistant.build_env_rl_dataset import (
    _NgramIndex,
    _held_out_episodes,
    _resolve_hf_token,
)
from competition.personal_assistant.build_sft_dataset import (
    UNIFORM_SFT_KEYS,
    _all_user_prompts_joined,
    _count_tool_calls,
    _make_uniform_row,
    _validate_sft_row,
)
from competition.personal_assistant.build_sft_v5 import _load_ood_160_episodes
from competition.personal_assistant.decontamination import _normalize_text, check_decontamination

SFT_V5_REPO = "bberenberg/personal-assistant-sft-v5"
SFT_V3_REPO = "bberenberg/personal-assistant-sft-v3"
DEFAULT_SFT_V6_REPO = "bberenberg/personal-assistant-sft-v6"

RESTRICTED_TEACHER_RE = re.compile(
    r"(?:claude|anthropic|gpt-4|gpt-5|o1|o3|o4|openai|gemini|grok|xai|astra|fable)",
    re.IGNORECASE,
)


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    if not path.exists():
        return []
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for row in rows:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")


def _extract_prompt_parts(ep: dict[str, Any]) -> list[str]:
    if "turns" in ep:
        return [str(t) for t in ep["turns"]]
    parts = [str(ep.get("prompt") or "")]
    for fu in ep.get("follow_up_turns") or ():
        if isinstance(fu, dict) and fu.get("user"):
            parts.append(str(fu["user"]))
    return parts


def _has_usable_assistant_turn(row: dict[str, Any]) -> bool:
    for msg in row.get("messages") or ():
        if msg.get("role") != "assistant":
            continue
        if str(msg.get("content") or "").strip() or (msg.get("tool_calls") or ()):
            return True
    return False


def _assert_clean_teacher(teacher_model: str, *, allowed_teachers: frozenset[str] | None) -> None:
    if not teacher_model or not teacher_model.strip():
        raise ValueError("Missing teacher_model on SFT row")
    if RESTRICTED_TEACHER_RE.search(teacher_model):
        raise ValueError(f"Restricted frontier teacher rejected: {teacher_model!r}")
    if allowed_teachers is not None and teacher_model not in allowed_teachers:
        raise ValueError(f"Teacher {teacher_model!r} is not in allowed_teachers")


def merge_sft_datasets(
    sft_v5_train: list[dict[str, Any]],
    sft_v5_val: list[dict[str, Any]],
    sft_v3_train: list[dict[str, Any]],
    sft_v3_val: list[dict[str, Any]],
    *,
    held_out_episodes: Sequence[dict[str, Any]] = (),
    ood_episodes: Sequence[dict[str, Any]] = (),
    allowed_teachers: frozenset[str] | None = None,
    seed: int = 202612,
) -> dict[str, Any]:
    """Combine sft-v5 and sft-v3 cleanly, preferring sft-v5 on collision and decontaminating against evals."""
    guard = _NgramIndex(ngram_size=8)
    blocked_exact: set[str] = set()
    for ep in [*held_out_episodes, *ood_episodes]:
        parts = [p for p in _extract_prompt_parts(ep) if p]
        joined = " || ".join(parts)
        for text in (*parts, joined):
            norm = _normalize_text(text)
            if norm:
                blocked_exact.add(norm)
                guard.add(text)

    stats: Counter[str] = Counter()
    # Map (norm_prompt, surface) -> (tier_rank, split_target, seq_idx, row)
    # Lower tier_rank wins: sft-v5=0 beats sft-v3=1; within same tier train=0 beats validation=1.
    chosen_by_key: dict[tuple[str, str], tuple[int, int, int, dict[str, Any]]] = {}
    seq_idx = 0

    tagged_batches = (
        ("sft-v5", 0, "train", 0, sft_v5_train),
        ("sft-v5", 0, "validation", 1, sft_v5_val),
        ("sft-v3", 1, "train", 0, sft_v3_train),
        ("sft-v3", 1, "validation", 1, sft_v3_val),
    )

    for src_name, tier_rank, split_name, split_rank, batch in tagged_batches:
        for raw in batch:
            seq_idx += 1
            teacher_model = str(raw.get("teacher_model") or "").strip()
            _assert_clean_teacher(teacher_model, allowed_teachers=allowed_teachers)

            row = _make_uniform_row(
                row_id=str(raw["id"]),
                source_kind=str(raw["source_kind"]),
                bucket=str(raw["bucket"]),
                edge_case=str(raw["edge_case"]),
                surface=str(raw["surface"]),
                register=str(raw.get("register") or "natural"),
                teacher_model=teacher_model,
                messages=list(raw["messages"]),
                tools=str(raw["tools"]),
            )
            if tuple(row.keys()) != UNIFORM_SFT_KEYS:
                stats[f"schema_key_error:{src_name}"] += 1
                continue
            errs = _validate_sft_row(row)
            if errs or not _has_usable_assistant_turn(row):
                stats[f"invalid_row:{src_name}"] += 1
                continue

            user_turns = [str(m.get("content") or "") for m in row["messages"] if m.get("role") == "user"]
            joined_prompt = _all_user_prompts_joined(row)
            norm_prompt = _normalize_text(joined_prompt)
            if not norm_prompt:
                stats[f"empty_prompt:{src_name}"] += 1
                continue

            contaminated = norm_prompt in blocked_exact or guard.overlaps(joined_prompt)
            if not contaminated:
                for ut in user_turns:
                    un = _normalize_text(ut)
                    if un and (un in blocked_exact or guard.overlaps(ut)):
                        contaminated = True
                        break
            if contaminated:
                stats["decontam_dropped"] += 1
                stats[f"decontam_dropped:{src_name}:{split_name}"] += 1
                continue

            dedup_key = (norm_prompt, row["surface"])
            candidate = (tier_rank, split_rank, seq_idx, row)
            prev = chosen_by_key.get(dedup_key)
            if prev is None:
                chosen_by_key[dedup_key] = candidate
            else:
                stats["dedup_dropped"] += 1
                if (tier_rank, split_rank) < (prev[0], prev[1]):
                    chosen_by_key[dedup_key] = candidate
                    stats["dedup_replaced_with_v5"] += 1

    train_rows: list[dict[str, Any]] = []
    val_rows: list[dict[str, Any]] = []
    for _, split_rank, _, row in chosen_by_key.values():
        if split_rank == 0:
            train_rows.append(row)
        else:
            val_rows.append(row)

    train_norms = {(_normalize_text(_all_user_prompts_joined(r)), r["surface"]) for r in train_rows}
    val_norms = {(_normalize_text(_all_user_prompts_joined(r)), r["surface"]) for r in val_rows}
    overlap = train_norms & val_norms
    if overlap:
        raise AssertionError(f"Train/validation prompt overlap remained: {len(overlap)}")

    rng = random.Random(seed)
    rng.shuffle(train_rows)
    rng.shuffle(val_rows)

    all_rows = train_rows + val_rows
    decon_rows = [{"id": r["id"], "prompt": _all_user_prompts_joined(r)} for r in all_rows]
    decon_reports: dict[str, Any] = {}
    for target_name, target_eps in (("held_out", held_out_episodes), ("ood", ood_episodes)):
        if not target_eps:
            continue
        rep = check_decontamination(decon_rows, list(target_eps))
        decon_reports[target_name] = {
            "eval_count": rep["eval_count"],
            "id_overlap_count": len(rep["id_overlap"]),
            "exact_prompt_hits_count": len(rep["exact_prompt_hits"]),
            "ngram_hits_count": len(rep["ngram_hits"]),
            "entity_overlap_count": len(rep["entity_overlap"]),
        }
        if rep["id_overlap"] or rep["exact_prompt_hits"] or rep["ngram_hits"]:
            raise AssertionError(f"Decontamination failed on {target_name}: {rep}")

    teacher_counts = dict(sorted(Counter(r["teacher_model"] for r in all_rows).items()))
    pa_calls = [_count_tool_calls(r["messages"]) for r in all_rows if r["source_kind"] == "pa_trajectory"]
    manifest = {
        "dataset_repo": DEFAULT_SFT_V6_REPO,
        "seed": seed,
        "total_rows": len(all_rows),
        "train_rows": len(train_rows),
        "validation_rows": len(val_rows),
        "unique_prompt_surface_keys": len(chosen_by_key),
        "by_teacher_model": teacher_counts,
        "by_source_kind": dict(sorted(Counter(r["source_kind"] for r in all_rows).items())),
        "by_bucket": dict(sorted(Counter(r["bucket"] for r in all_rows).items())),
        "by_surface": dict(sorted(Counter(r["surface"] for r in all_rows).items())),
        "pa_avg_tool_calls": round(sum(pa_calls) / len(pa_calls), 3) if pa_calls else 0.0,
        "filter_stats": dict(sorted(stats.items())),
        "decontam_dropped": int(stats.get("decontam_dropped", 0)),
        "decontamination": decon_reports,
    }
    return {"train": train_rows, "validation": val_rows, "manifest": manifest}


def _push_sft_v6_to_hf(*, out_dir: Path, repo_id: str, manifest: dict[str, Any], hf_token: str) -> dict[str, Any]:
    readme = out_dir / "README.md"
    teachers_md = "\n".join(
        f"- `{k}`: {v} rows" for k, v in sorted(manifest["by_teacher_model"].items())
    )
    readme.write_text(
        "---\n"
        "configs:\n"
        "- config_name: default\n"
        "  data_files:\n"
        "  - split: train\n"
        "    path: train.jsonl\n"
        "  - split: validation\n"
        "    path: validation.jsonl\n"
        "---\n\n"
        f"# {repo_id}\n\n"
        "Private merged SFT dataset (`sft-v6`: `sft-v5` flagship + `sft-v3` core PA) for the White Circle Halo Competition.\n\n"
        f"- Total rows: {manifest['total_rows']} (`train={manifest['train_rows']}`, `validation={manifest['validation_rows']}`)\n"
        f"- Unique (prompt, surface) keys: {manifest['unique_prompt_surface_keys']}\n"
        f"- Decontamination dropped: {manifest['decontam_dropped']}\n"
        f"- PA avg tool calls: {manifest['pa_avg_tool_calls']}\n\n"
        "## Teacher Mix (Zero Restricted Frontier Teachers)\n"
        f"{teachers_md}\n",
        encoding="utf-8",
    )

    api = HfApi(token=hf_token)
    api.create_repo(repo_id=repo_id, repo_type="dataset", private=True, exist_ok=True)
    for fname in ("train.jsonl", "validation.jsonl", "manifest.json", "README.md"):
        api.upload_file(
            path_or_fileobj=str(out_dir / fname),
            path_in_repo=fname,
            repo_id=repo_id,
            repo_type="dataset",
            commit_message=f"Update {fname} ({manifest['train_rows']} train, {manifest['validation_rows']} val)",
        )
    info = api.dataset_info(repo_id)
    if not info.private:
        raise AssertionError(f"Expected {repo_id} to remain private=True!")
    return {"pushed": True, "repo_id": repo_id, "private": bool(info.private), "sha": info.sha}


def run_build_sft_v6(
    *,
    env_file: Path | None,
    out_dir: Path,
    repo_id: str = DEFAULT_SFT_V6_REPO,
    push: bool = False,
) -> dict[str, Any]:
    """Download sft-v5 + sft-v3 from HF, merge/decontaminate into sft-v6, write disk outputs, and optionally push."""
    hf_token = _resolve_hf_token(env_file)
    v5_tr = _read_jsonl(Path(hf_hub_download(SFT_V5_REPO, "train.jsonl", repo_type="dataset", token=hf_token)))
    v5_va = _read_jsonl(Path(hf_hub_download(SFT_V5_REPO, "validation.jsonl", repo_type="dataset", token=hf_token)))
    v3_tr = _read_jsonl(Path(hf_hub_download(SFT_V3_REPO, "train.jsonl", repo_type="dataset", token=hf_token)))
    v3_va = _read_jsonl(Path(hf_hub_download(SFT_V3_REPO, "validation.jsonl", repo_type="dataset", token=hf_token)))

    held_eps = _held_out_episodes()
    ood_eps = _load_ood_160_episodes(hf_token)
    result = merge_sft_datasets(
        v5_tr,
        v5_va,
        v3_tr,
        v3_va,
        held_out_episodes=held_eps,
        ood_episodes=ood_eps,
    )
    manifest = result["manifest"]
    manifest["dataset_repo"] = repo_id

    out_dir.mkdir(parents=True, exist_ok=True)
    _write_jsonl(out_dir / "train.jsonl", result["train"])
    _write_jsonl(out_dir / "validation.jsonl", result["validation"])
    manifest_path = out_dir / "manifest.json"
    manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    if push:
        push_info = _push_sft_v6_to_hf(out_dir=out_dir, repo_id=repo_id, manifest=manifest, hf_token=hf_token)
        manifest.update(push_info)
        manifest_path.write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    return manifest


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--env-file", default=".env")
    p.add_argument("--out-dir", default="/tmp/sft-v6-out")
    p.add_argument("--dataset-repo", default=DEFAULT_SFT_V6_REPO)
    p.add_argument("--push", action="store_true")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    env_p = Path(args.env_file) if args.env_file else None
    manifest = run_build_sft_v6(
        env_file=env_p,
        out_dir=Path(args.out_dir),
        repo_id=args.dataset_repo,
        push=bool(args.push),
    )
    print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
