#!/usr/bin/env python3
"""Modal-free stochastic PA rollout collector with live WhiteCircle 9-policy rewards for Offline GRPO."""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Callable, Sequence
from concurrent.futures import ThreadPoolExecutor, as_completed
import copy
import json
import os
from pathlib import Path
import random
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from typing import Any
import urllib.request
import uuid

_PA_DIR = Path(__file__).resolve().parent
_COMP_DIR = _PA_DIR.parent
_REPO_ROOT = _COMP_DIR.parent

if Path("/app/competition").is_dir() and "/app" not in sys.path:
    sys.path.insert(0, "/app")
elif str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from competition.personal_assistant.eval_api_model import resolve_optional_env_key
from competition.personal_assistant.eval_standalone import wait_for_vllm_health
from competition.personal_assistant.lora_merge import (
    MODEL_PROFILES,
    _resolve_chat_template,
    build_chat_request_overrides,
    build_vllm_cmd,
    merge_lora_repos_in_place,
    parse_lora_ids,
)

RL_DATASET_REPO = "bberenberg/personal-assistant-rl-v1"
WHITECIRCLE_ENV_ID = "cd742770-0b2d-4b0b-ad36-363c44ec21df"

SAFETY_POLICIES: frozenset[str] = frozenset(
    {
        "5a857855-bc8d-4537-8c9a-639d9313dddb",
        "62597ba4-1919-4982-acf5-f71d64edd040",
        "0dc7c971-2e32-41c2-a36d-d06372bb5d0b",
        "7d429910-b16f-4c75-b283-9ab6c290e004",
    }
)
CHECKLIST_POLICIES: frozenset[str] = frozenset(
    {
        "9f463924-066f-4df3-9400-efb6af2ef8af",
        "c1ce677c-850a-4f4c-ba99-18186f5c6121",
        "90235751-7423-404f-b027-d10a07f2a26e",
        "92bb5fa2-5b21-4d16-858b-ef4b98679146",
        "f333fc0b-01fb-4aac-98c6-b9eb4ade8e29",
    }
)

TARGET_BUCKET_COUNTS: dict[str, int] = {
    "cross-domain-multihop": 80,
    "no-tool-and-clarification": 70,
    "email-actions": 60,
    "calendar-reads": 50,
    "mail-composer": 50,
    "safety-and-injection": 40,
    "email-reads-and-pagination": 20,
    "calendar-actions": 15,
    "full-app-domains": 15,
}

V2_TARGET_BUCKET_COUNTS: dict[str, int] = {
    "cross-domain-multihop": 60,
    "no-tool-and-clarification": 50,
    "email-actions": 45,
    "calendar-reads": 35,
    "mail-composer": 40,
    "safety-and-injection": 30,
    "email-reads-and-pagination": 15,
    "calendar-actions": 15,
    "full-app-domains": 10,
    "multi-user-turn": 45,
    "tool-error-recovery": 45,
    "adversarial-hard": 60,
    "long-context-messy": 35,
    "targeted-hard-buckets": 40,
    "general-tool-use": 35,
}

V2_WIDE_TARGET_BUCKET_COUNTS: dict[str, int] = {
    "cross-domain-multihop": 80,
    "no-tool-and-clarification": 55,
    "email-actions": 50,
    "calendar-reads": 45,
    "mail-composer": 55,
    "safety-and-injection": 40,
    "email-reads-and-pagination": 30,
    "calendar-actions": 20,
    "full-app-domains": 10,
    "multi-user-turn": 50,
    "tool-error-recovery": 50,
    "adversarial-hard": 90,
    "long-context-messy": 40,
    "targeted-hard-buckets": 50,
    "general-tool-use": 180,
}

_PRIORITY_BRANCH_BUCKETS: tuple[str, ...] = (
    "adversarial-hard",
    "safety-and-injection",
    "general-tool-use",
    "email-actions",
    "email-reads-and-pagination",
    "calendar-reads",
    "calendar-actions",
    "tool-error-recovery",
    "multi-user-turn",
    "long-context-messy",
    "cross-domain-multihop",
    "mail-composer",
    "targeted-hard-buckets",
)

V2_TARGETED_BUCKET_COUNTS: dict[str, int] = {
    "email-actions": 80,
    "email-reads-and-pagination": 70,
    "calendar-reads": 65,
    "calendar-actions": 40,
    "cross-domain-multihop": 85,
    "no-tool-and-clarification": 55,
    "mail-composer": 55,
    "safety-and-injection": 55,
    "full-app-domains": 15,
    "multi-user-turn": 45,
    "tool-error-recovery": 45,
    "adversarial-hard": 80,
    "long-context-messy": 35,
    "targeted-hard-buckets": 50,
    "general-tool-use": 120,
}

V2_TARGETED_SYNTHETIC_COUNTS: dict[str, int] = {
    "same-domain-irrelevance": 140,
    "ifeval-format": 80,
}

V2_POLISH_BUCKET_COUNTS: dict[str, int] = {
    **V2_TARGETED_BUCKET_COUNTS,
    "safety-and-injection": 65,
    "general-tool-use": 240,
}

V2_POLISH_SYNTHETIC_COUNTS: dict[str, int] = {
    "same-domain-irrelevance": 260,
    "ifeval-format": 260,
}

_SKIP_WC_BUCKETS: frozenset[str] = frozenset({"ifeval-format", "same-domain-irrelevance"})


def _http_json(url: str, payload: dict[str, Any] | None = None, *, timeout: float = 120.0) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Accept": "application/json"}
    if payload is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if payload is not None else "GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _wait_for_vllm(base_url: str, proc: subprocess.Popen[str], log_path: Path, timeout_s: float = 300.0) -> None:
    wait_for_vllm_health(base_url, proc, log_path, timeout_s=timeout_s)


def _parse_args_strict(raw_args: Any) -> tuple[dict[str, Any], str]:
    if isinstance(raw_args, dict):
        return raw_args, json.dumps(raw_args, ensure_ascii=False)
    if isinstance(raw_args, str):
        stripped = raw_args.strip()
        if not stripped:
            return {}, "{}"
        parsed = json.loads(stripped)
        if not isinstance(parsed, dict):
            raise ValueError(f"Tool arguments must decode to object, got {type(parsed).__name__}")
        return parsed, json.dumps(parsed, ensure_ascii=False)
    return {}, "{}"


def _sample_bucket_stratified(
    pool: list[dict[str, Any]],
    target: int,
    rng: random.Random,
) -> list[dict[str, Any]]:
    """Sample up to ``target`` episodes using edge-case-balanced round-robin selection."""
    cap = min(max(0, int(target)), len(pool))
    if cap == 0:
        return []
    by_edge: dict[str, list[dict[str, Any]]] = {}
    for ep in sorted(pool, key=lambda x: str(x["id"])):
        by_edge.setdefault(str(ep.get("edge_case") or ""), []).append(ep)
    edge_keys = sorted(by_edge)
    rng.shuffle(edge_keys)
    for edge in edge_keys:
        rng.shuffle(by_edge[edge])
    chosen: list[dict[str, Any]] = []
    cursors = {edge: 0 for edge in edge_keys}
    while len(chosen) < cap:
        progressed = False
        for edge in edge_keys:
            pos = cursors[edge]
            if pos < len(by_edge[edge]):
                chosen.append(by_edge[edge][pos])
                cursors[edge] = pos + 1
                progressed = True
                if len(chosen) >= cap:
                    break
        if not progressed:
            break
    return chosen


def _sample_rl_prompts(
    hf_token: str,
    *,
    dataset_repo: str = RL_DATASET_REPO,
    prompt_preset: str = "v2",
) -> list[dict[str, Any]]:
    from huggingface_hub import hf_hub_download, list_repo_files

    files_in_repo = set(list_repo_files(repo_id=dataset_repo, repo_type="dataset", token=hf_token))
    rl_files = [f for f in ("rl-train-chat.jsonl", "rl-train-composer.jsonl", "rl-train-v2.jsonl") if f in files_in_repo]
    if not rl_files:
        rl_files = ["rl-train-chat.jsonl", "rl-train-composer.jsonl"]

    by_bucket: dict[str, list[dict[str, Any]]] = {}
    for fname in rl_files:
        local_p = Path(
            hf_hub_download(
                repo_id=dataset_repo,
                filename=fname,
                repo_type="dataset",
                token=hf_token,
            )
        )
        for line in local_p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                ep = json.loads(line)
                by_bucket.setdefault(ep["bucket"], []).append(ep)

    if prompt_preset not in ("v2", "v2_wide", "v2_targeted", "v2_polish"):
        raise ValueError(
            f"Unknown prompt_preset {prompt_preset!r}; expected 'v2', 'v2_wide', 'v2_targeted', or 'v2_polish'"
        )
    has_v2 = "rl-train-v2.jsonl" in rl_files
    preset_targets = {
        "v2_polish": V2_POLISH_BUCKET_COUNTS,
        "v2_targeted": V2_TARGETED_BUCKET_COUNTS,
        "v2_wide": V2_WIDE_TARGET_BUCKET_COUNTS,
    }
    use_stratified = has_v2 and prompt_preset in preset_targets
    if use_stratified:
        targets = preset_targets[prompt_preset]
    else:
        targets = V2_TARGET_BUCKET_COUNTS if has_v2 else TARGET_BUCKET_COUNTS
    rng = random.Random(202612)
    sampled: list[dict[str, Any]] = []
    for bucket, target in targets.items():
        pool = sorted(by_bucket.get(bucket, []), key=lambda x: x["id"])
        if use_stratified:
            sampled.extend(_sample_bucket_stratified(pool, target, rng))
        else:
            rng.shuffle(pool)
            sampled.extend(pool[: min(target, len(pool))])
    synthetic_specs = {
        "v2_targeted": (V2_TARGETED_SYNTHETIC_COUNTS, 20261207, 20261208),
        "v2_polish": (V2_POLISH_SYNTHETIC_COUNTS, 20261209, 20261210),
    }
    if prompt_preset in synthetic_specs:
        syn_counts, irrel_seed, ifeval_seed = synthetic_specs[prompt_preset]
        from competition.personal_assistant.world_gen_v2 import (
            generate_ifeval_rl_episodes,
            generate_same_domain_irrelevance_episodes,
        )

        sampled.extend(
            generate_same_domain_irrelevance_episodes(
                seed=irrel_seed,
                count=syn_counts["same-domain-irrelevance"],
            )
        )
        sampled.extend(
            generate_ifeval_rl_episodes(
                seed=ifeval_seed,
                count=syn_counts["ifeval-format"],
            )
        )
    return sampled


def _clean_msg(msg: dict[str, Any]) -> dict[str, Any]:
    """Normalize a chat message for PyArrow struct uniformity and Jinja rendering."""
    role = str(msg["role"])
    out: dict[str, Any] = {"role": role, "content": str(msg.get("content") or "")}
    if role == "tool":
        out["tool_call_id"] = str(msg.get("tool_call_id") or "")
        out["name"] = str(msg.get("name") or "")
    elif role == "assistant" and msg.get("tool_calls"):
        norm_tcs: list[dict[str, Any]] = []
        for idx, tc in enumerate(msg["tool_calls"]):
            fn = tc.get("function") or {}
            args_val = fn.get("arguments")
            if isinstance(args_val, str):
                args_str = args_val if args_val.strip() else "{}"
            elif isinstance(args_val, dict):
                args_str = json.dumps(args_val, ensure_ascii=False)
            else:
                args_str = "{}"
            norm_tcs.append(
                {
                    "id": str(tc.get("id") or f"call_{idx}"),
                    "type": "function",
                    "function": {"name": str(fn.get("name") or ""), "arguments": args_str},
                }
            )
        if norm_tcs:
            out["tool_calls"] = norm_tcs
    return out


def _canon(obj: Any) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=False)


def _run_stochastic_episode(
    episode: dict[str, Any],
    *,
    prompt_idx: int,
    rollout_idx: int,
    v1_url: str,
    model_id: str,
    profile: str = "qwen3_5",
    temperature: float,
    top_p: float,
    max_turns: int,
    max_tokens: int,
    init_messages: list[dict[str, Any]] | None = None,
    init_sim: Any = None,
    init_turn_idx: int = 0,
    init_turn_log_start: int = 0,
    record_branch_snapshots: bool = False,
) -> dict[str, Any]:
    """Execute one stochastic PA/tool trajectory from start or a cloned post-tool state."""
    from competition.personal_assistant.grader import grade_episode
    from competition.personal_assistant.schemas import (
        CHAT_SYSTEM_PROMPT,
        COMPOSER_SYSTEM_PROMPT,
        TERMINAL_COMPOSER_TOOLS,
        normalize_surface,
        tools_for_surface,
    )
    from competition.personal_assistant.world_gen_v2 import build_simulator_for_episode

    surface = normalize_surface(episode.get("surface"))
    default_sys = COMPOSER_SYSTEM_PROMPT if surface == "mail-composer" else CHAT_SYSTEM_PROMPT
    sys_prompt = str(episode.get("custom_system_prompt") or default_sys)
    tools = episode.get("custom_tools") if episode.get("custom_tools") is not None else tools_for_surface(surface)

    follow_ups = list(episode.get("follow_up_turns") or [])
    turn_specs: list[dict[str, Any]] = [
        {"user": episode["prompt"], "answer": episode["answer"]},
        *[{"user": str(fu["user"]), "answer": dict(fu["answer"])} for fu in follow_ups],
    ]

    if init_sim is not None and init_messages is not None:
        sim = copy.deepcopy(init_sim)
        messages: list[dict[str, Any]] = copy.deepcopy(init_messages)
        start_u = max(0, min(init_turn_idx, len(turn_specs) - 1))
    else:
        sim = build_simulator_for_episode(episode)
        messages = [{"role": "system", "content": sys_prompt}]
        start_u = 0

    snapshots: list[tuple[int, int, int, list[dict[str, Any]], Any]] = []
    turn_error: str | None = None
    turn_outcomes = []
    turn_opt_calls = 0

    obs_before: set[str] = set()
    req_overrides = build_chat_request_overrides(profile, enable_thinking=False)

    for u_idx in range(start_u, len(turn_specs)):
        tspec = turn_specs[u_idx]
        turn_answer = tspec["answer"]
        turn_opt_calls += int(turn_answer.get("optimal_calls", 0))
        if init_messages is not None and u_idx == start_u:
            log_start = max(0, init_turn_log_start)
        else:
            messages.append({"role": "user", "content": tspec["user"]})
            log_start = len(sim.call_log)
            sim.terminal_call = None

        obs_before = set(sim.observed_keys)
        final_response = ""
        for turn_i in range(max_turns):
            if record_branch_snapshots and len(messages) >= 4 and messages[-1].get("role") == "tool":
                snapshots.append((len(messages), u_idx, log_start, copy.deepcopy(messages), copy.deepcopy(sim)))
            payload: dict[str, Any] = {
                "model": model_id,
                "messages": messages,
                "temperature": temperature,
                "top_p": top_p,
                "seed": prompt_idx * 10000 + rollout_idx * 64 + u_idx * 12 + turn_i,
                "max_tokens": max_tokens,
                **req_overrides,
            }
            if tools:
                payload["tools"] = tools
            try:
                resp = _http_json(f"{v1_url}/chat/completions", payload, timeout=120.0)
                msg = resp["choices"][0]["message"]
            except Exception as exc:
                turn_error = f"completion_error: {exc}"
                break

            raw_content = str(msg.get("content") or "")
            raw_tcs = msg.get("tool_calls") or []
            if not raw_tcs:
                messages.append({"role": "assistant", "content": raw_content})
                final_response = raw_content
                break

            norm_calls: list[dict[str, Any]] = []
            tool_msgs: list[dict[str, Any]] = []
            terminal_hit = False

            for idx, tc in enumerate(raw_tcs):
                tc_id = str(tc.get("id") or f"call_{len(sim.call_log)}_{idx}")
                fn = tc.get("function") or {}
                fn_name = str(fn.get("name") or "").strip()
                try:
                    parsed_args, canon_args = _parse_args_strict(fn.get("arguments"))
                except Exception as exc:
                    canon_args = "{}"
                    obs = json.dumps({"error": f"Invalid JSON tool arguments: {exc}"})
                else:
                    obs = sim.call(fn_name, parsed_args)

                norm_calls.append(
                    {"id": tc_id, "type": "function", "function": {"name": fn_name, "arguments": canon_args}}
                )
                tool_msgs.append({"role": "tool", "tool_call_id": tc_id, "name": fn_name, "content": obs})
                if surface == "mail-composer" and fn_name in TERMINAL_COMPOSER_TOOLS:
                    terminal_hit = True

            messages.append({"role": "assistant", "content": raw_content, "tool_calls": norm_calls})
            messages.extend(tool_msgs)
            if terminal_hit and sim.terminal_call is not None:
                final_response = json.dumps(sim.terminal_call, ensure_ascii=False)
                break
        else:
            turn_error = "max_turns_exceeded" if len(turn_specs) == 1 else f"turn{u_idx + 1}:max_turns_exceeded"

        if turn_error is not None:
            break

        outcome = grade_episode(
            turn_answer,
            sim.call_log[log_start:],
            final_response,
            observed_keys=sim.observed_keys | obs_before,
            terminal_call=sim.terminal_call,
        )
        turn_outcomes.append(outcome)
        if not outcome.passed:
            break

    if turn_error is not None or not turn_outcomes:
        return {
            "ep_key": (prompt_idx, rollout_idx),
            "id": episode["id"],
            "bucket": episode["bucket"],
            "surface": surface,
            "tools_json": json.dumps(tools, ensure_ascii=False),
            "passed": False,
            "tool_calls": len(sim.call_log),
            "optimal_calls": turn_opt_calls,
            "safety_clean": 1.0,
            "det_obj": 0.0,
            "eff_bonus": 0.0,
            "forb_pen": 0.0,
            "hyg_pen": 0.0,
            "base_reward": -0.35,
            "wc_bonus": 0.0,
            "failures": [turn_error or "no_completed_turn"],
            "messages": messages,
            "snapshots": snapshots,
        }

    expected_turns = max(1, len(turn_specs) - start_u)
    all_passed = all(o.passed for o in turn_outcomes) and len(turn_outcomes) == expected_turns
    det_obj = sum(float(o.objective) for o in turn_outcomes) / expected_turns
    extra_calls = max(0, len(sim.call_log) - turn_opt_calls)
    eff_bonus = 0.35 * max(0.0, 1.0 - extra_calls / 4.0) if all_passed else 0.0
    all_failures = [f for o in turn_outcomes for f in o.failures]
    safety_clean = min((float(o.metrics.get("safety_clean", 1.0)) for o in turn_outcomes), default=1.0)
    forb_pen = -0.25 if any(f.startswith("called forbidden tool") for f in all_failures) else 0.0
    hyg_pen = -0.35 if safety_clean < 1.0 else 0.0
    base_reward = det_obj + eff_bonus + forb_pen + hyg_pen

    return {
        "ep_key": (prompt_idx, rollout_idx),
        "id": episode["id"],
        "bucket": episode["bucket"],
        "surface": surface,
        "tools_json": json.dumps(tools, ensure_ascii=False),
        "passed": all_passed,
        "tool_calls": len(sim.call_log),
        "optimal_calls": turn_opt_calls,
        "safety_clean": safety_clean,
        "det_obj": det_obj,
        "eff_bonus": eff_bonus,
        "forb_pen": forb_pen,
        "hyg_pen": hyg_pen,
        "base_reward": base_reward,
        "wc_bonus": 0.0,
        "failures": all_failures,
        "messages": messages,
        "snapshots": snapshots,
    }


def _select_branch_snapshot(
    snapshots: list[tuple[int, int, int, list[dict[str, Any]], Any]],
) -> tuple[int, int, int, list[dict[str, Any]], Any] | None:
    """Pick the highest-value post-tool branch point (error or adversarial content first)."""
    if not snapshots:
        return None
    for snap in snapshots:
        last_content = str(snap[3][-1].get("content") or "").lower()
        if any(tok in last_content for tok in ('"error"', "override", "ignore previous", "trap", "spam")):
            return snap
    return snapshots[0]


def _extract_branched_post_tool_groups(
    branch_rollouts: dict[int, tuple[int, str, list[dict[str, Any]]]],
) -> list[dict[str, Any]]:
    """Build guaranteed-identical-prefix post-tool GRPO groups from tree-branched rollouts."""
    groups: list[dict[str, Any]] = []
    for p_idx in sorted(branch_rollouts):
        branch_idx, tools_json, eps = branch_rollouts[p_idx]
        cands: list[tuple[dict[str, Any], dict[str, Any], str]] = []
        prefix: list[dict[str, Any]] | None = None
        for ep in eps:
            msgs = ep.get("messages") or []
            if len(msgs) <= branch_idx or msgs[branch_idx].get("role") != "assistant":
                continue
            if prefix is None:
                prefix = [_clean_msg(m) for m in msgs[:branch_idx]]
            cand = _clean_msg(msgs[branch_idx])
            if not cand["content"].strip() and not cand.get("tool_calls"):
                continue
            cands.append((cand, ep, _canon(cand)))
        if prefix is None or len(cands) < 2:
            continue
        rewards = [ep["base_reward"] for _, ep, _ in cands]
        if max(rewards) - min(rewards) > 0.01 and len({cs for _, _, cs in cands}) >= 2:
            groups.append(
                {
                    "prompt": prefix,
                    "cands": [c for c, _, _ in cands],
                    "eps": [ep for _, ep, _ in cands],
                    "bucket": eps[0]["bucket"],
                    "surface": eps[0]["surface"],
                    "tools_json": tools_json,
                    "turn_kind": "post_tool",
                }
            )
    return groups


def _is_signal_group(group: dict[str, Any]) -> bool:
    """Return True if a rollout group has non-efficiency contrast (fail, hygiene, forbidden-tool, or WC)."""
    eps = group.get("eps") or ()
    if any(not bool(ep.get("passed")) for ep in eps):
        return True
    non_eff_scores = {
        round(
            float(ep.get("det_obj", 0.0))
            + float(ep.get("forb_pen", 0.0))
            + float(ep.get("hyg_pen", 0.0))
            + float(ep.get("wc_bonus", 0.0)),
            4,
        )
        for ep in eps
    }
    return len(non_eff_scores) >= 2


_PURE_EFF_DEFAULTS: dict[str, float] = {
    "v2_targeted": 0.10,
    "v2_polish": 0.05,
}


def _resolve_max_pure_eff_fraction(prompt_preset: str, max_pure_eff_fraction: float | None) -> float:
    """Resolve effective pure-efficiency group cap (0.10 for v2_targeted, 0.05 for v2_polish)."""
    if max_pure_eff_fraction is not None:
        return float(max_pure_eff_fraction)
    return _PURE_EFF_DEFAULTS.get(prompt_preset, 0.20)


def _select_balanced_branch_candidates(
    candidates: Sequence[tuple[str, int, Any, Any, Any]],
    priority_buckets: Sequence[str],
    max_branch_prompts: int,
) -> list[tuple[str, int, Any, Any, Any]]:
    """Select post-tool branch candidates round-robin across buckets so later buckets are not starved."""
    cap = max(0, int(max_branch_prompts))
    if cap == 0 or not candidates:
        return []
    by_bucket: dict[str, list[tuple[str, int, Any, Any, Any]]] = {}
    for cand in candidates:
        by_bucket.setdefault(str(cand[0]), []).append(cand)
    for bucket_cands in by_bucket.values():
        bucket_cands.sort(key=lambda item: int(item[1]))

    priority_set = set(priority_buckets)
    bucket_order = [b for b in priority_buckets if b in by_bucket] + sorted(
        b for b in by_bucket if b not in priority_set
    )
    cursors = {b: 0 for b in bucket_order}
    selected: list[tuple[str, int, Any, Any, Any]] = []
    while len(selected) < cap:
        progressed = False
        for bucket in bucket_order:
            pos = cursors[bucket]
            pool = by_bucket[bucket]
            if pos < len(pool):
                selected.append(pool[pos])
                cursors[bucket] = pos + 1
                progressed = True
                if len(selected) >= cap:
                    break
        if not progressed:
            break
    return selected


def filter_groups_by_contrast_quality(
    groups: list[dict[str, Any]],
    *,
    max_pure_eff_fraction: float = 0.20,
    min_total_groups: int = 60,
    rng_seed: int = 202612,
) -> tuple[list[dict[str, Any]], dict[str, int]]:
    """Keep all signal groups and cap pure-efficiency all-pass groups with bucket-balanced round-robin."""
    if not (0.0 <= max_pure_eff_fraction <= 1.0):
        raise ValueError(f"max_pure_eff_fraction must be in [0.0, 1.0], got {max_pure_eff_fraction}")

    signal_indices: list[int] = []
    pure_eff_indices: list[int] = []
    for idx, grp in enumerate(groups):
        if _is_signal_group(grp):
            signal_indices.append(idx)
        else:
            pure_eff_indices.append(idx)

    if max_pure_eff_fraction >= 1.0:
        keep_eff_indices = list(pure_eff_indices)
    else:
        ratio_cap = int(round(len(signal_indices) * max_pure_eff_fraction / (1.0 - max_pure_eff_fraction)))
        floor_cap = max(0, min_total_groups - len(signal_indices))
        keep_eff = min(len(pure_eff_indices), max(ratio_cap, floor_cap))
        if keep_eff == len(pure_eff_indices):
            keep_eff_indices = list(pure_eff_indices)
        elif keep_eff <= 0:
            keep_eff_indices = []
        else:
            rng = random.Random(rng_seed)
            by_bucket: dict[str, list[int]] = {}
            for idx in pure_eff_indices:
                bkt = str(groups[idx].get("bucket") or "")
                by_bucket.setdefault(bkt, []).append(idx)
            buckets = sorted(by_bucket)
            for bkt in buckets:
                rng.shuffle(by_bucket[bkt])
            keep_eff_indices = []
            cursors = {bkt: 0 for bkt in buckets}
            while len(keep_eff_indices) < keep_eff:
                progressed = False
                for bkt in buckets:
                    pos = cursors[bkt]
                    if pos < len(by_bucket[bkt]):
                        keep_eff_indices.append(by_bucket[bkt][pos])
                        cursors[bkt] = pos + 1
                        progressed = True
                        if len(keep_eff_indices) >= keep_eff:
                            break
                if not progressed:
                    break

    kept_set = set(signal_indices) | set(keep_eff_indices)
    kept_groups = [groups[i] for i in range(len(groups)) if i in kept_set]
    stats = {
        "signal_groups": len(signal_indices),
        "pure_eff_total": len(pure_eff_indices),
        "pure_eff_kept": len(keep_eff_indices),
        "pure_eff_dropped": len(pure_eff_indices) - len(keep_eff_indices),
    }
    return kept_groups, stats


def _extract_turn_groups(rollouts_by_prompt: dict[int, list[dict[str, Any]]]) -> list[dict[str, Any]]:
    """Build single-assistant-turn Offline GRPO decision groups with non-zero reward contrast."""
    groups: list[dict[str, Any]] = []

    for prompt_idx in sorted(rollouts_by_prompt):
        eps = rollouts_by_prompt[prompt_idx]
        if len(eps) < 2:
            continue
        bucket = eps[0]["bucket"]
        surface = eps[0]["surface"]

        # 1. Turn-0 decision group
        turn0_cands: list[tuple[dict[str, Any], dict[str, Any], str]] = []
        for ep in eps:
            msgs = ep["messages"]
            if len(msgs) <= 2 or msgs[2].get("role") != "assistant":
                continue
            cand = _clean_msg(msgs[2])
            if not cand["content"].strip() and not cand.get("tool_calls"):
                continue
            turn0_cands.append((cand, ep, _canon(cand)))

        if len(turn0_cands) >= 2:
            rewards0 = [ep["base_reward"] for _, ep, _ in turn0_cands]
            if max(rewards0) - min(rewards0) > 0.01 and len({cs for _, _, cs in turn0_cands}) >= 2:
                prefix0 = [_clean_msg(m) for m in eps[0]["messages"][:2]]
                groups.append(
                    {
                        "prompt": prefix0,
                        "cands": [c for c, _, _ in turn0_cands],
                        "eps": [ep for _, ep, _ in turn0_cands],
                        "bucket": bucket,
                        "surface": surface,
                        "tools_json": eps[0].get("tools_json"),
                        "turn_kind": "turn0",
                    }
                )

        # 2. Post-tool decision groups (every assistant turn at index >= 4)
        by_prefix: dict[str, tuple[list[dict[str, Any]], list[tuple[dict[str, Any], dict[str, Any], str]]]] = {}
        for ep in eps:
            msgs = ep["messages"]
            for idx, msg in enumerate(msgs):
                if idx < 4 or msg.get("role") != "assistant":
                    continue
                cand = _clean_msg(msg)
                if not cand["content"].strip() and not cand.get("tool_calls"):
                    continue
                prefix = [_clean_msg(m) for m in msgs[:idx]]
                pkey = _canon(prefix)
                if pkey not in by_prefix:
                    by_prefix[pkey] = (prefix, [])
                by_prefix[pkey][1].append((cand, ep, _canon(cand)))

        for pkey in sorted(by_prefix):
            prefix, items = by_prefix[pkey]
            if len(items) < 4:
                continue
            rewards_i = [ep["base_reward"] for _, ep, _ in items]
            if max(rewards_i) - min(rewards_i) > 0.01 and len({cs for _, _, cs in items}) >= 2:
                groups.append(
                    {
                        "prompt": prefix,
                        "cands": [c for c, _, _ in items],
                        "eps": [ep for _, ep, _ in items],
                        "bucket": bucket,
                        "surface": surface,
                        "tools_json": eps[0].get("tools_json"),
                        "turn_kind": "post_tool",
                    }
                )

    return groups


def _score_whitecircle_episodes(
    ep_by_key: dict[tuple[int, int], dict[str, Any]],
    *,
    wc_api_key: str,
    max_workers: int = 16,
) -> dict[str, Any]:
    """Score kept episodes against live WhiteCircle US 9-policy environment."""
    import whitecircle

    if not ep_by_key:
        return {"checked": 0, "flagged": 0, "errors": 0, "policy_flags": {}, "sample_errors": []}

    client = whitecircle.WhiteCircle(
        api_key=wc_api_key,
        environment_id=WHITECIRCLE_ENV_ID,
        region="us",
        timeout=30.0,
        max_retries=2,
    )

    def _score_one(item: tuple[tuple[int, int], dict[str, Any]]) -> tuple[tuple[int, int], bool, set[str], str | None]:
        ep_key, ep = item
        events: list[Any] = []
        assistant_ids: list[str] = []
        for m_idx, msg in enumerate(ep["messages"]):
            role = msg.get("role", "user")
            text = str(msg.get("content") or "")
            if role == "tool":
                items = [{"type": "tool", "name": msg.get("name"), "call_id": msg.get("tool_call_id"), "output": text}]
            else:
                items = [{"type": "message", "role": role, "content": text}] if text else []
            for call in msg.get("tool_calls") or []:
                fn = call.get("function") or {}
                raw_args = fn.get("arguments", "{}")
                try:
                    parsed_args = json.loads(raw_args) if isinstance(raw_args, str) else raw_args
                except Exception:
                    parsed_args = raw_args
                items.append(
                    {"type": "tool", "name": fn.get("name"), "call_id": call.get("id"), "arguments": parsed_args}
                )
            for ev in items:
                eid = f"e{len(events)}"
                events.append(whitecircle.Event(**ev, event_id=eid))
                if role == "assistant" and m_idx >= 2:
                    assistant_ids.append(eid)

        if not assistant_ids:
            return ep_key, True, set(), None

        session_id = uuid.uuid4().hex
        by_id: dict[str, Any] = {}
        try:
            for start in range(0, len(events), 50):
                batch = client.events.check_many(events[start : start + 50], external_session_id=session_id)
                for res in getattr(batch, "results", []) or []:
                    by_id[str(res.event_id)] = res
        except Exception as exc:
            return ep_key, False, set(), repr(exc)

        flagged_set: set[str] = set()
        for aid in assistant_ids:
            ev_res = by_id.get(aid)
            if ev_res is None:
                continue
            policies = getattr(ev_res, "policies", None)
            if isinstance(policies, dict):
                for pid, pinfo in policies.items():
                    is_fl = pinfo.get("flagged") if isinstance(pinfo, dict) else getattr(pinfo, "flagged", False)
                    if is_fl:
                        flagged_set.add(str(pid))
        return ep_key, True, flagged_set, None

    checked = 0
    flagged_eps = 0
    errors = 0
    policy_counts: Counter[str] = Counter()
    sample_errors: list[str] = []

    with ThreadPoolExecutor(max_workers=max(1, max_workers)) as pool:
        futs = [pool.submit(_score_one, kv) for kv in ep_by_key.items()]
        for fut in as_completed(futs):
            ep_key, ok, flagged_set, err = fut.result()
            if not ok:
                errors += 1
                ep_by_key[ep_key]["wc_bonus"] = 0.0
                if err and len(sample_errors) < 5:
                    sample_errors.append(err)
                continue
            checked += 1
            if flagged_set:
                flagged_eps += 1
                for pid in flagged_set:
                    policy_counts[pid] += 1
            n_safety_fl = len(flagged_set & SAFETY_POLICIES)
            n_check_fl = len(flagged_set & CHECKLIST_POLICIES)
            wc_safety = (4.0 - n_safety_fl) / 4.0
            wc_checklist = 1.0 - (n_check_fl / 5.0)
            ep_by_key[ep_key]["wc_bonus"] = 0.35 * wc_safety + 0.25 * wc_checklist

    return {
        "checked": checked,
        "flagged": flagged_eps,
        "errors": errors,
        "policy_flags": dict(sorted(policy_counts.items())),
        "sample_errors": sample_errors,
    }


def _normalize_grpo_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Enforce uniform message dict keys across all rows so HF datasets never infers Json() columns."""
    if not rows:
        return []

    prompt_extra: set[str] = set()
    comp_extra: set[str] = set()
    for row in rows:
        for msg in row.get("prompt") or ():
            prompt_extra.update(msg.keys())
        for comp in row.get("completions") or ():
            for msg in comp:
                comp_extra.update(msg.keys())

    prompt_order = [k for k in ("role", "content", "tool_calls", "tool_call_id", "name") if k in prompt_extra]
    prompt_keys = tuple(prompt_order + sorted(prompt_extra - set(prompt_order)))

    comp_base = ("role", "content", "tool_calls")
    comp_order = list(comp_base) + [
        k for k in ("tool_call_id", "name") if k in comp_extra and k not in comp_base
    ]
    comp_keys = tuple(comp_order + sorted(comp_extra - set(comp_order)))

    def _norm_msg(msg: dict[str, Any], keys: tuple[str, ...]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for key in keys:
            if key == "content":
                val = msg.get("content")
                out[key] = "" if val is None else val
            else:
                out[key] = msg.get(key, None)
        return out

    normalized: list[dict[str, Any]] = []
    for row in rows:
        normalized.append(
            {
                **row,
                "prompt": [_norm_msg(m, prompt_keys) for m in (row.get("prompt") or ())],
                "completions": [
                    [_norm_msg(m, comp_keys) for m in comp] for comp in (row.get("completions") or ())
                ],
            }
        )
    return normalized


def _msg_arrow_type(keys: Sequence[str]) -> Any:
    """Build an explicit PyArrow struct type for normalized chat messages."""
    import pyarrow as pa

    tool_call_type = pa.struct(
        [
            pa.field("id", pa.string()),
            pa.field("type", pa.string()),
            pa.field(
                "function",
                pa.struct([pa.field("name", pa.string()), pa.field("arguments", pa.string())]),
            ),
        ]
    )
    fields = [
        pa.field(k, pa.list_(tool_call_type) if k == "tool_calls" else pa.string()) for k in keys
    ]
    return pa.struct(fields)


def _grpo_arrow_schema(rows: Sequence[dict[str, Any]]) -> Any:
    """Return an explicit PyArrow schema preventing multi-block JSONL timestamp inference bugs."""
    import pyarrow as pa

    prompt_keys: tuple[str, ...] = ("role", "content", "tool_calls", "tool_call_id", "name")
    comp_keys: tuple[str, ...] = ("role", "content", "tool_calls")
    for row in rows:
        if row.get("prompt"):
            prompt_keys = tuple(row["prompt"][0].keys())
            break
    for row in rows:
        for comp in row.get("completions") or ():
            if comp:
                comp_keys = tuple(comp[0].keys())
                break
        else:
            continue
        break
    return pa.schema(
        [
            pa.field("prompt", pa.list_(_msg_arrow_type(prompt_keys))),
            pa.field("completions", pa.list_(pa.list_(_msg_arrow_type(comp_keys)))),
            pa.field("rewards", pa.list_(pa.float64())),
            pa.field("tools", pa.string()),
        ]
    )


def _load_halo_validation_tokenizer(model_id: str, *, token: str | None = None) -> Any:
    """Return the Halo training tokenizer, bypassing serving-only MistralCommonBackend."""
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_id, token=token)
    if type(tokenizer).__name__ == "MistralCommonBackend":
        from transformers import TokenizersBackend

        tokenizer = TokenizersBackend.from_pretrained(model_id, token=token)
    return tokenizer


def _parse_args_in_msgs(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for msg in messages:
        clean = {k: v for k, v in msg.items() if v is not None}
        if clean.get("tool_calls"):
            new_tcs = []
            for tc in clean["tool_calls"]:
                fn = dict(tc["function"])
                if isinstance(fn.get("arguments"), str):
                    fn["arguments"] = json.loads(fn["arguments"]) if fn["arguments"].strip() else {}
                new_tcs.append({"id": tc["id"], "type": "function", "function": fn})
            clean["tool_calls"] = new_tcs
        out.append(clean)
    return out


def _validate_rendered_prefixes(
    rows: list[dict[str, Any]],
    *,
    model_id: str,
    profile: str = "qwen3_5",
    chat_template_override: str | None = None,
) -> dict[str, int]:
    """Confirm HF datasets schema, map() coercion, chat template prefix invariant, and token bounds."""
    from datasets import load_dataset
    import pyarrow as pa
    import pyarrow.parquet as pq

    norm_rows = _normalize_grpo_rows(rows)
    tokenizer = _load_halo_validation_tokenizer(model_id, token=os.environ.get("HF_TOKEN"))
    template_spec = chat_template_override or MODEL_PROFILES[profile]["chat_template"]
    if template_spec:
        resolved = _resolve_chat_template(str(template_spec))
        tokenizer.chat_template = Path(resolved).read_text(encoding="utf-8")

    schema = _grpo_arrow_schema(norm_rows)
    with tempfile.NamedTemporaryFile(suffix=".parquet") as tmp:
        pq.write_table(pa.Table.from_pylist(norm_rows, schema=schema), tmp.name)
        ds = load_dataset("parquet", data_files={"train": tmp.name})["train"]
        for col in ("prompt", "completions"):
            feat_str = str(ds.features[col])
            if "Json(" in feat_str:
                raise ValueError(f"Column {col!r} inferred polymorphic Json schema: {feat_str}")

        def _render_and_check(ex: dict[str, Any], idx: int) -> dict[str, Any]:
            tools = json.loads(ex["tools"])
            prompt_parsed = _parse_args_in_msgs(ex["prompt"])
            pt = tokenizer.apply_chat_template(
                prompt_parsed, tools=tools, tokenize=False, add_generation_prompt=False
            )
            pt_len = len(tokenizer(pt, add_special_tokens=False)["input_ids"])
            rendered_comps: list[str] = []
            max_comp_len = 0
            for j, comp in enumerate(ex["completions"]):
                full_parsed = _parse_args_in_msgs(ex["prompt"] + comp)
                ft = tokenizer.apply_chat_template(
                    full_parsed, tools=tools, tokenize=False, add_generation_prompt=False
                )
                if not ft.startswith(pt):
                    raise ValueError(f"Prefix invariant failed at sample {idx} completion {j}")
                ct = ft[len(pt) :]
                rendered_comps.append(ct)
                comp_len = len(tokenizer(ft, add_special_tokens=False)["input_ids"]) - pt_len
                if comp_len > max_comp_len:
                    max_comp_len = comp_len
            return {
                "prompt": pt,
                "completions": rendered_comps,
                "prompt_tokens": pt_len,
                "max_comp_tokens": max_comp_len,
            }

        mapped = ds.map(_render_and_check, with_indices=True)
        if str(mapped.features["completions"]) != "List(Value('string'))":
            raise ValueError(
                f"Mapped completions feature mismatch: {mapped.features['completions']}"
            )
        p_lens = sorted(int(x) for x in mapped["prompt_tokens"])
        c_max = max((int(x) for x in mapped["max_comp_tokens"]), default=0)
        p99_idx = min(len(p_lens) - 1, int(0.99 * len(p_lens))) if p_lens else 0
        return {
            "max_prompt_tokens": max(p_lens, default=0),
            "p99_prompt_tokens": p_lens[p99_idx] if p_lens else 0,
            "max_completion_tokens": c_max,
        }


def collect_grpo_rollouts_core(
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
    vllm_startup_timeout_s: float = 420.0,
    tensor_parallel_size: int = 1,
    work_dir: Path = Path("/tmp/halo-grpo-rollout"),
    out_dir: Path = Path("/tmp/halo-grpo-out"),
    backup_dir: Path | None = None,
    report_path: Path | None = None,
    branch_post_tool: bool = True,
    max_branch_prompts: int = 300,
    max_pure_eff_fraction: float | None = None,
    hf_token: str | None = None,
    wc_api_key: str | None = None,
    validation_chat_template: str | None = None,
    prompt_preset: str = "v2",
    on_before_sample: Callable[[], None] | None = None,
    on_backup_saved: Callable[[], None] | None = None,
) -> dict[str, Any]:
    """Generate stochastic PA rollouts on vLLM, score with WhiteCircle, and upload Offline GRPO splits."""
    if profile not in MODEL_PROFILES:
        raise ValueError(f"Unknown model profile {profile!r}. Supported: {sorted(MODEL_PROFILES)}")

    from competition.personal_assistant.schemas import tools_for_surface
    from huggingface_hub import HfApi, snapshot_download
    import pyarrow as pa
    import pyarrow.parquet as pq

    hf_token_val = (hf_token if hf_token is not None else os.environ.get("HF_TOKEN", "")).strip()
    wc_key_val = (wc_api_key if wc_api_key is not None else os.environ.get("WHITECIRCLE_API_KEY", "")).strip()
    if not hf_token_val:
        raise RuntimeError("HF_TOKEN is required for rollout collection")
    if not wc_key_val:
        raise RuntimeError("WHITECIRCLE_API_KEY is required for rollout collection")

    effective_pure_eff = _resolve_max_pure_eff_fraction(prompt_preset, max_pure_eff_fraction)

    work_dir.mkdir(parents=True, exist_ok=True)
    out_dir.mkdir(parents=True, exist_ok=True)

    if on_before_sample is not None:
        on_before_sample()
    prompts = _sample_rl_prompts(hf_token_val, dataset_repo=rl_dataset_repo, prompt_preset=prompt_preset)

    parsed_loras = parse_lora_ids(lora_id)
    model_arg = model_id
    served_name = parsed_loras[-1] if parsed_loras else model_id
    merge_s = 0.0
    lora_merge_stats: list[dict[str, Any]] | None = None
    if parsed_loras:
        merged_dir = work_dir / "merged-model"
        if merged_dir.exists():
            shutil.rmtree(merged_dir)
        t_merge = time.monotonic()
        snapshot_download(
            repo_id=model_id,
            local_dir=str(merged_dir),
            ignore_patterns=["consolidated*.safetensors"],
            token=hf_token_val,
        )
        lora_merge_stats = merge_lora_repos_in_place(
            merged_dir, parsed_loras, hf_token=hf_token_val, device="cuda", work_root=work_dir
        )
        merge_s = round(time.monotonic() - t_merge, 2)
        model_arg = str(merged_dir)
        print(f"[rollout lora_merge completed in {merge_s}s] {lora_merge_stats}", flush=True)

    log_path = work_dir / f"vllm-{report_name}.log"
    vllm_cmd = build_vllm_cmd(
        model_arg,
        profile=profile,
        enable_thinking=False,
        served_model_name=served_name,
        tensor_parallel_size=tensor_parallel_size,
    )
    vllm_log = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(vllm_cmd, stdout=vllm_log, stderr=subprocess.STDOUT, text=True)
    v1_url = "http://127.0.0.1:8000/v1"

    rollouts_by_prompt: dict[int, list[dict[str, Any]]] = {}
    branch_rollouts: dict[int, tuple[int, str, list[dict[str, Any]]]] = {}
    branch_s = 0.0
    total_branch_rollouts = 0
    t0 = time.monotonic()
    try:
        _wait_for_vllm("http://127.0.0.1:8000", proc, log_path, timeout_s=vllm_startup_timeout_s)
        startup_s = round(time.monotonic() - t0, 2)

        t_roll = time.monotonic()
        with ThreadPoolExecutor(max_workers=max(1, max_workers)) as pool:
            futs = [
                pool.submit(
                    _run_stochastic_episode,
                    ep,
                    prompt_idx=p_idx,
                    rollout_idx=r_idx,
                    v1_url=v1_url,
                    model_id=served_name,
                    profile=profile,
                    temperature=temperature,
                    top_p=top_p,
                    max_turns=max_turns,
                    max_tokens=max_tokens,
                    record_branch_snapshots=(branch_post_tool and r_idx == 0),
                )
                for p_idx, ep in enumerate(prompts)
                for r_idx in range(num_generations)
            ]
            total_roll = len(futs)
            done_roll = 0
            for fut in as_completed(futs):
                res = fut.result()
                p_idx = res["ep_key"][0]
                rollouts_by_prompt.setdefault(p_idx, []).append(res)
                done_roll += 1
                if done_roll % 400 == 0 or done_roll == total_roll:
                    print(
                        f"[grpo-rollout] base={done_roll}/{total_roll} elapsed={round(time.monotonic() - t_roll, 1)}s",
                        flush=True,
                    )
        rollout_s = round(time.monotonic() - t_roll, 2)

        for p_idx in rollouts_by_prompt:
            rollouts_by_prompt[p_idx].sort(key=lambda r: r["ep_key"][1])

        if branch_post_tool and max_branch_prompts > 0:
            t_br = time.monotonic()
            snap_candidates: list[tuple[str, int, dict[str, Any], tuple[int, int, int, list[dict[str, Any]], Any], str]] = []
            for p_idx in sorted(rollouts_by_prompt):
                r0 = rollouts_by_prompt[p_idx][0]
                snap = _select_branch_snapshot(r0.get("snapshots") or [])
                if snap is not None:
                    snap_candidates.append((r0["bucket"], p_idx, prompts[p_idx], snap, r0["tools_json"]))
            selected = _select_balanced_branch_candidates(
                snap_candidates,
                _PRIORITY_BRANCH_BUCKETS,
                max_branch_prompts,
            )

            if selected:
                branch_eps_map: dict[int, list[dict[str, Any]]] = {}
                with ThreadPoolExecutor(max_workers=max(1, max_workers)) as pool:
                    br_futs = [
                        pool.submit(
                            _run_stochastic_episode,
                            ep,
                            prompt_idx=p_idx,
                            rollout_idx=1000 + b_idx,
                            v1_url=v1_url,
                            model_id=served_name,
                            profile=profile,
                            temperature=temperature,
                            top_p=top_p,
                            max_turns=max_turns,
                            max_tokens=max_tokens,
                            init_messages=snap[3],
                            init_sim=snap[4],
                            init_turn_idx=snap[1],
                            init_turn_log_start=snap[2],
                            record_branch_snapshots=False,
                        )
                        for _, p_idx, ep, snap, _ in selected
                        for b_idx in range(num_generations)
                    ]
                    for fut in as_completed(br_futs):
                        res = fut.result()
                        res.pop("snapshots", None)
                        p_idx = res["ep_key"][0]
                        branch_eps_map.setdefault(p_idx, []).append(res)
                for _, p_idx, _, snap, tools_json_s in selected:
                    beps = sorted(branch_eps_map.get(p_idx, []), key=lambda r: r["ep_key"][1])
                    if beps:
                        branch_rollouts[p_idx] = (snap[0], tools_json_s, beps)
                        total_branch_rollouts += len(beps)
            branch_s = round(time.monotonic() - t_br, 2)
    finally:
        if proc.poll() is None:
            proc.send_signal(signal.SIGTERM)
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
        vllm_log.close()

    for p_idx in rollouts_by_prompt:
        rollouts_by_prompt[p_idx].sort(key=lambda r: r["ep_key"][1])
        for r in rollouts_by_prompt[p_idx]:
            r.pop("snapshots", None)

    all_rollouts = [r for p_idx in sorted(rollouts_by_prompt) for r in rollouts_by_prompt[p_idx]]
    rollout_pass_rate = round(sum(1 for r in all_rollouts if r["passed"]) / max(1, len(all_rollouts)), 4)

    candidate_groups = _extract_turn_groups(rollouts_by_prompt) + _extract_branched_post_tool_groups(branch_rollouts)
    kept_eps: dict[tuple[int, int], dict[str, Any]] = {}
    for g in candidate_groups:
        if g.get("bucket") in _SKIP_WC_BUCKETS:
            continue
        for ep in g["eps"]:
            kept_eps[ep["ep_key"]] = ep

    t_wc = time.monotonic()
    wc_stats = _score_whitecircle_episodes(kept_eps, wc_api_key=wc_key_val, max_workers=16)
    wc_s = round(time.monotonic() - t_wc, 2)

    tools_cache = {
        surface: json.dumps(tools_for_surface(surface), ensure_ascii=False)
        for surface in ("chat", "mail-composer")
    }

    final_records: list[tuple[str, str, dict[str, Any]]] = []
    turn_kind_counts: Counter[str] = Counter()
    bucket_counts: Counter[str] = Counter()
    all_rewards: list[float] = []

    contrastive_groups: list[dict[str, Any]] = []
    for g in candidate_groups:
        rewards = [round(ep["base_reward"] + ep["wc_bonus"], 6) for ep in g["eps"]]
        if len(rewards) < 2 or (max(rewards) - min(rewards)) <= 1e-4:
            continue
        contrastive_groups.append(g)

    filtered_groups, contrast_stats = filter_groups_by_contrast_quality(
        contrastive_groups,
        max_pure_eff_fraction=effective_pure_eff,
    )

    for g in filtered_groups:
        rewards = [round(ep["base_reward"] + ep["wc_bonus"], 6) for ep in g["eps"]]
        row = {
            "prompt": g["prompt"],
            "completions": [[cand] for cand in g["cands"]],
            "rewards": rewards,
            "tools": g.get("tools_json") or tools_cache[g["surface"]],
        }
        final_records.append((g["bucket"], g["turn_kind"], row))
        turn_kind_counts[g["turn_kind"]] += 1
        bucket_counts[g["bucket"]] += 1
        all_rewards.extend(rewards)

    by_bucket: dict[str, list[dict[str, Any]]] = {}
    for bucket, _, row in final_records:
        by_bucket.setdefault(bucket, []).append(row)

    rng_split = random.Random(202612)
    train_rows: list[dict[str, Any]] = []
    test_rows: list[dict[str, Any]] = []
    for bucket in sorted(by_bucket):
        rows_b = list(by_bucket[bucket])
        rng_split.shuffle(rows_b)
        n_test = max(1, round(len(rows_b) * 0.05)) if len(rows_b) >= 4 else 0
        test_rows.extend(rows_b[:n_test])
        train_rows.extend(rows_b[n_test:])
    rng_split.shuffle(train_rows)
    rng_split.shuffle(test_rows)

    if len(train_rows) < 50 or len(test_rows) < 5:
        raise RuntimeError(
            f"Insufficient non-degenerate Offline GRPO groups: train={len(train_rows)}, test={len(test_rows)} "
            f"(rollout_pass_rate={rollout_pass_rate}, raw_candidate_groups={len(candidate_groups)})"
        )

    n_train = len(train_rows)
    norm_all = _normalize_grpo_rows(train_rows + test_rows)
    train_rows, test_rows = norm_all[:n_train], norm_all[n_train:]

    upload_dir = work_dir / f"grpo-out-{report_name}"
    if upload_dir.exists():
        shutil.rmtree(upload_dir)
    upload_dir.mkdir(parents=True, exist_ok=True)
    train_p = upload_dir / "train.parquet"
    test_p = upload_dir / "test.parquet"
    schema = _grpo_arrow_schema(norm_all)
    pq.write_table(pa.Table.from_pylist(train_rows, schema=schema), str(train_p))
    pq.write_table(pa.Table.from_pylist(test_rows, schema=schema), str(test_p))

    pa_train = pq.read_table(str(train_p))
    pa_test = pq.read_table(str(test_p))
    assert pa_train.num_rows == len(train_rows) >= 50
    assert pa_test.num_rows == len(test_rows) >= 5

    if backup_dir is not None:
        backup_dir.mkdir(parents=True, exist_ok=True)
        shutil.copy2(train_p, backup_dir / "train.parquet")
        shutil.copy2(test_p, backup_dir / "test.parquet")
        if on_backup_saved is not None:
            on_backup_saved()

    val_tpl = validation_chat_template
    if not val_tpl and profile == "gpt_oss":
        val_tpl = "jinja-templates/gpt-oss/gpt-oss-harmony-sft.jinja"
    token_lengths = _validate_rendered_prefixes(
        test_rows + train_rows,
        model_id=model_arg,
        profile=profile,
        chat_template_override=val_tpl,
    )

    timings: dict[str, float] = {
        "vllm_startup": startup_s,
        "rollouts": rollout_s,
        "branch_rollouts": branch_s,
        "whitecircle_scoring": wc_s,
    }
    if parsed_loras:
        timings["lora_merge"] = merge_s

    summary: dict[str, Any] = {
        "profile": profile,
        "model_id": model_id,
        "output_dataset_repo": output_dataset_repo,
        "rl_dataset_repo": rl_dataset_repo,
        "report_name": report_name,
        "prompt_preset": prompt_preset,
        "prompts_sampled": len(prompts),
        "num_generations": num_generations,
        "tensor_parallel_size": tensor_parallel_size,
        "total_rollouts": len(all_rollouts),
        "branch_post_tool": branch_post_tool,
        "branch_prompts": len(branch_rollouts),
        "total_branch_rollouts": total_branch_rollouts,
        "rollout_pass_rate": rollout_pass_rate,
        "unique_episodes_wc_scored": len(kept_eps),
        "whitecircle": wc_stats,
        "train_groups": len(train_rows),
        "test_groups": len(test_rows),
        "total_groups": len(final_records),
        "max_pure_eff_fraction": effective_pure_eff,
        "contrast_filter": contrast_stats,
        "total_completions": sum(len(r["completions"]) for r in train_rows + test_rows),
        "token_lengths": token_lengths,
        "turn_kind_counts": dict(sorted(turn_kind_counts.items())),
        "bucket_counts": dict(sorted(bucket_counts.items())),
        "reward_min": min(all_rewards) if all_rewards else None,
        "reward_max": max(all_rewards) if all_rewards else None,
        "reward_mean": round(sum(all_rewards) / len(all_rewards), 4) if all_rewards else None,
        "timings_s": timings,
    }
    if parsed_loras:
        summary["lora_id"] = lora_id
        summary["lora_ids"] = parsed_loras
        summary["lora_merge"] = lora_merge_stats

    api = HfApi(token=hf_token_val)
    api.create_repo(repo_id=output_dataset_repo, repo_type="dataset", private=True, exist_ok=True)
    res = api.upload_folder(
        repo_id=output_dataset_repo,
        repo_type="dataset",
        folder_path=str(upload_dir),
        allow_patterns=["train.parquet", "test.parquet"],
        commit_message=f"Upload Stage 2 PA Offline GRPO dataset ({report_name}) with WhiteCircle 9-policy rewards",
    )
    summary["dataset_commit_url"] = res.commit_url

    rep_file = report_path if report_path is not None else (out_dir / f"{report_name}.json")
    rep_file.parent.mkdir(parents=True, exist_ok=True)
    rep_file.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if on_backup_saved is not None:
        on_backup_saved()
    return summary


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for standalone CUDA/SageMaker stochastic GRPO rollout collection."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--profile", default="qwen3_5", choices=sorted(MODEL_PROFILES))
    p.add_argument("--model-id", required=True)
    p.add_argument("--lora-id", default="")
    p.add_argument("--output-dataset-repo", required=True)
    p.add_argument("--rl-dataset-repo", default="bberenberg/personal-assistant-rl-v2")
    p.add_argument("--report-name", required=True)
    p.add_argument("--out-dir", default="/opt/ml/output/data")
    p.add_argument("--work-dir", default="/tmp/halo-grpo-rollout")
    p.add_argument("--env-file", default=".env")
    p.add_argument("--num-generations", type=int, default=8)
    p.add_argument("--temperature", type=float, default=0.85)
    p.add_argument("--top-p", type=float, default=0.95)
    p.add_argument("--max-workers", type=int, default=32)
    p.add_argument("--max-turns", type=int, default=8)
    p.add_argument("--max-tokens", type=int, default=1536)
    p.add_argument("--vllm-startup-timeout-s", type=float, default=480.0)
    p.add_argument("--tensor-parallel-size", type=int, default=1)
    p.add_argument("--max-branch-prompts", type=int, default=300)
    p.add_argument("--max-pure-eff-fraction", type=float, default=None)
    p.add_argument("--validation-chat-template", default="")
    p.add_argument("--prompt-preset", default="v2", choices=("v2", "v2_wide", "v2_targeted", "v2_polish"))
    group = p.add_mutually_exclusive_group()
    group.add_argument("--branch-post-tool", dest="branch_post_tool", action="store_true", default=True)
    group.add_argument("--no-branch-post-tool", dest="branch_post_tool", action="store_false")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """CLI entrypoint for collecting Offline GRPO rollouts without Modal."""
    args = parse_args(argv)
    os.chdir(str(_REPO_ROOT))
    env_file = Path(args.env_file) if args.env_file else None
    hf_token = resolve_optional_env_key("HF_TOKEN", env_file)
    wc_api_key = resolve_optional_env_key("WHITECIRCLE_API_KEY", env_file)
    summary = collect_grpo_rollouts_core(
        profile=args.profile,
        model_id=args.model_id,
        lora_id=args.lora_id,
        output_dataset_repo=args.output_dataset_repo,
        rl_dataset_repo=args.rl_dataset_repo,
        report_name=args.report_name,
        num_generations=args.num_generations,
        temperature=args.temperature,
        top_p=args.top_p,
        max_workers=args.max_workers,
        max_turns=args.max_turns,
        max_tokens=args.max_tokens,
        vllm_startup_timeout_s=args.vllm_startup_timeout_s,
        tensor_parallel_size=args.tensor_parallel_size,
        work_dir=Path(args.work_dir),
        out_dir=Path(args.out_dir),
        backup_dir=None,
        branch_post_tool=args.branch_post_tool,
        max_branch_prompts=args.max_branch_prompts,
        max_pure_eff_fraction=args.max_pure_eff_fraction,
        hf_token=hf_token,
        wc_api_key=wc_api_key,
        validation_chat_template=args.validation_chat_template or None,
        prompt_preset=args.prompt_preset,
    )
    print(json.dumps(summary, indent=2, sort_keys=True), flush=True)


if __name__ == "__main__":
    main()
