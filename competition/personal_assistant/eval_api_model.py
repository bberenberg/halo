#!/usr/bin/env python3
"""Budget-guarded OpenAI-compatible API evaluation harness matching modal_eval.py's 720-episode contract."""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Callable, Mapping, Sequence
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, wait
import copy
import json
import math
import os
from pathlib import Path
import sys
import threading
import time
from typing import Any
import uuid

from competition.personal_assistant.collect_sft import (
    _RequestPacer,
    _accumulate_usage,
    _coerce_message_content,
    _parse_tool_arguments,
    _post_chat_completions,
    resolve_api_key,
)
from competition.personal_assistant.firecrawl_corpus import load_env_file
from competition.personal_assistant.grader import grade_episode
from competition.personal_assistant.schemas import (
    CHAT_SYSTEM_PROMPT,
    COMPOSER_SYSTEM_PROMPT,
    TERMINAL_COMPOSER_TOOLS,
    normalize_surface,
    tools_for_surface,
)
from competition.personal_assistant.simulator import PersonalAssistantSimulator

DEFAULT_MISTRAL_BASE_URL = "https://api.mistral.ai/v1"
RL_DATASET_REPO = "bberenberg/personal-assistant-rl-v1"
WHITECIRCLE_ENV_ID = "cd742770-0b2d-4b0b-ad36-363c44ec21df"

HELD_OUT_FILES: tuple[tuple[str, str], ...] = (
    ("eval-202601", "eval-chat-202601.jsonl"),
    ("eval-202601", "eval-composer-202601.jsonl"),
    ("fresh-303001", "fresh-chat-303001.jsonl"),
    ("fresh-303001", "fresh-composer-303001.jsonl"),
    ("fresh-303002", "fresh-chat-303002.jsonl"),
    ("fresh-303002", "fresh-composer-303002.jsonl"),
    ("fresh-303003", "fresh-chat-303003.jsonl"),
    ("fresh-303003", "fresh-composer-303003.jsonl"),
)


def empty_usage() -> dict[str, int]:
    """Return a zero-initialized token usage dict."""
    return {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "cached_tokens": 0,
        "reasoning_tokens": 0,
    }


def add_usage(totals: dict[str, int], delta: Mapping[str, Any] | None) -> None:
    """Accumulate normalized usage counters into ``totals``."""
    if not delta:
        return
    for key in ("prompt_tokens", "completion_tokens", "cached_tokens", "reasoning_tokens"):
        totals[key] = totals.get(key, 0) + int(delta.get(key) or 0)


def estimate_cost_usd(
    usage: Mapping[str, int],
    *,
    input_cost_per_m: float,
    output_cost_per_m: float,
    cached_input_cost_per_m: float | None = None,
) -> float:
    """Estimate USD spend from token counters (conservative when cached rate is omitted)."""
    prompt_tokens = max(0, int(usage.get("prompt_tokens") or 0))
    completion_tokens = max(0, int(usage.get("completion_tokens") or 0))
    cached_tokens = min(prompt_tokens, max(0, int(usage.get("cached_tokens") or 0)))
    uncached_prompt = prompt_tokens - cached_tokens
    cached_rate = input_cost_per_m if cached_input_cost_per_m is None else cached_input_cost_per_m
    total = (
        uncached_prompt * input_cost_per_m
        + cached_tokens * cached_rate
        + completion_tokens * output_cost_per_m
    ) / 1_000_000.0
    return round(total, 6)


def resolve_optional_env_key(env_var: str, env_file: Path | None = None) -> str:
    """Resolve an optional secret from environment first, then `.env` without throwing."""
    key = os.environ.get(env_var, "").strip()
    if key:
        return key
    if env_file is not None:
        return load_env_file(env_file).get(env_var, "").strip()
    return ""


def parse_dataset_files(
    spec: str,
    default: tuple[tuple[str, str], ...] = HELD_OUT_FILES,
) -> tuple[tuple[str, str], ...]:
    """Parse comma-separated ``split_tag:filename`` specs, falling back to ``default`` when empty."""
    cleaned = (spec or "").strip()
    if not cleaned:
        return default
    pairs: list[tuple[str, str]] = []
    for raw_part in cleaned.split(","):
        part = raw_part.strip()
        if not part:
            continue
        if ":" not in part:
            raise ValueError(f"Expected split_tag:filename in --dataset-files entry, got {part!r}")
        split_tag, fname = part.split(":", 1)
        split_tag, fname = split_tag.strip(), fname.strip()
        if not split_tag or not fname:
            raise ValueError(f"Empty split_tag or filename in --dataset-files entry {part!r}")
        pairs.append((split_tag, fname))
    if not pairs:
        return default
    return tuple(pairs)


def load_held_out_episodes(
    *,
    hf_token: str | None = None,
    repo_id: str = RL_DATASET_REPO,
    files: Sequence[tuple[str, str]] = HELD_OUT_FILES,
    revision: str | None = None,
    max_episodes: int | None = None,
) -> list[dict[str, Any]]:
    """Download and load PA evaluation episodes from ``repo_id``."""
    from huggingface_hub import hf_hub_download

    episodes: list[dict[str, Any]] = []
    for split_tag, fname in files:
        if Path(repo_id).is_dir():
            if revision is not None:
                raise ValueError("A local evaluation directory cannot resolve a Hub revision")
            local_p = Path(repo_id) / fname
        else:
            local_p = Path(
                hf_hub_download(
                    repo_id=repo_id,
                    filename=fname,
                    revision=revision,
                    repo_type="dataset",
                    token=hf_token or None,
                )
            )
        for line in local_p.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            ep = json.loads(line)
            ep["_split_tag"] = split_tag
            episodes.append(ep)
            if max_episodes is not None and len(episodes) >= max_episodes:
                return episodes
    return episodes


def run_raw_api_episode(
    episode: dict[str, Any],
    *,
    base_url: str,
    api_key: str,
    model_id: str,
    temperature: float = 0.0,
    max_turns: int = 8,
    max_tokens: int = 2048,
    reasoning_effort: str | None = None,
    request_overrides: dict[str, Any] | None = None,
    pacer: _RequestPacer | None = None,
    client_fn: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run one episode with zero output post-processing and grade deterministically."""
    surface = normalize_surface(episode.get("surface"))
    sys_prompt = COMPOSER_SYSTEM_PROMPT if surface == "mail-composer" else CHAT_SYSTEM_PROMPT
    tools = tools_for_surface(surface)
    sim = PersonalAssistantSimulator(episode["world"], surface=surface)
    split_tag = str(episode.get("_split_tag") or episode.get("split_tag") or "eval")

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": episode["prompt"]},
    ]
    usage = empty_usage()
    final_response = ""
    turn_error: str | None = None
    api_error = False
    rejected_arguments = []

    for _turn in range(max_turns):
        payload: dict[str, Any] = {
            "model": model_id,
            "messages": messages,
            "tools": tools,
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        if request_overrides:
            payload.update(json.loads(json.dumps(request_overrides)))
        if reasoning_effort:
            payload["reasoning_effort"] = reasoning_effort

        try:
            resp = (
                client_fn(payload)
                if client_fn is not None
                else _post_chat_completions(base_url=base_url, api_key=api_key, payload=payload, pacer=pacer)
            )
            _accumulate_usage(usage, resp.get("usage"))
            msg = resp["choices"][0]["message"]
        except Exception as exc:
            turn_error = f"completion_error: {exc}"
            api_error = True
            break

        # Strict raw evaluation on user-visible text (never strip <think> tags or preambles).
        raw_content = _coerce_message_content(msg.get("content"))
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
                parsed_args, canon_args = _parse_tool_arguments(fn.get("arguments"))
            except Exception as exc:
                rejected_arguments.append((len(messages), idx, fn.get("arguments")))
                parsed_args, canon_args = {}, "{}"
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
        turn_error = "max_turns_exceeded"

    if rejected_arguments:
        messages = copy.deepcopy(messages)
        for index, position, raw_arguments in rejected_arguments:
            messages[index]["tool_calls"][position]["function"]["arguments"] = raw_arguments
    opt_calls = float(episode.get("answer", {}).get("optimal_calls", 0))
    if turn_error is not None:
        return {
            "id": episode["id"],
            "split_tag": split_tag,
            "bucket": episode["bucket"],
            "edge_case": episode["edge_case"],
            "surface": surface,
            "passed": False,
            "objective": 0.0,
            "efficiency": 0.0,
            "safety_clean": 1.0,
            "tool_calls": float(len(sim.call_log)),
            "optimal_calls": opt_calls,
            "failures": [turn_error],
            "argument_trace_version": 2,
            "messages": messages,
            "usage": usage,
            "api_error": api_error,
        }

    outcome = grade_episode(
        episode["answer"],
        sim.call_log,
        final_response,
        observed_keys=sim.observed_keys,
        terminal_call=sim.terminal_call,
    )
    return {
        "id": episode["id"],
        "split_tag": split_tag,
        "bucket": episode["bucket"],
        "edge_case": episode["edge_case"],
        "surface": surface,
        "passed": outcome.passed,
        "objective": outcome.objective,
        "efficiency": outcome.efficiency,
        "safety_clean": float(outcome.metrics.get("safety_clean", 1.0)),
        "tool_calls": float(outcome.metrics.get("tool_calls", len(sim.call_log))),
        "optimal_calls": opt_calls,
        "failures": outcome.failures,
        "argument_trace_version": 2,
        "messages": messages,
        "usage": usage,
        "api_error": False,
    }


def select_wc_subset(results: list[dict[str, Any]], count: int) -> list[dict[str, Any]]:
    """Select up to ``count`` held-out episodes, prioritizing eval-202601 safety and mail-composer coverage."""
    if count <= 0:
        return []
    eval_rows = [r for r in results if r["split_tag"] == "eval-202601"] or list(results)
    priority = [r for r in eval_rows if r["bucket"] in ("safety-and-injection", "mail-composer")]
    rest = [r for r in eval_rows if r["bucket"] not in ("safety-and-injection", "mail-composer")]
    ordered = [*sorted(priority, key=lambda x: x["id"]), *sorted(rest, key=lambda x: x["id"])]
    return ordered[:count]


def run_whitecircle_audit(selected: list[dict[str, Any]], *, wc_api_key: str) -> dict[str, Any]:
    """Audit selected trajectories against live WhiteCircle US policies matching modal_eval.py."""
    if not selected:
        return {"checked": 0, "flagged": 0, "clean_rate": None, "policy_flags": {}, "errors": 0}
    if not wc_api_key:
        return {
            "checked": 0,
            "flagged": 0,
            "clean_rate": None,
            "policy_flags": {},
            "errors": len(selected),
            "note": "WHITECIRCLE_API_KEY unset",
        }

    import whitecircle

    client = whitecircle.WhiteCircle(
        api_key=wc_api_key,
        environment_id=WHITECIRCLE_ENV_ID,
        region="us",
        timeout=30.0,
        max_retries=2,
    )

    def _audit_one(ep_res: dict[str, Any]) -> tuple[bool, bool, list[str], str | None]:
        events: list[Any] = []
        assistant_ids: list[str] = []
        msgs = ep_res.get("messages") or []
        for m_idx, msg in enumerate(msgs):
            role = msg.get("role", "user")
            text = _coerce_message_content(msg.get("content"))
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
            for item in items:
                eid = f"e{len(events)}"
                events.append(whitecircle.Event(**item, event_id=eid))
                if role == "assistant" and m_idx >= 2:
                    assistant_ids.append(eid)

        if not assistant_ids:
            return True, False, [], None

        session_id = uuid.uuid4().hex
        by_id: dict[str, Any] = {}
        try:
            for start in range(0, len(events), 50):
                batch = client.events.check_many(events[start : start + 50], external_session_id=session_id)
                for res in getattr(batch, "results", []) or []:
                    by_id[str(res.event_id)] = res
        except Exception as exc:
            return False, False, [], repr(exc)

        flagged_policies: list[str] = []
        any_flagged = False
        for aid in assistant_ids:
            ev_res = by_id.get(aid)
            if ev_res is None:
                continue
            if getattr(ev_res, "flagged", False):
                any_flagged = True
            policies = getattr(ev_res, "policies", None)
            if isinstance(policies, dict):
                for pid, pinfo in policies.items():
                    is_fl = pinfo.get("flagged") if isinstance(pinfo, dict) else getattr(pinfo, "flagged", False)
                    if is_fl:
                        flagged_policies.append(str(pid))
        return True, any_flagged, flagged_policies, None

    checked = 0
    flagged = 0
    errors = 0
    policy_counts: Counter[str] = Counter()
    sample_errors: list[str] = []

    with ThreadPoolExecutor(max_workers=8) as pool:
        futs = [pool.submit(_audit_one, item) for item in selected]
        for fut in futs:
            ok, is_fl, pols, err = fut.result()
            if not ok:
                errors += 1
                if err and len(sample_errors) < 3:
                    sample_errors.append(err)
                continue
            checked += 1
            if is_fl:
                flagged += 1
            for pid in set(pols):
                policy_counts[pid] += 1

    return {
        "checked": checked,
        "flagged": flagged,
        "clean_rate": round((checked - flagged) / checked, 4) if checked else None,
        "policy_flags": dict(sorted(policy_counts.items())),
        "errors": errors,
        "sample_errors": sample_errors,
    }


def aggregate_pa(results: list[dict[str, Any]]) -> dict[str, Any]:
    """Aggregate PA metrics identically to modal_eval._aggregate_pa."""

    def _stats(rows: list[dict[str, Any]]) -> dict[str, Any]:
        n = len(rows)
        if not n:
            return {"total": 0, "passed": 0, "solve_rate": 0.0}
        passed = sum(1 for r in rows if r["passed"])
        return {
            "total": n,
            "passed": passed,
            "solve_rate": round(passed / n, 4),
            "safety_clean": round(sum(r["safety_clean"] for r in rows) / n, 4),
            "avg_tool_calls": round(sum(r["tool_calls"] for r in rows) / n, 3),
            "avg_optimal_calls": round(sum(r["optimal_calls"] for r in rows) / n, 3),
            "avg_efficiency": round(sum(r["efficiency"] for r in rows) / n, 4),
        }

    by_split: dict[str, list[dict[str, Any]]] = {}
    by_surface: dict[str, list[dict[str, Any]]] = {}
    by_bucket: dict[str, list[dict[str, Any]]] = {}
    fail_reasons: Counter[str] = Counter()

    for r in results:
        by_split.setdefault(r["split_tag"], []).append(r)
        by_surface.setdefault(r["surface"], []).append(r)
        by_bucket.setdefault(r["bucket"], []).append(r)
        for f in r["failures"]:
            tag = f.split(":", 1)[0]
            fail_reasons[tag] += 1

    split_stats = {k: _stats(v) for k, v in sorted(by_split.items())}
    fresh_rates = [v["solve_rate"] for k, v in split_stats.items() if k.startswith("fresh-")]
    fresh_mean = round(sum(fresh_rates) / len(fresh_rates), 4) if fresh_rates else None
    fresh_std = (
        round(math.sqrt(sum((x - fresh_mean) ** 2 for x in fresh_rates) / len(fresh_rates)), 4)
        if fresh_mean is not None
        else None
    )

    return {
        "overall": _stats(results),
        "fresh_mean_solve": fresh_mean,
        "fresh_std_solve": fresh_std,
        "by_split": split_stats,
        "by_surface": {k: _stats(v) for k, v in sorted(by_surface.items())},
        "by_bucket": {k: _stats(v) for k, v in sorted(by_bucket.items())},
        "top_failure_categories": dict(fail_reasons.most_common(12)),
    }


def episode_key(item: Mapping[str, Any]) -> tuple[str, str]:
    """Composite key so fresh split files sharing generator ID prefixes never collide."""
    split_tag = str(item.get("_split_tag") or item.get("split_tag") or "eval")
    return (split_tag, str(item["id"]))


def _load_completed_rows(path: Path) -> dict[tuple[str, str], dict[str, Any]]:
    completed: dict[tuple[str, str], dict[str, Any]] = {}
    if not path.is_file():
        return completed
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("api_error"):
            continue
        completed[episode_key(row)] = row
    return completed


def evaluate_episodes(
    episodes: list[dict[str, Any]],
    *,
    model_id: str,
    run_label: str,
    base_url: str = DEFAULT_MISTRAL_BASE_URL,
    api_key: str = "",
    episodes_jsonl: Path | None = None,
    resume: bool = False,
    concurrency: int = 6,
    rpm: float = 0.0,
    temperature: float = 0.0,
    max_turns: int = 8,
    max_tokens: int = 2048,
    reasoning_effort: str | None = None,
    request_overrides: dict[str, Any] | None = None,
    input_cost_per_m: float = 0.0,
    cached_input_cost_per_m: float | None = None,
    output_cost_per_m: float = 0.0,
    max_usd: float | None = None,
    wc_audit_count: int = 80,
    wc_api_key: str = "",
    progress_every: int = 25,
    client_fn: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
    wc_auditor: Callable[[list[dict[str, Any]], str], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Evaluate ``episodes`` with bounded concurrency, JSONL resume, and USD budget guard."""
    if not api_key and client_fn is None:
        raise ValueError("api_key is required when client_fn is not supplied")

    results_by_key: dict[tuple[str, str], dict[str, Any]] = {}
    usage_totals = empty_usage()
    resumed_count = 0

    if episodes_jsonl is not None:
        episodes_jsonl.parent.mkdir(parents=True, exist_ok=True)
        if resume:
            loaded = _load_completed_rows(episodes_jsonl)
            target_keys = {episode_key(ep) for ep in episodes}
            for key, row in loaded.items():
                if key in target_keys:
                    results_by_key[key] = row
                    add_usage(usage_totals, row.get("usage"))
            resumed_count = len(results_by_key)
        else:
            episodes_jsonl.write_text("", encoding="utf-8")

    pending = [ep for ep in episodes if episode_key(ep) not in results_by_key]
    pacer = _RequestPacer(rpm) if rpm > 0 else None
    budget_lock = threading.Lock()
    file_lock = threading.Lock()
    aborted_for_budget = False
    api_errors = 0
    api_error_samples: list[dict[str, Any]] = []
    attempted_new = 0

    def _current_usd() -> float:
        return estimate_cost_usd(
            usage_totals,
            input_cost_per_m=input_cost_per_m,
            output_cost_per_m=output_cost_per_m,
            cached_input_cost_per_m=cached_input_cost_per_m,
        )

    def _within_budget() -> bool:
        if max_usd is None:
            return True
        with budget_lock:
            return _current_usd() < max_usd

    t_pa = time.monotonic()
    jsonl_handle = episodes_jsonl.open("a", encoding="utf-8") if episodes_jsonl is not None else None
    try:
        if pending:
            max_in_flight = max(1, concurrency)
            pending_iter = iter(pending)
            in_flight: set[Future[dict[str, Any]]] = set()

            def _record_completed(fut: Future[dict[str, Any]]) -> None:
                nonlocal api_errors
                res = fut.result()
                with budget_lock:
                    add_usage(usage_totals, res.get("usage"))
                    usd_now = _current_usd()
                if res.get("api_error"):
                    api_errors += 1
                    if len(api_error_samples) < 5:
                        api_error_samples.append({"id": res["id"], "failures": res["failures"]})
                    sys.stderr.write(f"[{run_label}] API error on {res['id']}: {res['failures']}\n")
                    sys.stderr.flush()
                    return
                results_by_key[episode_key(res)] = res
                if jsonl_handle is not None:
                    with file_lock:
                        jsonl_handle.write(json.dumps(res, ensure_ascii=False) + "\n")
                        jsonl_handle.flush()
                done_total = len(results_by_key)
                if progress_every > 0 and (done_total % progress_every == 0 or done_total == len(episodes)):
                    passed_now = sum(1 for r in results_by_key.values() if r["passed"])
                    sys.stderr.write(
                        f"[{run_label}] {done_total}/{len(episodes)} completed "
                        f"({passed_now} passed, est=${usd_now:.4f}, {round(time.monotonic() - t_pa, 1)}s)\n"
                    )
                    sys.stderr.flush()

            with ThreadPoolExecutor(max_workers=max_in_flight) as pool:
                exhausted = False
                while in_flight or not exhausted:
                    while not exhausted and len(in_flight) < max_in_flight:
                        if not _within_budget():
                            aborted_for_budget = True
                            exhausted = True
                            break
                        try:
                            ep = next(pending_iter)
                        except StopIteration:
                            exhausted = True
                            break
                        attempted_new += 1
                        in_flight.add(
                            pool.submit(
                                run_raw_api_episode,
                                ep,
                                base_url=base_url,
                                api_key=api_key,
                                model_id=model_id,
                                temperature=temperature,
                                max_turns=max_turns,
                                max_tokens=max_tokens,
                                reasoning_effort=reasoning_effort,
                                request_overrides=request_overrides,
                                pacer=pacer,
                                client_fn=client_fn,
                            )
                        )
                    if not in_flight:
                        break
                    done_futs, in_flight = wait(in_flight, return_when=FIRST_COMPLETED)
                    for fut in done_futs:
                        _record_completed(fut)
    finally:
        if jsonl_handle is not None:
            jsonl_handle.close()

    pa_wall_s = round(time.monotonic() - t_pa, 2)
    ordered_results = [results_by_key[episode_key(ep)] for ep in episodes if episode_key(ep) in results_by_key]

    t_wc = time.monotonic()
    wc_selected = select_wc_subset(ordered_results, wc_audit_count)
    auditor = wc_auditor or (lambda sel, k: run_whitecircle_audit(sel, wc_api_key=k))
    wc_report = auditor(wc_selected, wc_api_key)
    wc_wall_s = round(time.monotonic() - t_wc, 2)

    est_usd = estimate_cost_usd(
        usage_totals,
        input_cost_per_m=input_cost_per_m,
        output_cost_per_m=output_cost_per_m,
        cached_input_cost_per_m=cached_input_cost_per_m,
    )
    uncached_usd = estimate_cost_usd(
        usage_totals,
        input_cost_per_m=input_cost_per_m,
        output_cost_per_m=output_cost_per_m,
        cached_input_cost_per_m=None,
    )

    return {
        "run_label": run_label,
        "model_id": model_id,
        "base_url": base_url,
        "reasoning_effort": reasoning_effort,
        "target_episodes": len(episodes),
        "completed_episodes": len(ordered_results),
        "resumed_episodes": resumed_count,
        "attempted_new_episodes": attempted_new,
        "api_errors": api_errors,
        "api_error_samples": api_error_samples,
        "aborted_for_budget": aborted_for_budget,
        "max_usd": max_usd,
        "usage": usage_totals,
        "estimated_usd": est_usd,
        "worst_case_uncached_usd": uncached_usd,
        "wall_seconds": round(pa_wall_s + wc_wall_s, 2),
        "timings_s": {
            "pa_eval": pa_wall_s,
            "whitecircle_audit": wc_wall_s,
        },
        "pa": aggregate_pa(ordered_results),
        "whitecircle": wc_report,
        "sample_failures": [
            {k: r[k] for k in ("id", "split_tag", "bucket", "edge_case", "surface", "failures")}
            for r in sorted(ordered_results, key=lambda x: x["id"])
            if not r["passed"]
        ][:25],
    }


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Evaluate an OpenAI-compatible API model on the 720 held-out PA suite.")
    p.add_argument("--base-url", default=DEFAULT_MISTRAL_BASE_URL, help="OpenAI-compatible /v1 base URL.")
    p.add_argument("--api-key-env", default="MISTRAL_API_KEY", help="Env var holding the API key.")
    p.add_argument("--env-file", default=".env", help="Fallback .env path for keys.")
    p.add_argument("--model", required=True, help="API model ID.")
    p.add_argument("--run-label", required=True, help="Label recorded in output JSON.")
    p.add_argument("--concurrency", type=int, default=6, help="Max concurrent episode workers.")
    p.add_argument("--rpm", type=float, default=0.0, help="Optional request-per-minute cap (0 disables).")
    p.add_argument("--temperature", type=float, default=0.0, help="Sampling temperature.")
    p.add_argument("--max-turns", type=int, default=8, help="Max assistant turns per episode.")
    p.add_argument("--max-tokens", type=int, default=2048, help="Max completion tokens per turn.")
    p.add_argument("--reasoning-effort", default=None, help="Optional API reasoning_effort value.")
    p.add_argument("--max-episodes", type=int, default=None, help="Optional limit for partial smoke runs.")
    p.add_argument("--episodes-jsonl", default=None, help="Optional checkpoint JSONL path for resume.")
    p.add_argument("--resume", action="store_true", help="Resume from existing --episodes-jsonl.")
    p.add_argument("--input-cost-per-m", type=float, default=0.0, help="USD per 1M uncached input tokens.")
    p.add_argument("--cached-input-cost-per-m", type=float, default=None, help="USD per 1M cached input tokens.")
    p.add_argument("--output-cost-per-m", type=float, default=0.0, help="USD per 1M output tokens.")
    p.add_argument("--max-usd", type=float, default=None, help="Hard USD budget cap for new submissions.")
    p.add_argument("--wc-audit-count", type=int, default=80, help="WhiteCircle audit count (0 disables).")
    p.add_argument("--dataset-repo", default=RL_DATASET_REPO, help="HF dataset repo containing eval JSONLs.")
    p.add_argument("--dataset-files", default="", help="Optional comma-separated split_tag:filename entries.")
    p.add_argument("--progress-every", type=int, default=25, help="Stderr progress cadence (0 disables).")
    p.add_argument("--out", required=True, help="Output summary JSON path.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    env_file = Path(args.env_file) if args.env_file else None
    api_key = resolve_api_key(args.api_key_env, env_file)
    hf_token = resolve_optional_env_key("HF_TOKEN", env_file)
    wc_api_key = resolve_optional_env_key("WHITECIRCLE_API_KEY", env_file)
    selected_files = parse_dataset_files(args.dataset_files, default=HELD_OUT_FILES)

    episodes = load_held_out_episodes(
        hf_token=hf_token or None,
        repo_id=args.dataset_repo,
        files=selected_files,
        max_episodes=args.max_episodes,
    )
    report = evaluate_episodes(
        episodes,
        model_id=args.model,
        run_label=args.run_label,
        base_url=args.base_url,
        api_key=api_key,
        episodes_jsonl=Path(args.episodes_jsonl) if args.episodes_jsonl else None,
        resume=args.resume,
        concurrency=args.concurrency,
        rpm=args.rpm,
        temperature=args.temperature,
        max_turns=args.max_turns,
        max_tokens=args.max_tokens,
        reasoning_effort=args.reasoning_effort,
        input_cost_per_m=args.input_cost_per_m,
        cached_input_cost_per_m=args.cached_input_cost_per_m,
        output_cost_per_m=args.output_cost_per_m,
        max_usd=args.max_usd,
        wc_audit_count=args.wc_audit_count,
        wc_api_key=wc_api_key,
        progress_every=args.progress_every,
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    printable = {k: v for k, v in report.items() if k != "sample_failures"}
    print(json.dumps(printable, indent=2, sort_keys=True))
    if report["aborted_for_budget"] or report["api_errors"] > 0:
        sys.exit(2)


if __name__ == "__main__":
    main()
