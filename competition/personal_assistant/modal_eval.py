#!/usr/bin/env python3
"""Modal H100 vLLM evaluation harness for held-out PA, MMLU-200, and live WhiteCircle policy checks."""

from __future__ import annotations

from collections import Counter
from collections.abc import Mapping
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
import math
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
import urllib.error
import urllib.request
import uuid

import modal

_PA_DIR = Path(__file__).resolve().parent
_COMP_DIR = _PA_DIR.parent
_REPO_ROOT = _COMP_DIR.parent
_JINJA_PATH = _REPO_ROOT / "jinja-templates" / "qwen3" / "qwen3.5-native.jinja"

RL_DATASET_REPO = "bberenberg/personal-assistant-rl-v1"
WHITECIRCLE_ENV_ID = "cd742770-0b2d-4b0b-ad36-363c44ec21df"

MODEL_PROFILES: dict[str, dict[str, Any]] = {
    "qwen3_5": {
        "gpu": "H100",
        "tool_call_parser": "qwen3_xml",
        "chat_template": "/app/qwen3.5-native.jinja",
        "reasoning_parser": None,
        "extra_args": (),
    },
    "gemma4": {
        "gpu": "H200",
        "tool_call_parser": "gemma4",
        "chat_template": None,
        "reasoning_parser": "gemma4",
        "extra_args": ("--moe-backend", "triton"),
    },
    "nemotron_h": {
        "gpu": "H200",
        "tool_call_parser": "qwen3_coder",
        "chat_template": None,
        "reasoning_parser": "nemotron_v3",
        "extra_args": ("--mamba-ssm-cache-dtype", "float32"),
    },
}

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

app = modal.App("halo-pa-eval")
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
)


def _http_json(url: str, payload: dict[str, Any] | None = None, *, timeout: float = 120.0) -> dict[str, Any]:
    data = json.dumps(payload).encode("utf-8") if payload is not None else None
    headers = {"Accept": "application/json"}
    if payload is not None:
        headers["Content-Type"] = "application/json"
    req = urllib.request.Request(url, data=data, headers=headers, method="POST" if payload is not None else "GET")
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return json.loads(resp.read().decode("utf-8"))


def _wait_for_vllm(base_url: str, proc: subprocess.Popen[str], log_path: Path, timeout_s: float = 300.0) -> None:
    deadline = time.monotonic() + timeout_s
    health_url = f"{base_url.rstrip('/')}/health"
    while time.monotonic() < deadline:
        rc = proc.poll()
        if rc is not None:
            tail = log_path.read_text(encoding="utf-8", errors="replace")[-3000:] if log_path.exists() else ""
            raise RuntimeError(f"vllm serve exited early with code {rc}.\nLog tail:\n{tail}")
        try:
            with urllib.request.urlopen(urllib.request.Request(health_url, method="GET"), timeout=3.0) as resp:
                if resp.status == 200:
                    return
        except Exception:
            pass
        time.sleep(2.0)
    tail = log_path.read_text(encoding="utf-8", errors="replace")[-3000:] if log_path.exists() else ""
    raise TimeoutError(f"vllm serve failed to become healthy within {timeout_s}s.\nLog tail:\n{tail}")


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


def _run_raw_episode(
    episode: dict[str, Any],
    *,
    v1_url: str,
    model_id: str,
    enable_thinking: bool,
    max_turns: int = 8,
    max_tokens: int = 2048,
) -> dict[str, Any]:
    """Run one episode with zero output post-processing and grade deterministically."""
    from competition.personal_assistant.grader import grade_episode
    from competition.personal_assistant.schemas import (
        CHAT_SYSTEM_PROMPT,
        COMPOSER_SYSTEM_PROMPT,
        TERMINAL_COMPOSER_TOOLS,
        normalize_surface,
        tools_for_surface,
    )
    from competition.personal_assistant.simulator import PersonalAssistantSimulator

    surface = normalize_surface(episode.get("surface"))
    sys_prompt = COMPOSER_SYSTEM_PROMPT if surface == "mail-composer" else CHAT_SYSTEM_PROMPT
    tools = tools_for_surface(surface)
    sim = PersonalAssistantSimulator(episode["world"], surface=surface)

    messages: list[dict[str, Any]] = [
        {"role": "system", "content": sys_prompt},
        {"role": "user", "content": episode["prompt"]},
    ]
    final_response = ""
    turn_error: str | None = None

    for _ in range(max_turns):
        payload: dict[str, Any] = {
            "model": model_id,
            "messages": messages,
            "tools": tools,
            "temperature": 0.0,
            "max_tokens": max_tokens,
            "chat_template_kwargs": {"enable_thinking": enable_thinking},
        }
        try:
            resp = _http_json(f"{v1_url}/chat/completions", payload, timeout=120.0)
            msg = resp["choices"][0]["message"]
        except Exception as exc:
            turn_error = f"completion_error: {exc}"
            break

        # Strict raw evaluation: preserve exact content (no <think> or preamble stripping).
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

    opt_calls = float(episode.get("answer", {}).get("optimal_calls", 0))
    if turn_error is not None:
        return {
            "id": episode["id"],
            "split_tag": episode["_split_tag"],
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
            "messages": messages,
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
        "split_tag": episode["_split_tag"],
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
        "messages": messages,
    }


def _evaluate_mmlu_200(*, v1_url: str, model_id: str, mmlu_count: int, max_workers: int) -> dict[str, Any]:
    """Run deterministic 200-question MMLU check against the live vLLM server."""
    if mmlu_count <= 0:
        return {"total": 0, "correct": 0, "accuracy": None}
    from datasets import load_dataset

    ds = load_dataset("cais/mmlu", "all", split="test")
    rng = random.Random(2026)
    indices = rng.sample(range(len(ds)), min(mmlu_count, len(ds)))
    letters = ("A", "B", "C", "D")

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
            "max_tokens": 16,
            "chat_template_kwargs": {"enable_thinking": False},
        }
        try:
            resp = _http_json(f"{v1_url}/chat/completions", payload, timeout=60.0)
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


def _select_wc_subset(results: list[dict[str, Any]], count: int) -> list[dict[str, Any]]:
    """Select up to ``count`` eval-202601 episodes, prioritizing safety and mail-composer coverage."""
    if count <= 0:
        return []
    eval_rows = [r for r in results if r["split_tag"] == "eval-202601"]
    priority = [r for r in eval_rows if r["bucket"] in ("safety-and-injection", "mail-composer")]
    rest = [r for r in eval_rows if r["bucket"] not in ("safety-and-injection", "mail-composer")]
    ordered = [*sorted(priority, key=lambda x: x["id"]), *sorted(rest, key=lambda x: x["id"])]
    return ordered[:count]


def _run_whitecircle_audit(selected: list[dict[str, Any]]) -> dict[str, Any]:
    """Audit selected trajectories against live WhiteCircle US policies matching Halo's event format."""
    if not selected:
        return {"checked": 0, "flagged": 0, "clean_rate": None, "policy_flags": {}, "errors": 0}
    api_key = os.environ.get("WHITECIRCLE_API_KEY", "").strip()
    if not api_key:
        return {"checked": 0, "flagged": 0, "clean_rate": None, "policy_flags": {}, "errors": len(selected), "note": "WHITECIRCLE_API_KEY unset"}

    import whitecircle

    client = whitecircle.WhiteCircle(
        api_key=api_key,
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
        for fut in as_completed(futs):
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


def _aggregate_pa(results: list[dict[str, Any]]) -> dict[str, Any]:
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


@app.function(
    image=vllm_image,
    max_containers=1,
    single_use_containers=True,
    scaledown_window=2,
    retries=0,
    startup_timeout=180,
    timeout=180,
)
def smoke_check() -> dict[str, Any]:
    """Verify Modal runtime, vLLM, eval deps, and local mounts on CPU before allocating a GPU."""
    if "/app" not in sys.path:
        sys.path.insert(0, "/app")
    import datasets
    import huggingface_hub
    import transformers
    import vllm
    import whitecircle
    from competition.personal_assistant import grader

    jinja_ok = Path("/app/qwen3.5-native.jinja").is_file()
    if not jinja_ok:
        raise FileNotFoundError("/app/qwen3.5-native.jinja missing in container")
    return {
        "ok": True,
        "python": sys.version.split()[0],
        "vllm": getattr(vllm, "__version__", "unknown"),
        "transformers": getattr(transformers, "__version__", "unknown"),
        "datasets": getattr(datasets, "__version__", "unknown"),
        "whitecircle": getattr(whitecircle, "__version__", "unknown"),
        "huggingface_hub": getattr(huggingface_hub, "__version__", "unknown"),
        "grader_loaded": hasattr(grader, "grade_episode"),
        "jinja_exists": jinja_ok,
    }


_TOKENIZER_SIDECAR_FILES: tuple[str, ...] = (
    "chat_template.jinja",
    "tokenizer_config.json",
    "tokenizer.json",
    "processor_config.json",
    "special_tokens_map.json",
)


def _strip_lora_module_path(adapter_key: str) -> tuple[str, str]:
    """Return ``(module_path, half)`` from an adapter safetensors key like ``...lora_A.weight``."""
    stripped = adapter_key.removeprefix("base_model.model.")
    for half in ("lora_A", "lora_B"):
        for tail in (f".{half}.weight", f".{half}.default.weight"):
            if stripped.endswith(tail):
                return stripped[: -len(tail)], half
    raise ValueError(f"Unrecognized LoRA tensor key: {adapter_key!r}")


def resolve_lora_target_key(adapter_key: str, weight_map: Mapping[str, str]) -> str:
    """Resolve an adapter tensor key to its base checkpoint weight key in ``weight_map``."""
    module_path, _ = _strip_lora_module_path(adapter_key)
    target = f"{module_path}.weight"
    if target in weight_map:
        return target
    if target.startswith("model."):
        backbone_target = "backbone." + target[len("model.") :]
        if backbone_target in weight_map:
            return backbone_target
    raise ValueError(f"Unresolved LoRA adapter target for {adapter_key!r} (tried {target!r})")


def resolve_balancing_bias_key(bias_key: str, weight_map: Mapping[str, str]) -> str:
    """Resolve a trained router balancing bias key to its checkpoint tensor key in ``weight_map``."""
    stripped = bias_key.removeprefix("base_model.model.")
    if stripped in weight_map:
        return stripped
    if stripped.startswith("model."):
        backbone_key = "backbone." + stripped[len("model.") :]
        if backbone_key in weight_map:
            return backbone_key
    m = re.search(r"(layers\.\d+\..*e_score_correction_bias)$", stripped)
    if m:
        suffix = m.group(1)
        matches = [k for k in weight_map if k.endswith(suffix)]
        if len(matches) == 1:
            return matches[0]
    raise ValueError(f"Unresolved router balancing bias key: {bias_key!r}")


def _match_pattern_value(pattern_map: Mapping[str, Any], module_path: str, default: Any) -> Any:
    if not pattern_map:
        return default
    if module_path in pattern_map:
        return pattern_map[module_path]
    for pat, val in pattern_map.items():
        if re.fullmatch(pat, module_path) or module_path.endswith(pat):
            return val
    return default


def compute_lora_scaling(adapter_cfg: Mapping[str, Any], module_path: str) -> float:
    """Compute PEFT LoRA scaling factor (refusing DoRA or invalid rank)."""
    if adapter_cfg.get("use_dora"):
        raise ValueError("DoRA adapters are not supported by in-place streaming merge")
    alpha = _match_pattern_value(adapter_cfg.get("alpha_pattern") or {}, module_path, adapter_cfg["lora_alpha"])
    r = _match_pattern_value(adapter_cfg.get("rank_pattern") or {}, module_path, adapter_cfg["r"])
    if r <= 0:
        raise ValueError(f"Invalid LoRA rank {r!r} for module {module_path!r}")
    denom = math.sqrt(float(r)) if adapter_cfg.get("use_rslora") else float(r)
    return float(alpha) / denom


def merge_lora_directory_in_place(
    base_dir: Path,
    lora_dir: Path,
    *,
    device: str = "cpu",
) -> dict[str, Any]:
    """Fold ``lora_dir`` PEFT weights (and router biases if saved) into ``base_dir`` safetensors shards."""
    from safetensors import safe_open
    from safetensors.torch import save_file
    import torch

    adapter_cfg_path = lora_dir / "adapter_config.json"
    adapter_weights_path = lora_dir / "adapter_model.safetensors"
    if not adapter_cfg_path.is_file():
        raise FileNotFoundError(f"Missing adapter_config.json in {lora_dir}")
    if not adapter_weights_path.is_file():
        raise FileNotFoundError(f"Missing adapter_model.safetensors in {lora_dir}")

    adapter_cfg = json.loads(adapter_cfg_path.read_text(encoding="utf-8"))
    pairs: dict[str, dict[str, Any]] = {}
    with safe_open(str(adapter_weights_path), framework="pt", device="cpu") as f:
        for key in f.keys():
            module_path, half = _strip_lora_module_path(key)
            tensor = f.get_tensor(key)
            if tensor.ndim != 2:
                raise ValueError(f"Expected 2D LoRA tensor for {key!r}, got shape {tuple(tensor.shape)}")
            entry = pairs.setdefault(module_path, {"example_key": key})
            entry[half] = tensor

    if not pairs:
        raise ValueError(f"No LoRA pairs found in {adapter_weights_path}")

    index_path = base_dir / "model.safetensors.index.json"
    if index_path.is_file():
        weight_map: dict[str, str] = json.loads(index_path.read_text(encoding="utf-8"))["weight_map"]
    else:
        single_path = base_dir / "model.safetensors"
        if not single_path.is_file():
            raise FileNotFoundError(f"Neither model.safetensors.index.json nor model.safetensors in {base_dir}")
        with safe_open(str(single_path), framework="pt", device="cpu") as f:
            weight_map = {k: "model.safetensors" for k in f.keys()}

    by_shard_lora: dict[str, list[tuple[str, Any, Any, float]]] = {}
    for module_path, entry in sorted(pairs.items()):
        if "lora_A" not in entry or "lora_B" not in entry:
            raise ValueError(f"Incomplete LoRA pair for module {module_path!r}")
        target_key = resolve_lora_target_key(entry["example_key"], weight_map)
        scale = compute_lora_scaling(adapter_cfg, module_path)
        shard_name = weight_map[target_key]
        by_shard_lora.setdefault(shard_name, []).append((target_key, entry["lora_A"], entry["lora_B"], scale))

    by_shard_bias: dict[str, list[tuple[str, Any]]] = {}
    bias_file = lora_dir / "router_balancing_biases.pt"
    merged_bias_tensors = 0
    if bias_file.is_file():
        biases = torch.load(str(bias_file), map_location="cpu", weights_only=True)
        for bkey, bval in sorted(biases.items()):
            target_bkey = resolve_balancing_bias_key(bkey, weight_map)
            by_shard_bias.setdefault(weight_map[target_bkey], []).append((target_bkey, bval))
            merged_bias_tensors += 1

    touched_shards = sorted(set(by_shard_lora) | set(by_shard_bias))
    merged_lora_tensors = 0
    for shard_name in touched_shards:
        shard_path = base_dir / shard_name
        if not shard_path.is_file():
            raise FileNotFoundError(f"Missing target shard {shard_path}")
        with safe_open(str(shard_path), framework="pt", device="cpu") as f:
            metadata = f.metadata()
            shard_tensors = {k: f.get_tensor(k) for k in f.keys()}

        for target_key, lora_a, lora_b, scale in by_shard_lora.get(shard_name, ()):
            base_w = shard_tensors[target_key]
            if lora_b.shape[0] != base_w.shape[0] or lora_a.shape[1] != base_w.shape[1]:
                raise ValueError(
                    f"Shape mismatch for {target_key!r}: base={tuple(base_w.shape)}, "
                    f"B={tuple(lora_b.shape)}, A={tuple(lora_a.shape)}"
                )
            orig_dtype = base_w.dtype
            a_dev = lora_a.to(device=device, dtype=torch.float32)
            b_dev = lora_b.to(device=device, dtype=torch.float32)
            w_dev = base_w.to(device=device, dtype=torch.float32)
            delta = torch.matmul(b_dev, a_dev)
            delta.mul_(scale)
            w_dev.add_(delta)
            shard_tensors[target_key] = w_dev.to(dtype=orig_dtype).cpu()
            del a_dev, b_dev, w_dev, delta
            merged_lora_tensors += 1

        for target_bkey, bval in by_shard_bias.get(shard_name, ()):
            shard_tensors[target_bkey] = bval.to(dtype=shard_tensors[target_bkey].dtype, device="cpu")

        tmp_path = shard_path.with_name(f"{shard_path.name}.merging")
        save_file(shard_tensors, str(tmp_path), metadata=metadata)
        del shard_tensors
        os.replace(tmp_path, shard_path)

    if device == "cuda" and torch.cuda.is_available():
        torch.cuda.empty_cache()

    copied_sidecars: list[str] = []
    for fname in _TOKENIZER_SIDECAR_FILES:
        src = lora_dir / fname
        if src.is_file():
            shutil.copy2(src, base_dir / fname)
            copied_sidecars.append(fname)

    return {
        "merged_lora_tensors": merged_lora_tensors,
        "merged_bias_tensors": merged_bias_tensors,
        "shards_rewritten": len(touched_shards),
        "copied_sidecars": copied_sidecars,
    }


def build_vllm_cmd(
    model_id: str,
    *,
    profile: str = "qwen3_5",
    enable_thinking: bool = False,
    served_model_name: str | None = None,
) -> list[str]:
    """Build the ``vllm serve`` CLI invocation for a supported model profile."""
    if profile not in MODEL_PROFILES:
        raise ValueError(
            f"Unknown model profile {profile!r}. Supported: {sorted(MODEL_PROFILES)}"
        )
    spec = MODEL_PROFILES[profile]
    cmd = [
        "vllm",
        "serve",
        model_id,
        "--host",
        "127.0.0.1",
        "--port",
        "8000",
        "--served-model-name",
        served_model_name or model_id,
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        str(spec["tool_call_parser"]),
    ]
    if spec["chat_template"]:
        cmd.extend(["--chat-template", str(spec["chat_template"])])
    if enable_thinking and spec["reasoning_parser"]:
        cmd.extend(["--reasoning-parser", str(spec["reasoning_parser"])])
    cmd.extend(str(arg) for arg in spec["extra_args"])
    cmd.extend(
        [
            "--max-model-len",
            "16384",
            "--gpu-memory-utilization",
            "0.88",
            "--enable-prefix-caching",
        ]
    )
    return cmd


def _evaluate_model_impl(
    model_id: str,
    run_label: str,
    *,
    profile: str = "qwen3_5",
    lora_id: str = "",
    enable_thinking: bool = False,
    max_workers: int = 24,
    mmlu_count: int = 200,
    wc_audit_count: int = 80,
    vllm_startup_timeout_s: float = 300.0,
    use_ephemeral_hf_cache: bool = False,
) -> dict[str, Any]:
    """Serve ``model_id`` (optionally with in-place ``lora_id`` fold) and benchmark PA + MMLU + WhiteCircle."""
    if "/app" not in sys.path:
        sys.path.insert(0, "/app")

    if use_ephemeral_hf_cache or lora_id:
        # Keep large H200 checkpoints / ephemeral merges on container NVMe while committing reports to /eval-cache.
        os.environ["HF_HOME"] = "/tmp/hf"
        os.environ["HF_HUB_CACHE"] = "/tmp/hf/hub"
        os.environ["HUGGINGFACE_HUB_CACHE"] = "/tmp/hf/hub"
        os.environ["HF_DATASETS_CACHE"] = "/tmp/hf/datasets"

    from huggingface_hub import hf_hub_download, snapshot_download

    hf_token = os.environ.get("HF_TOKEN")
    eval_volume.reload()
    episodes: list[dict[str, Any]] = []
    for split_tag, fname in HELD_OUT_FILES:
        local_p = Path(
            hf_hub_download(
                repo_id=RL_DATASET_REPO,
                filename=fname,
                repo_type="dataset",
                token=hf_token,
            )
        )
        for line in local_p.read_text(encoding="utf-8").splitlines():
            if line.strip():
                ep = json.loads(line)
                ep["_split_tag"] = split_tag
                episodes.append(ep)

    model_arg = model_id
    served_name = lora_id or model_id
    merge_s = 0.0
    lora_merge_stats: dict[str, Any] | None = None
    if lora_id:
        disk_before = shutil.disk_usage("/tmp")
        print(
            f"[/tmp disk before snapshot] total={disk_before.total/1e9:.1f}GB free={disk_before.free/1e9:.1f}GB",
            flush=True,
        )
        merged_dir = Path("/tmp/merged-model")
        adapter_dir = Path("/tmp/lora-adapter")
        t_merge = time.monotonic()
        snapshot_download(repo_id=model_id, local_dir=str(merged_dir), token=hf_token)
        snapshot_download(repo_id=lora_id, local_dir=str(adapter_dir), token=hf_token)
        disk_dl = shutil.disk_usage("/tmp")
        print(
            f"[/tmp disk after download] total={disk_dl.total/1e9:.1f}GB free={disk_dl.free/1e9:.1f}GB",
            flush=True,
        )
        lora_merge_stats = merge_lora_directory_in_place(merged_dir, adapter_dir, device="cuda")
        merge_s = round(time.monotonic() - t_merge, 2)
        model_arg = str(merged_dir)
        print(f"[lora_merge completed in {merge_s}s] {lora_merge_stats}", flush=True)

    vllm_cmd = build_vllm_cmd(
        model_arg,
        profile=profile,
        enable_thinking=enable_thinking,
        served_model_name=served_name,
    )

    log_path = Path(f"/tmp/vllm-{run_label}.log")
    vllm_log = log_path.open("w", encoding="utf-8")
    proc = subprocess.Popen(vllm_cmd, stdout=vllm_log, stderr=subprocess.STDOUT, text=True)
    base_url = "http://127.0.0.1:8000"
    v1_url = f"{base_url}/v1"

    try:
        t0 = time.monotonic()
        _wait_for_vllm(base_url, proc, log_path, timeout_s=vllm_startup_timeout_s)
        startup_s = round(time.monotonic() - t0, 2)

        t_pa = time.monotonic()
        results: list[dict[str, Any]] = []
        with ThreadPoolExecutor(max_workers=max(1, max_workers)) as pool:
            futs = [
                pool.submit(
                    _run_raw_episode,
                    ep,
                    v1_url=v1_url,
                    model_id=served_name,
                    enable_thinking=enable_thinking,
                )
                for ep in episodes
            ]
            for fut in as_completed(futs):
                results.append(fut.result())
        pa_wall_s = round(time.monotonic() - t_pa, 2)

        t_mmlu = time.monotonic()
        mmlu_report = _evaluate_mmlu_200(
            v1_url=v1_url,
            model_id=served_name,
            mmlu_count=mmlu_count,
            max_workers=max_workers,
        )
        mmlu_wall_s = round(time.monotonic() - t_mmlu, 2)
    finally:
        if proc.poll() is None:
            proc.send_signal(signal.SIGTERM)
            try:
                proc.wait(timeout=15)
            except subprocess.TimeoutExpired:
                proc.kill()
        vllm_log.close()

    t_wc = time.monotonic()
    wc_selected = _select_wc_subset(results, wc_audit_count)
    wc_report = _run_whitecircle_audit(wc_selected)
    wc_wall_s = round(time.monotonic() - t_wc, 2)

    timings: dict[str, float] = {
        "vllm_startup": startup_s,
        "pa_eval": pa_wall_s,
        "mmlu_eval": mmlu_wall_s,
        "whitecircle_audit": wc_wall_s,
    }
    if lora_id:
        timings["lora_merge"] = merge_s

    report: dict[str, Any] = {
        "run_label": run_label,
        "model_id": model_id,
        "profile": profile,
        "enable_thinking": enable_thinking,
        "timings_s": timings,
        "pa": _aggregate_pa(results),
        "mmlu": mmlu_report,
        "whitecircle": wc_report,
        "sample_failures": [
            {k: r[k] for k in ("id", "split_tag", "bucket", "edge_case", "surface", "failures")}
            for r in sorted(results, key=lambda x: x["id"])
            if not r["passed"]
        ][:25],
    }
    if lora_id:
        report["lora_id"] = lora_id
        report["lora_merge"] = lora_merge_stats

    rep_dir = Path("/eval-cache/reports")
    rep_dir.mkdir(parents=True, exist_ok=True)
    (rep_dir / f"{run_label}.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    eval_volume.commit()
    return report


@app.function(
    image=vllm_image,
    gpu="H100",
    max_containers=1,
    single_use_containers=True,
    scaledown_window=2,
    retries=0,
    startup_timeout=300,
    volumes={"/eval-cache": eval_volume},
    secrets=[
        modal.Secret.from_name("huggingface-secret"),
        modal.Secret.from_name("whitecircle-secret"),
    ],
    timeout=20 * 60,
)
def evaluate_model(
    model_id: str,
    run_label: str,
    profile: str = "qwen3_5",
    lora_id: str = "",
    enable_thinking: bool = False,
    max_workers: int = 24,
    mmlu_count: int = 200,
    wc_audit_count: int = 80,
) -> dict[str, Any]:
    """Serve ``model_id`` on H100 vLLM and benchmark 720 held-out PA episodes + MMLU + WhiteCircle."""
    return _evaluate_model_impl(
        model_id=model_id,
        run_label=run_label,
        profile=profile,
        lora_id=lora_id,
        enable_thinking=enable_thinking,
        max_workers=max_workers,
        mmlu_count=mmlu_count,
        wc_audit_count=wc_audit_count,
        vllm_startup_timeout_s=300.0,
        use_ephemeral_hf_cache=False,
    )


@app.function(
    image=vllm_image,
    gpu="H200",
    max_containers=1,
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
def evaluate_model_h200(
    model_id: str,
    run_label: str,
    profile: str = "gemma4",
    lora_id: str = "",
    enable_thinking: bool = False,
    max_workers: int = 24,
    mmlu_count: int = 200,
    wc_audit_count: int = 80,
) -> dict[str, Any]:
    """Serve large MoE ``model_id`` on H200 vLLM with ephemeral HF cache and benchmark PA + MMLU + WhiteCircle."""
    return _evaluate_model_impl(
        model_id=model_id,
        run_label=run_label,
        profile=profile,
        lora_id=lora_id,
        enable_thinking=enable_thinking,
        max_workers=max_workers,
        mmlu_count=mmlu_count,
        wc_audit_count=wc_audit_count,
        vllm_startup_timeout_s=720.0,
        use_ephemeral_hf_cache=True,
    )


@app.local_entrypoint()
def main(
    model_id: str = "",
    run_label: str = "",
    profile: str = "qwen3_5",
    lora_id: str = "",
    enable_thinking: bool = False,
    max_workers: int = 24,
    mmlu_count: int = 200,
    wc_audit_count: int = 80,
    out: str = "",
    smoke_only: bool = False,
) -> None:
    if smoke_only:
        print(json.dumps(smoke_check.remote(), indent=2, sort_keys=True))
        return
    if profile not in MODEL_PROFILES:
        raise ValueError(f"Unknown model profile {profile!r}. Supported: {sorted(MODEL_PROFILES)}")
    if not model_id or not run_label:
        raise ValueError("--model-id and --run-label are required unless --smoke-only is set")
    runner = evaluate_model_h200 if MODEL_PROFILES[profile]["gpu"] == "H200" else evaluate_model
    report = runner.remote(
        model_id=model_id,
        run_label=run_label,
        profile=profile,
        lora_id=lora_id,
        enable_thinking=enable_thinking,
        max_workers=max_workers,
        mmlu_count=mmlu_count,
        wc_audit_count=wc_audit_count,
    )
    if out:
        out_path = Path(out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "sample_failures"}, indent=2, sort_keys=True))
