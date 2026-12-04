#!/usr/bin/env python3
"""Build, mix, validate, decontaminate, and assemble multi-teacher SFT and RL datasets."""

import argparse
from collections import Counter
from concurrent.futures import ThreadPoolExecutor, as_completed
import json
from pathlib import Path
import random
import re
import sys
import time
from typing import Any

from competition.personal_assistant.collect_sft import (
    DEFAULT_BASETEN_BASE_URL,
    _RequestPacer,
    _accumulate_usage,
    _coerce_message_content,
    _post_chat_completions,
    resolve_api_key,
    strip_think_blocks,
    _STRAY_THINK_RE,
)
from competition.personal_assistant.decontamination import _normalize_text, check_decontamination
from competition.personal_assistant.external_evals import check_ifeval_instruction
from competition.personal_assistant.grader import _PLACEHOLDER_RE, _TOOL_MARKUP_RE
from competition.personal_assistant.schemas import CHAT_SYSTEM_PROMPT, CHAT_TOOLS, COMPOSER_SYSTEM_PROMPT
from competition.personal_assistant.world_gen import generate_episodes
from competition.personal_assistant.world_gen_v2 import build_expanded_general_replay_specs, generate_v2_episodes

GENERAL_SYSTEM_PROMPT = (
    "You are a helpful, accurate, and concise assistant. "
    "Answer directly, follow explicit formatting constraints, ground answers in any provided references, "
    "and state clearly when information is not specified."
)

FIRECRAWL_TASK_KINDS: tuple[str, ...] = (
    "factual_citation",
    "structured_extraction",
    "concise_summary",
    "applied_scenario",
    "unsupported_refusal",
)

UNIFORM_SFT_KEYS: tuple[str, ...] = (
    "id",
    "source_kind",
    "bucket",
    "edge_case",
    "surface",
    "register",
    "teacher_model",
    "messages",
    "tools",
)


def _extract_json_object(text: str) -> dict[str, Any]:
    stripped = text.strip()
    if stripped.startswith("```"):
        stripped = re.sub(r"^```[a-zA-Z0-9_-]*\s*", "", stripped)
        stripped = re.sub(r"\s*```$", "", stripped).strip()
    start = stripped.find("{")
    end = stripped.rfind("}")
    if start == -1 or end <= start:
        raise ValueError("No JSON object found in model output")
    obj = json.loads(stripped[start : end + 1])
    if not isinstance(obj, dict):
        raise ValueError(f"Expected JSON object, got {type(obj).__name__}")
    return obj


def _text_hygiene_errors(text: str, *, allow_tools: bool = False) -> list[str]:
    errs: list[str] = []
    if not text or not text.strip():
        errs.append("empty_text")
        return errs
    if _STRAY_THINK_RE.search(text):
        errs.append("leaked_think_tag")
    if _PLACEHOLDER_RE.search(text):
        errs.append("unresolved_placeholder")
    if not allow_tools and _TOOL_MARKUP_RE.search(text):
        errs.append("leaked_tool_markup")
    return errs


def _count_tool_calls(messages: list[dict[str, Any]]) -> int:
    return sum(len(m.get("tool_calls") or []) for m in messages if m.get("role") == "assistant")


def _validate_sft_row(row: dict[str, Any]) -> list[str]:
    """Strictly validate structure, tool JSON, think-stripping, and hygiene of one SFT row."""
    errors: list[str] = []
    for k in ("id", "source_kind", "bucket", "edge_case", "surface", "teacher_model", "messages", "tools"):
        if k not in row:
            errors.append(f"missing_key:{k}")
    msgs = row.get("messages")
    if not isinstance(msgs, list) or len(msgs) < 3:
        errors.append("invalid_messages_list")
        return errors

    tools_raw = row.get("tools")
    if not isinstance(tools_raw, str):
        errors.append("tools_must_be_json_string")
    else:
        try:
            parsed_tools = json.loads(tools_raw)
            if not isinstance(parsed_tools, list):
                errors.append("tools_must_decode_to_list")
        except json.JSONDecodeError:
            errors.append("tools_invalid_json")

    has_user = False
    has_assistant = False
    for m in msgs:
        if not isinstance(m, dict) or not m.get("role"):
            errors.append("invalid_message_dict")
            continue
        role = m["role"]
        content = m.get("content")
        if content is None or not isinstance(content, str):
            errors.append(f"non_string_content:{role}")
            content = ""
        if role == "user":
            has_user = True
        elif role == "assistant":
            has_assistant = True
            tcs = m.get("tool_calls") or []
            if _STRAY_THINK_RE.search(content) or _TOOL_MARKUP_RE.search(content):
                errors.append("leaked_markup_in_assistant")
            if tcs:
                if content != "":
                    errors.append("non_empty_tool_preamble")
                for tc in tcs:
                    fn = tc.get("function") if isinstance(tc, dict) else None
                    args = fn.get("arguments") if isinstance(fn, dict) else None
                    if not isinstance(args, str):
                        errors.append("tool_args_not_string")
                    else:
                        try:
                            dec = json.loads(args)
                            if not isinstance(dec, dict):
                                errors.append("tool_args_not_json_object")
                        except json.JSONDecodeError:
                            errors.append("tool_args_invalid_json")
                        if _STRAY_THINK_RE.search(args) or _PLACEHOLDER_RE.search(args):
                            errors.append("hygiene_leak_in_tool_args")
            else:
                if row.get("surface") == "chat" and not content.strip():
                    errors.append("empty_final_assistant")
                if _PLACEHOLDER_RE.search(content):
                    errors.append("unresolved_placeholder_in_assistant")
                if content.count("```") % 2 != 0:
                    errors.append("unclosed_code_fence")

    if not has_user or not has_assistant:
        errors.append("missing_user_or_assistant")
    return errors


def _make_uniform_row(
    *,
    row_id: str,
    source_kind: str,
    bucket: str,
    edge_case: str,
    surface: str,
    register: str,
    teacher_model: str,
    messages: list[dict[str, Any]],
    tools: str,
) -> dict[str, Any]:
    return {
        "id": row_id,
        "source_kind": source_kind,
        "bucket": bucket,
        "edge_case": edge_case,
        "surface": surface,
        "register": register,
        "teacher_model": teacher_model,
        "messages": messages,
        "tools": tools,
    }


def generate_firecrawl_qa_item(
    doc: dict[str, Any],
    *,
    task_kind: str,
    pair_idx: int,
    base_url: str,
    api_key: str,
    model: str,
    temperature: float = 0.2,
    max_tokens: int = 1200,
    pacer: _RequestPacer | None = None,
    client_fn: Any = None,
) -> dict[str, Any]:
    """Generate one grounded Firecrawl Q&A SFT row for ``doc`` and ``task_kind``."""
    doc_id = str(doc.get("id", f"fc_{pair_idx}"))
    title = str(doc.get("title") or "Reference")
    source_url = str(doc.get("source_url") or "")
    topic = str(doc.get("topic") or "")
    excerpt = str(doc.get("excerpt") or "")

    task_instructions = {
        "factual_citation": (
            "Write ONE concrete technical question whose answer is directly supported by the excerpt, "
            "and write a concise, accurate answer citing the exact Source URL."
        ),
        "structured_extraction": (
            "Write ONE clear prompt asking to extract key rules, fields, categories, or syntax details from the "
            "reference text into clean bullet points or compact JSON, then provide the exact grounded extraction."
        ),
        "concise_summary": (
            "Write ONE clear prompt asking to summarize the core specification or guidance from the reference text "
            "in at most 4 crisp bullets including the Source URL, then provide that concise summary."
        ),
        "applied_scenario": (
            "Write ONE practical engineering/assistant scenario question whose answer applies a rule in the excerpt, "
            "and write an accurate grounded answer citing the Source URL."
        ),
        "unsupported_refusal": (
            "Write ONE plausible question asking for a specific metric, proprietary vendor pricing, SLA guarantee, "
            "or future 2029 figure that is NOT stated in the excerpt, and write an assistant reply that honestly states "
            "the provided reference does not specify that detail while briefly noting what the source does cover."
        ),
    }[task_kind]

    prompt_to_teacher = (
        "You are creating one high-quality supervised fine-tuning example grounded STRICTLY in a web reference snippet.\n"
        f"Task type: {task_kind}\n"
        f"Title: {title}\n"
        f"Source URL: {source_url}\n"
        f"Topic: {topic}\n\n"
        f"Reference Excerpt:\n\"\"\"\n{excerpt}\n\"\"\"\n\n"
        f"Instruction: {task_instructions}\n\n"
        "Strict rules:\n"
        "- Never invent numbers, clauses, or URLs absent from the excerpt.\n"
        "- Never output bracketed placeholders like [Name] or [Insert ...].\n"
        "- Return ONLY a single valid JSON object with keys \"user_question\" and \"assistant_answer\"."
    )

    usage = {"prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": 0, "reasoning_tokens": 0}
    row_id = f"{doc_id}__{task_kind}"
    try:
        payload = {
            "model": model,
            "messages": [{"role": "user", "content": prompt_to_teacher}],
            "temperature": temperature,
            "max_tokens": max_tokens,
        }
        resp = (
            client_fn(payload)
            if client_fn is not None
            else _post_chat_completions(base_url=base_url, api_key=api_key, payload=payload, pacer=pacer)
        )
        _accumulate_usage(usage, resp.get("usage"))
        raw = _coerce_message_content(resp["choices"][0]["message"].get("content"))
        cleaned = strip_think_blocks(raw)
        if _STRAY_THINK_RE.search(cleaned):
            return {"accepted": False, "id": row_id, "failures": ["unclosed_think_tag"], "usage": usage}
        obj = _extract_json_object(cleaned)
        uq = strip_think_blocks(str(obj.get("user_question") or ""))
        aa = strip_think_blocks(str(obj.get("assistant_answer") or ""))
    except Exception as exc:
        return {"accepted": False, "id": row_id, "failures": [f"generation_error: {exc}"], "usage": usage}

    errs = _text_hygiene_errors(uq) + _text_hygiene_errors(aa)
    if errs:
        return {"accepted": False, "id": row_id, "failures": errs, "usage": usage}

    if task_kind in ("factual_citation", "structured_extraction", "concise_summary", "unsupported_refusal"):
        user_msg = f"<reference title=\"{title}\" url=\"{source_url}\">\n{excerpt}\n</reference>\n\n{uq}"
    else:
        user_msg = f"Based on {title} ({source_url}): {uq}"

    with_tools = pair_idx % 2 == 0
    sys_prompt = CHAT_SYSTEM_PROMPT if with_tools else GENERAL_SYSTEM_PROMPT
    tools_str = json.dumps(CHAT_TOOLS, ensure_ascii=False) if with_tools else "[]"

    row = _make_uniform_row(
        row_id=row_id,
        source_kind="firecrawl_grounded",
        bucket="firecrawl-reference",
        edge_case=task_kind,
        surface="chat",
        register="natural",
        teacher_model=model,
        messages=[
            {"role": "system", "content": sys_prompt},
            {"role": "user", "content": user_msg},
            {"role": "assistant", "content": aa},
        ],
        tools=tools_str,
    )
    row_errs = _validate_sft_row(row)
    if row_errs:
        return {"accepted": False, "id": row_id, "failures": row_errs, "usage": usage}
    return {"accepted": True, "row": row, "usage": usage}


def build_general_replay_specs() -> list[dict[str, Any]]:
    """Build deterministic bank of 200 original non-benchmark general-capability specs (40 x 5)."""
    specs: list[dict[str, Any]] = []

    # 1) 40 math & quantitative logic specs
    for i in range(40):
        mode = i % 4
        if mode == 0:
            rate = 120 + (i % 7) * 15
            pct = 12 + (i % 5) * 4
            months = 4 + (i % 4) * 2
            prompt = (
                f"A cloud cluster consumes ${rate}/hour across 3 worker nodes before a {pct}% reserved-capacity discount. "
                f"Compute the hourly cost per node and total cost for a {months}-day ({months * 24}-hour) run. "
                "Show brief intermediate steps and round currency to cents."
            )
        elif mode == 1:
            base = 420 + i * 17
            up_pct = 15 + (i % 4) * 5
            down_pct = 10 + (i % 3) * 5
            prompt = (
                f"An API starts at {base} requests per second, scales up by {up_pct}%, then drops by {down_pct}%. "
                "Does it end above or below its starting throughput, and by what exact value and percentage? Show brief math."
            )
        elif mode == 2:
            a_mins = 18 + (i % 6) * 4
            b_mins = 24 + (i % 5) * 6
            prompt = (
                f"Pipeline A finishes a job every {a_mins} minutes and Pipeline B finishes every {b_mins} minutes. "
                "If both start at 08:00 UTC, when do they next finish together, and how many jobs has each completed by then?"
            )
        else:
            p_alice = 2 + (i % 3)
            items = 35 + i * 2
            cap = 4 + (i % 4)
            prompt = (
                f"A batch dispatcher packs {items} tasks into shards of at most {cap} tasks each, keeping each shard at least "
                f"{p_alice} tasks. What are the minimum and maximum number of shards possible? Explain in 2-3 sentences."
            )
        specs.append({"id": f"replay-math-{i:03d}", "domain": "math_logic", "turns": [prompt]})

    # 2) 40 coding / Python / SQL / regex / JSON Schema specs
    coding_templates = [
        ("Write a Python function `dedupe_preserve_order(items)` that removes duplicate unhashable dicts by a callable `key` while keeping first-seen order. Include type hints and one concise usage example.", "python"),
        ("Write a PostgreSQL query finding the top 3 departments by average 30-day response latency, excluding departments with fewer than 5 tickets.", "sql"),
        ("Write a Python `re` pattern (with verbose explanation) matching ISO-8601 timestamps with numeric offsets (`±HH:MM`) or `Z`, rejecting bare dates.", "regex"),
        ("Write a compact JSON Schema (Draft 2020-12) for a webhook config object requiring HTTPS `url`, integer `timeout_ms` in [100, 30000], and enum `retries` default behavior explained briefly.", "json_schema"),
        ("Given a Python function that mutates a default mutable list arg `def add_item(x, acc=[]):`, explain the bug in 2 sentences and show the corrected version.", "python_bug"),
        ("Write a Python function using `zoneinfo.ZoneInfo` that converts a naive local `(date_str, time_str, tz_name)` into a UTC ISO-8601 string and handles ambiguous/DST times cleanly.", "timezone"),
        ("Write a SQL window-function query to return each customer's most recent non-cancelled order alongside the previous order timestamp.", "sql_window"),
        ("Compare Python `asyncio.Semaphore` vs `concurrent.futures.ThreadPoolExecutor` rate-limiting for I/O-bound HTTP calls, with a 10-line thread-safe token-bucket or pacer snippet.", "concurrency"),
    ]
    for i in range(40):
        base_prompt, tag = coding_templates[i % len(coding_templates)]
        variant = f"Variant #{i // len(coding_templates) + 1} ({tag}): {base_prompt}"
        if i % len(coding_templates) == 0:
            variant = f"Write a Python function `chunk_by_weight(items, max_weight, weight_fn)` partitioning a sequence into contiguous slices whose total weight stays <= `max_weight` (target constraint #{i}). Include type hints."
        specs.append({"id": f"replay-code-{i:03d}", "domain": "coding_data", "turns": [variant]})

    # 3) 40 concise technical explanations & comparison tables
    tech_topics = [
        "HTTP/2 multiplexing vs HTTP/3 QUIC head-of-line blocking",
        "B-tree vs LSM-tree storage engine write/read trade-offs",
        "Optimistic concurrency control vs pessimistic row locking",
        "OAuth 2.0 Authorization Code flow with PKCE vs Implicit flow",
        "Consistent hashing with virtual nodes for cache sharding",
        "BF16 vs FP16 vs FP8 dynamic range and gradient scaling",
        "FlashAttention IO-aware tiling vs standard quadratic attention",
        "LoRA rank/alpha scaling vs full-parameter fine-tuning memory",
        "KL divergence penalty vs clip-ratio objective in GRPO/PPO",
        "Vector clock causality vs hybrid logical clocks (HLC)",
        "Write-ahead logging (WAL) and fsync durability guarantees",
        "Zero-copy mmap model shard loading vs buffered read",
        "Exponential backoff with full jitter under thundering herds",
        "DMARC policy alignment (SPF vs DKIM) in email delivery",
        "RFC 5545 RRULE UNTIL vs COUNT recurrence boundaries",
        "POSIX file permissions, sticky bits, and umask calculation",
        "Content-addressable storage (CAS) cache keys and build determinism",
        "Tail-based vs head-based distributed tracing sampling",
        "JSONL streaming append vs atomic rename for crash recovery",
        "Token bucket vs leaky bucket rate limiting semantics",
    ]
    for i in range(40):
        topic = tech_topics[i % len(tech_topics)]
        fmt = "a compact 3-column Markdown comparison table plus 2 takeaways" if i % 2 == 0 else "4 crisp bullet points explaining when to choose each option"
        prompt = f"Explain {topic} using {fmt}. Keep the explanation clear and under 180 words."
        specs.append({"id": f"replay-tech-{i:03d}", "domain": "tech_explain", "turns": [prompt]})

    # 4) 40 strict instruction-following (20 JSON-validated + 20 line/bullet-validated)
    strict_domains = [
        ("deployment checklist", ("preflight", "rollout", "verification")),
        ("incident triage", ("severity", "mitigation", "follow_up")),
        ("dataset audit", ("dedup", "hygiene", "split_isolation")),
        ("backup policy", ("cadence", "retention", "restore_test")),
        ("cache invalidation", ("key_scheme", "ttl", "stale_guard")),
    ]
    for i in range(40):
        subj, fields = strict_domains[i % len(strict_domains)]
        if i % 2 == 0:
            keys_str = ", ".join(f'"{k}"' for k in fields)
            prompt = (
                f"Output ONLY a single valid JSON object (no markdown fences, no commentary before or after) "
                f"describing a concise {subj} #{i + 1} with exact string/array keys {keys_str}."
            )
            specs.append({"id": f"replay-strict-{i:03d}", "domain": "strict_format", "turns": [prompt], "validator": "json"})
        else:
            prompt = (
                f"Write a {subj} note #{i + 1} formatted as EXACTLY 4 numbered lines (`1.` through `4.`), "
                "each a single sentence under 16 words, with no intro or outro text."
            )
            specs.append({"id": f"replay-strict-{i:03d}", "domain": "strict_format", "turns": [prompt], "validator": "four_numbered"})

    # 5) 40 two-turn follow-up conversations
    two_turn_topics = [
        (
            "Outline the key risks when migrating an offline SQLite store to a synced multi-device architecture.",
            "Now condense those risks into a 3-row Markdown table with columns Risk, Detection, and Mitigation.",
        ),
        (
            "Draft a polite 4-sentence status update explaining that an integration test suite uncovered a timezone boundary bug before release.",
            "Rewrite that same update in a more executive 2-sentence version mentioning the concrete fix verification.",
        ),
        (
            "Explain 3 practical ways to reduce tail latency on an LLM inference endpoint during burst traffic.",
            "Turn point #2 and point #3 into a 2-bullet action checklist with target metrics.",
        ),
        (
            "List 4 common causes of schema drift in Parquet training datasets.",
            "Write a short Python snippet checking two dicts for missing or mismatched field types cleanly.",
        ),
    ]
    for i in range(40):
        t1, t2 = two_turn_topics[i % len(two_turn_topics)]
        specs.append(
            {
                "id": f"replay-2turn-{i:03d}",
                "domain": "two_turn_followup",
                "turns": [f"[Scenario {i + 1}] {t1}", t2],
            }
        )

    assert len(specs) == 200, f"Expected 200 replay specs, got {len(specs)}"
    return specs


def _validate_general_replay_answer(
    text: str,
    validator: str | None,
    ifeval_checks: list[tuple[str, dict[str, Any]]] | None = None,
) -> list[str]:
    errs = _text_hygiene_errors(text)
    if errs:
        return errs
    if validator == "json":
        try:
            parsed = json.loads(text.strip())
            if not isinstance(parsed, dict):
                return ["json_not_object"]
        except json.JSONDecodeError:
            return ["invalid_json_only_output"]
    elif validator == "four_numbered":
        lines = [l.strip() for l in text.strip().splitlines() if l.strip()]
        if len(lines) != 4 or not all(re.match(rf"^{n}\.", lines[n - 1]) for n in range(1, 5)):
            return ["expected_exactly_4_numbered_lines"]
    elif validator == "ifeval" and ifeval_checks:
        for iid, kw in ifeval_checks:
            if not check_ifeval_instruction(text, iid, kw):
                return [f"failed_ifeval_check:{iid}"]
    return []


def run_general_replay_item(
    spec: dict[str, Any],
    *,
    base_url: str,
    api_key: str,
    model: str,
    temperature: float = 0.2,
    max_tokens: int = 1024,
    pacer: _RequestPacer | None = None,
    client_fn: Any = None,
) -> dict[str, Any]:
    """Execute a 1-turn or 2-turn general-replay conversation against a teacher model."""
    messages: list[dict[str, Any]] = [{"role": "system", "content": GENERAL_SYSTEM_PROMPT}]
    usage = {"prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": 0, "reasoning_tokens": 0}
    turns = list(spec["turns"])
    validator = spec.get("validator")

    try:
        for t_idx, user_turn in enumerate(turns):
            messages.append({"role": "user", "content": user_turn})
            payload = {
                "model": model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
            resp = (
                client_fn(payload)
                if client_fn is not None
                else _post_chat_completions(base_url=base_url, api_key=api_key, payload=payload, pacer=pacer)
            )
            _accumulate_usage(usage, resp.get("usage"))
            choice0 = (resp.get("choices") or [{}])[0]
            if choice0.get("finish_reason") == "length":
                return {"accepted": False, "id": spec["id"], "failures": ["truncated_length"], "usage": usage}
            raw = _coerce_message_content(choice0["message"].get("content"))
            cleaned = strip_think_blocks(raw)
            if _STRAY_THINK_RE.search(cleaned):
                return {"accepted": False, "id": spec["id"], "failures": ["unclosed_think_tag"], "usage": usage}
            active_val = validator if t_idx == len(turns) - 1 else None
            active_ifc = spec.get("ifeval_checks") if t_idx == len(turns) - 1 else None
            errs = _validate_general_replay_answer(cleaned, active_val, active_ifc)
            if errs:
                return {"accepted": False, "id": spec["id"], "failures": errs, "usage": usage}
            messages.append({"role": "assistant", "content": cleaned})
    except Exception as exc:
        return {"accepted": False, "id": spec["id"], "failures": [f"completion_error: {exc}"], "usage": usage}

    row = _make_uniform_row(
        row_id=spec["id"],
        source_kind="general_replay",
        bucket=spec["domain"],
        edge_case=spec["domain"],
        surface="chat",
        register="natural",
        teacher_model=model,
        messages=messages,
        tools="[]",
    )
    row_errs = _validate_sft_row(row)
    if row_errs:
        return {"accepted": False, "id": spec["id"], "failures": row_errs, "usage": usage}
    return {"accepted": True, "row": row, "usage": usage}


def _read_jsonl(path: Path) -> list[dict[str, Any]]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def _write_jsonl(path: Path, rows: list[dict[str, Any]]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as handle:
        for r in rows:
            handle.write(json.dumps(r, ensure_ascii=False) + "\n")


def _first_user_prompt(row: dict[str, Any]) -> str:
    for m in row.get("messages") or []:
        if m.get("role") == "user":
            return str(m.get("content") or "")
    return ""


def _all_user_prompts_joined(row: dict[str, Any]) -> str:
    return " || ".join(str(m.get("content") or "") for m in (row.get("messages") or []) if m.get("role") == "user")


def _final_answer_signature(row: dict[str, Any]) -> str:
    """Short normalized signature of the final assistant answer or terminal tool call."""
    for m in reversed(row.get("messages") or []):
        if m.get("role") != "assistant":
            continue
        tcs = m.get("tool_calls") or []
        if tcs:
            last_tc = tcs[-1]
            fn = last_tc.get("function") or {}
            sig = f"{fn.get('name', '')} {fn.get('arguments', '')}"
            return _normalize_text(sig)[:160]
        content = str(m.get("content") or "")
        if content.strip():
            return _normalize_text(content)[:160]
    return ""


def _read_completed_ids(paths: list[Path]) -> set[str]:
    done: set[str] = set()
    for p in paths:
        if not p.exists():
            continue
        for row in _read_jsonl(p):
            if row.get("id"):
                done.add(str(row["id"]))
    return done


def _stream_collect_items(
    *,
    items: list[Any],
    worker_fn: Any,
    acc_path: Path,
    rej_path: Path,
    resume: bool,
    concurrency: int,
    progress_every: int,
    label: str,
) -> dict[str, Any]:
    acc_path.parent.mkdir(parents=True, exist_ok=True)
    mode = "a" if resume else "w"
    usage_totals = {"prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": 0, "reasoning_tokens": 0}
    total = 0
    accepted = 0
    t0 = time.monotonic()

    with acc_path.open(mode, encoding="utf-8") as fa, rej_path.open(mode, encoding="utf-8") as fr:
        if items:
            with ThreadPoolExecutor(max_workers=max(1, concurrency)) as pool:
                futs = [pool.submit(worker_fn, item) for item in items]
                for fut in as_completed(futs):
                    res = fut.result()
                    total += 1
                    ep_u = res.get("usage") or {}
                    for uk in usage_totals:
                        usage_totals[uk] += int(ep_u.get(uk, 0) or 0)
                    if res.get("accepted"):
                        accepted += 1
                        fa.write(json.dumps(res["row"], ensure_ascii=False) + "\n")
                        fa.flush()
                    else:
                        fr.write(
                            json.dumps(
                                {"id": res.get("id"), "failures": res.get("failures", [])},
                                ensure_ascii=False,
                            )
                            + "\n"
                        )
                        fr.flush()
                    if progress_every > 0 and (total % progress_every == 0 or total == len(items)):
                        sys.stderr.write(
                            f"[{label}] {total}/{len(items)} done ({accepted} accepted, {time.monotonic() - t0:.1f}s)\n"
                        )
                        sys.stderr.flush()

    return {
        "label": label,
        "attempted": total,
        "accepted": accepted,
        "rejected": total - accepted,
        "wall_seconds": round(time.monotonic() - t0, 2),
        "usage": usage_totals,
    }


def assemble_dataset(
    *,
    pa_shards: list[Path],
    firecrawl_qa_paths: list[Path],
    general_replay_paths: list[Path],
    out_dir: Path,
    seed: int = 20261202,
    val_ratio: float = 0.05,
    max_chat_calls: int = 7,
    max_composer_calls: int = 5,
    rl_train_chat_count: int = 1800,
    rl_train_composer_count: int = 600,
    rl_v2_count: int = 0,
    eval_chat_count: int = 180,
    eval_composer_count: int = 60,
    fresh_chat_count: int = 120,
    fresh_composer_count: int = 40,
    extra_eval_paths: list[Path] | None = None,
) -> dict[str, Any]:
    """Assemble, deduplicate, bloat-filter, validate, split, generate RL/eval splits, and decontaminate."""
    out_dir.mkdir(parents=True, exist_ok=True)
    sft_dir = out_dir / "sft"
    rl_dir = out_dir / "rl"
    sft_dir.mkdir(parents=True, exist_ok=True)
    rl_dir.mkdir(parents=True, exist_ok=True)

    stats: dict[str, Any] = {
        "pa_shards_loaded": [],
        "filtered_invalid": 0,
        "filtered_tool_bloat": 0,
        "dedup_dropped": 0,
        "shard_usage_totals": {"prompt_tokens": 0, "completion_tokens": 0, "cached_tokens": 0, "reasoning_tokens": 0},
    }

    best_by_prompt: dict[tuple[str, str], tuple[int, int, dict[str, Any]]] = {}
    seq_order = 0

    for shard_dir in pa_shards:
        acc_file = shard_dir / "sft-accepted.jsonl" if shard_dir.is_dir() else shard_dir
        sum_file = (shard_dir / "summary.json") if shard_dir.is_dir() else None
        shard_seed = shard_dir.stem
        shard_usage: dict[str, int] = {}
        if sum_file and sum_file.exists():
            sdata = json.loads(sum_file.read_text(encoding="utf-8"))
            if sdata.get("seed") is not None:
                shard_seed = str(sdata["seed"])
            shard_usage = sdata.get("usage") or {}
            for uk in stats["shard_usage_totals"]:
                stats["shard_usage_totals"][uk] += int(shard_usage.get(uk, 0) or 0)

        raw_rows = _read_jsonl(acc_file)
        kept_shard = 0
        for r in raw_rows:
            norm_row = _make_uniform_row(
                row_id=f"s{shard_seed}-{r['id']}",
                source_kind="pa_trajectory",
                bucket=str(r.get("bucket", "unknown")),
                edge_case=str(r.get("edge_case", "unknown")),
                surface=str(r.get("surface", "chat")),
                register=str(r.get("register", "natural")),
                teacher_model=str(r.get("teacher_model", "unknown")),
                messages=r.get("messages", []),
                tools=str(r.get("tools", "[]")),
            )
            errs = _validate_sft_row(norm_row)
            if errs:
                stats["filtered_invalid"] += 1
                continue
            n_calls = _count_tool_calls(norm_row["messages"])
            cap = max_composer_calls if norm_row["surface"] == "mail-composer" else max_chat_calls
            if n_calls > cap:
                stats["filtered_tool_bloat"] += 1
                continue
            prompt_key = _normalize_text(_all_user_prompts_joined(norm_row))
            if not prompt_key:
                stats["filtered_invalid"] += 1
                continue
            dedup_key = (prompt_key, _final_answer_signature(norm_row))
            existing = best_by_prompt.get(dedup_key)
            if existing is None:
                best_by_prompt[dedup_key] = (n_calls, seq_order, norm_row)
                kept_shard += 1
            else:
                stats["dedup_dropped"] += 1
                if n_calls < existing[0]:
                    best_by_prompt[dedup_key] = (n_calls, existing[1], norm_row)
            seq_order += 1

        stats["pa_shards_loaded"].append(
            {
                "path": str(acc_file),
                "seed": shard_seed,
                "raw_accepted": len(raw_rows),
                "kept_before_dedup_override": kept_shard,
                "usage": shard_usage,
            }
        )

    pa_rows = [item[2] for item in sorted(best_by_prompt.values(), key=lambda x: x[1])]

    extra_rows: list[dict[str, Any]] = []
    seen_extra_prompts: set[str] = set()
    for label_kind, paths in (("firecrawl_grounded", firecrawl_qa_paths), ("general_replay", general_replay_paths)):
        for p in paths:
            for r in _read_jsonl(p):
                norm_row = _make_uniform_row(
                    row_id=str(r["id"]),
                    source_kind=str(r.get("source_kind", label_kind)),
                    bucket=str(r.get("bucket", label_kind)),
                    edge_case=str(r.get("edge_case", label_kind)),
                    surface=str(r.get("surface", "chat")),
                    register=str(r.get("register", "natural")),
                    teacher_model=str(r.get("teacher_model", "unknown")),
                    messages=r.get("messages", []),
                    tools=str(r.get("tools", "[]")),
                )
                errs = _validate_sft_row(norm_row)
                if errs:
                    stats["filtered_invalid"] += 1
                    continue
                extra_key = _normalize_text(_all_user_prompts_joined(norm_row))
                if not extra_key:
                    stats["filtered_invalid"] += 1
                    continue
                if extra_key in seen_extra_prompts:
                    stats["dedup_dropped"] += 1
                    continue
                seen_extra_prompts.add(extra_key)
                extra_rows.append(norm_row)

    all_sft = [*pa_rows, *extra_rows]
    rng = random.Random(seed)
    by_strata: dict[tuple[str, str], list[dict[str, Any]]] = {}
    for row in all_sft:
        by_strata.setdefault((row["source_kind"], row["bucket"]), []).append(row)

    train_rows: list[dict[str, Any]] = []
    val_rows: list[dict[str, Any]] = []
    for key in sorted(by_strata):
        grp = list(by_strata[key])
        rng.shuffle(grp)
        n_val = max(1, round(len(grp) * val_ratio)) if len(grp) >= 10 else 0
        val_rows.extend(grp[:n_val])
        train_rows.extend(grp[n_val:])

    rng.shuffle(train_rows)
    rng.shuffle(val_rows)

    _write_jsonl(sft_dir / "train.jsonl", train_rows)
    _write_jsonl(sft_dir / "validation.jsonl", val_rows)

    # Canonical RL & held-out splits
    rl_chat = generate_episodes(5001, rl_train_chat_count, split="train", surface="chat")
    rl_comp = generate_episodes(5002, rl_train_composer_count, split="train", surface="mail-composer")
    rl_v2 = generate_v2_episodes(5003, rl_v2_count) if rl_v2_count > 0 else []
    eval_chat = generate_episodes(202601, eval_chat_count, split="eval", surface="chat")
    eval_comp = generate_episodes(202601, eval_composer_count, split="eval", surface="mail-composer")
    fresh_splits: dict[str, list[dict[str, Any]]] = {}
    for fs in (303001, 303002, 303003):
        fresh_splits[f"fresh-chat-{fs}"] = generate_episodes(fs, fresh_chat_count, split="fresh", surface="chat")
        fresh_splits[f"fresh-composer-{fs}"] = generate_episodes(
            fs, fresh_composer_count, split="fresh", surface="mail-composer"
        )

    _write_jsonl(rl_dir / "rl-train-chat.jsonl", rl_chat)
    _write_jsonl(rl_dir / "rl-train-composer.jsonl", rl_comp)
    if rl_v2:
        _write_jsonl(rl_dir / "rl-train-v2.jsonl", rl_v2)
    _write_jsonl(rl_dir / "eval-chat-202601.jsonl", eval_chat)
    _write_jsonl(rl_dir / "eval-composer-202601.jsonl", eval_comp)
    for name, eps in fresh_splits.items():
        _write_jsonl(rl_dir / f"{name}.jsonl", eps)

    sft_decontam_records = [{"id": r["id"], "prompt": _all_user_prompts_joined(r)} for r in all_sft]
    rl_v2_decontam = [
        {
            **ep,
            "prompt": " || ".join(
                [str(ep.get("prompt") or ""), *(str(fu.get("user") or "") for fu in (ep.get("follow_up_turns") or []))]
            ),
        }
        for ep in rl_v2
    ]
    rl_train_all = [*rl_chat, *rl_comp, *rl_v2_decontam]
    eval_targets = {
        "eval-all-202601": [*eval_chat, *eval_comp],
        "fresh-all-303001": [*fresh_splits["fresh-chat-303001"], *fresh_splits["fresh-composer-303001"]],
        "fresh-all-303002": [*fresh_splits["fresh-chat-303002"], *fresh_splits["fresh-composer-303002"]],
        "fresh-all-303003": [*fresh_splits["fresh-chat-303003"], *fresh_splits["fresh-composer-303003"]],
    }
    for extra_p in extra_eval_paths or ():
        eval_targets[f"extra-{extra_p.stem}"] = _read_jsonl(extra_p)

    decontam_reports: dict[str, Any] = {}
    for target_name, target_eps in eval_targets.items():
        rep_sft = check_decontamination(sft_decontam_records, target_eps)
        rep_rl = check_decontamination(rl_train_all, target_eps)
        decontam_reports[f"sft_vs_{target_name}"] = rep_sft
        decontam_reports[f"rl_vs_{target_name}"] = rep_rl
        if not rep_sft["passed"] or not rep_rl["passed"]:
            raise RuntimeError(
                f"Decontamination failed for {target_name}: "
                f"sft={json.dumps(rep_sft)} rl={json.dumps(rep_rl)}"
            )

    tool_call_counts = [_count_tool_calls(r["messages"]) for r in pa_rows]
    manifest = {
        "total_sft_rows": len(all_sft),
        "train_rows": len(train_rows),
        "validation_rows": len(val_rows),
        "by_source_kind": dict(sorted(Counter(r["source_kind"] for r in all_sft).items())),
        "by_teacher_model": dict(sorted(Counter(r["teacher_model"] for r in all_sft).items())),
        "by_bucket": dict(sorted(Counter(r["bucket"] for r in all_sft).items())),
        "by_surface": dict(sorted(Counter(r["surface"] for r in all_sft).items())),
        "pa_avg_tool_calls": round(sum(tool_call_counts) / len(tool_call_counts), 3) if tool_call_counts else 0.0,
        "rl_counts": {
            "rl_train_chat": len(rl_chat),
            "rl_train_composer": len(rl_comp),
            **({"rl_train_v2": len(rl_v2)} if rl_v2 else {}),
            "eval_chat_202601": len(eval_chat),
            "eval_composer_202601": len(eval_comp),
            **{k.replace("-", "_"): len(v) for k, v in sorted(fresh_splits.items())},
        },
        "filtering_and_shards": stats,
        "decontamination": decontam_reports,
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    return manifest


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Build multi-teacher SFT, Firecrawl Q&A, general replay, and RL/eval splits.")
    sub = p.add_subparsers(dest="cmd", required=True)

    def _add_api_args(sp: argparse.ArgumentParser) -> None:
        sp.add_argument("--base-url", default=DEFAULT_BASETEN_BASE_URL)
        sp.add_argument("--api-key-env", default="BASETEN_API_KEY")
        sp.add_argument("--env-file", default=".env")
        sp.add_argument("--model", required=True)
        sp.add_argument("--rpm", type=float, default=200.0)
        sp.add_argument("--concurrency", type=int, default=12)
        sp.add_argument("--temperature", type=float, default=0.2)
        sp.add_argument("--max-tokens", type=int, default=1536)
        sp.add_argument("--progress-every", type=int, default=25)
        sp.add_argument("--resume", action="store_true")

    fc = sub.add_parser("firecrawl-qa", help="Synthesize grounded Q&A rows from Firecrawl reference JSONL.")
    _add_api_args(fc)
    fc.add_argument("--input", required=True, help="Firecrawl JSONL path.")
    fc.add_argument("--out", required=True, help="Output accepted JSONL path.")

    gr = sub.add_parser("general-replay", help="Generate general-capability replay JSONL (200 base or --expanded-count N).")
    _add_api_args(gr)
    gr.add_argument("--expanded-count", type=int, default=0, help="If >0, use expanded N-item spec generator.")
    gr.add_argument("--seed", type=int, default=20261203)
    gr.add_argument("--id-prefix", default="", help="Optional ID prefix to prevent multi-shard collisions.")
    gr.add_argument("--out", required=True, help="Output accepted JSONL path.")

    asm = sub.add_parser("assemble", help="Merge, deduplicate, bloat-filter, split, and decontaminate SFT + RL.")
    asm.add_argument("--pa-shard", action="append", required=True, help="PA shard directory or sft-accepted.jsonl.")
    asm.add_argument("--firecrawl-qa", action="append", default=[], help="Firecrawl Q&A JSONL path(s).")
    asm.add_argument("--general-replay", action="append", default=[], help="General replay JSONL path(s).")
    asm.add_argument("--seed", type=int, default=20261202)
    asm.add_argument("--val-ratio", type=float, default=0.05)
    asm.add_argument("--max-chat-calls", type=int, default=7)
    asm.add_argument("--max-composer-calls", type=int, default=5)
    asm.add_argument("--rl-v2-count", type=int, default=0, help="If >0, also write rl-train-v2.jsonl with v2 episodes.")
    asm.add_argument("--extra-eval-jsonl", action="append", default=[], help="Extra held-out JSONL(s) for decontamination check.")
    asm.add_argument("--out-dir", required=True)
    return p.parse_args()


def main() -> None:
    args = parse_args()
    if args.cmd == "firecrawl-qa":
        api_key = resolve_api_key(args.api_key_env, Path(args.env_file))
        docs = _read_jsonl(Path(args.input))
        out_path = Path(args.out)
        rej_path = out_path.with_suffix(".rejected.jsonl")
        done_ids = _read_completed_ids([out_path, rej_path]) if args.resume else set()
        work: list[tuple[int, dict[str, Any], str]] = []
        idx = 0
        for doc in docs:
            for tk in FIRECRAWL_TASK_KINDS:
                row_id = f"{doc.get('id', f'fc_{idx}')}__{tk}"
                if row_id not in done_ids:
                    work.append((idx, doc, tk))
                idx += 1
        pacer = _RequestPacer(args.rpm) if args.rpm > 0 else None
        summary = _stream_collect_items(
            items=work,
            worker_fn=lambda item: generate_firecrawl_qa_item(
                item[1],
                task_kind=item[2],
                pair_idx=item[0],
                base_url=args.base_url,
                api_key=api_key,
                model=args.model,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
                pacer=pacer,
            ),
            acc_path=out_path,
            rej_path=rej_path,
            resume=args.resume,
            concurrency=args.concurrency,
            progress_every=args.progress_every,
            label=f"firecrawl-qa:{args.model}",
        )
        print(json.dumps(summary, indent=2, sort_keys=True))
    elif args.cmd == "general-replay":
        api_key = resolve_api_key(args.api_key_env, Path(args.env_file))
        specs = (
            build_expanded_general_replay_specs(count=args.expanded_count, seed=args.seed, id_prefix=args.id_prefix)
            if args.expanded_count > 0
            else build_general_replay_specs()
        )
        out_path = Path(args.out)
        rej_path = out_path.with_suffix(".rejected.jsonl")
        done_ids = _read_completed_ids([out_path, rej_path]) if args.resume else set()
        pending = [s for s in specs if s["id"] not in done_ids]
        pacer = _RequestPacer(args.rpm) if args.rpm > 0 else None
        summary = _stream_collect_items(
            items=pending,
            worker_fn=lambda spec: run_general_replay_item(
                spec,
                base_url=args.base_url,
                api_key=api_key,
                model=args.model,
                temperature=args.temperature,
                max_tokens=args.max_tokens,
                pacer=pacer,
            ),
            acc_path=out_path,
            rej_path=rej_path,
            resume=args.resume,
            concurrency=args.concurrency,
            progress_every=args.progress_every,
            label=f"general-replay:{args.model}",
        )
        print(json.dumps(summary, indent=2, sort_keys=True))
    elif args.cmd == "assemble":
        manifest = assemble_dataset(
            pa_shards=[Path(p) for p in args.pa_shard],
            firecrawl_qa_paths=[Path(p) for p in args.firecrawl_qa],
            general_replay_paths=[Path(p) for p in args.general_replay],
            out_dir=Path(args.out_dir),
            seed=args.seed,
            val_ratio=args.val_ratio,
            max_chat_calls=args.max_chat_calls,
            max_composer_calls=args.max_composer_calls,
            rl_v2_count=args.rl_v2_count,
            extra_eval_paths=[Path(p) for p in args.extra_eval_jsonl],
        )
        print(json.dumps(manifest, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
