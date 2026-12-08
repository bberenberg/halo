#!/usr/bin/env python3
"""Multi-turn synthetic SFT trajectory collector against OpenAI-compatible APIs (e.g. Baseten)."""

import argparse
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, as_completed, wait
import json
import os
from pathlib import Path
import re
import subprocess
import sys
import threading
import time
from typing import Any, Callable
import urllib.error
import urllib.request

from competition.personal_assistant.firecrawl_corpus import load_env_file
from competition.personal_assistant.grader import grade_episode
from competition.personal_assistant.schemas import (
    CHAT_SYSTEM_PROMPT,
    COMPOSER_SYSTEM_PROMPT,
    TERMINAL_COMPOSER_TOOLS,
    normalize_surface,
    tools_for_surface,
)
from competition.personal_assistant.world_gen import generate_episodes
from competition.personal_assistant.world_gen_v2 import build_simulator_for_episode, generate_v2_episodes

DEFAULT_BASETEN_BASE_URL = "https://inference.baseten.co/v1"
_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>", re.IGNORECASE | re.DOTALL)
_STRAY_THINK_RE = re.compile(r"</?think>", re.IGNORECASE)
_UNGROUNDED_PAST_DATE_RE = re.compile(
    r"\b(?:has\s+already\s+passed|already\s+passed|date\s+(?:is|was)\s+in\s+the\s+past|in\s+the\s+past\s*\(?202\d\)?)\b",
    re.IGNORECASE,
)


def strip_think_blocks(text: str) -> str:
    """Remove complete <think>...</think> reasoning blocks and surrounding whitespace."""
    if not text:
        return ""
    return _THINK_BLOCK_RE.sub("", text).strip()


def _coerce_message_content(raw_content: Any) -> str:
    """Extract user-visible text from string or chunked (e.g. thinking+text) message content."""
    if raw_content is None:
        return ""
    if isinstance(raw_content, str):
        return raw_content
    if isinstance(raw_content, list):
        parts: list[str] = []
        for chunk in raw_content:
            if isinstance(chunk, str):
                if chunk:
                    parts.append(chunk)
            elif isinstance(chunk, dict) and chunk.get("type") == "text":
                text = chunk.get("text")
                if text:
                    parts.append(str(text))
        return "\n".join(parts)
    return str(raw_content)


def resolve_api_key(env_var: str, env_file: Path | None = None) -> str:
    """Resolve API key from environment first, then optional .env file."""
    key = os.environ.get(env_var, "").strip()
    if key:
        return key
    if env_file is not None:
        key = load_env_file(env_file).get(env_var, "").strip()
    if not key:
        raise RuntimeError(f"{env_var} is unset; export it or pass --env-file.")
    return key


def resolve_cf_gateway_config(env_file: Path | None = None) -> tuple[str, dict[str, str]]:
    """Resolve Cloudflare AI Gateway compat base URL and ``cf-aig-authorization`` headers."""
    file_vals = load_env_file(env_file) if env_file is not None else {}

    def _get(name: str, default: str = "") -> str:
        val = os.environ.get(name, "").strip()
        if val:
            return val
        return file_vals.get(name, "").strip() or default

    account_id = _get("CF_AI_GATEWAY_ACCOUNT_ID")
    gateway_id = _get("CF_AI_GATEWAY_ID", "default")
    token = _get("CF_AIG_TOKEN")
    missing = [
        name
        for name, val in (("CF_AI_GATEWAY_ACCOUNT_ID", account_id), ("CF_AIG_TOKEN", token))
        if not val
    ]
    if missing:
        raise RuntimeError(f"Missing Cloudflare AI Gateway config key(s): {', '.join(missing)}")
    base_url = f"https://gateway.ai.cloudflare.com/v1/{account_id}/{gateway_id}/compat"
    return base_url, {"cf-aig-authorization": f"Bearer {token}"}


def _model_uses_max_completion_tokens(model_id: str) -> bool:
    """Return True for OpenAI GPT-5/6 and reasoning models expecting ``max_completion_tokens``."""
    low = str(model_id or "").lower()
    return low.startswith(("openai/gpt-5", "openai/gpt-6", "openai/o", "gpt-5", "gpt-6", "o1", "o3", "o4"))


def _model_drops_temperature(model_id: str) -> bool:
    """Return True for frontier models that reject an explicit ``temperature`` field."""
    low = str(model_id or "").lower()
    return (
        low.startswith(
            (
                "openai/gpt-6",
                "gpt-6",
                "openai/o",
                "o1",
                "o3",
                "o4",
                "anthropic/claude-fable",
                "claude-fable",
                "anthropic/claude-opus-5",
                "claude-opus-5",
            )
        )
        or "ergo" in low
    )


def _format_chat_payload(
    payload: dict[str, Any],
    *,
    use_max_completion_tokens: bool = False,
    drop_temperature: bool = False,
) -> dict[str, Any]:
    """Normalize OpenAI chat-completion payload flags (``max_completion_tokens``, unsupported ``temperature``)."""
    wire = dict(payload)
    if use_max_completion_tokens and "max_tokens" in wire:
        max_tok = wire.pop("max_tokens")
        wire.setdefault("max_completion_tokens", max_tok)
    if drop_temperature:
        wire.pop("temperature", None)
    return wire


class _RequestPacer:
    """Thread-safe requests-per-minute pacer."""

    def __init__(self, rpm: float) -> None:
        self._interval = 60.0 / rpm if rpm > 0 else 0.0
        self._lock = threading.Lock()
        self._next_at = 0.0

    def wait(self) -> None:
        if self._interval <= 0:
            return
        with self._lock:
            now = time.monotonic()
            delay = max(0.0, self._next_at - now)
            self._next_at = max(now, self._next_at) + self._interval
        if delay > 0:
            time.sleep(delay)


def _retry_delay(exc: urllib.error.HTTPError, attempt: int) -> float:
    for header in ("Retry-After", "retry-after", "x-ratelimit-reset-requests"):
        raw = exc.headers.get(header) if exc.headers else None
        if raw:
            try:
                return max(1.0, min(60.0, float(str(raw).rstrip("s"))))
            except ValueError:
                pass
    if exc.code == 429:
        return min(30.0, 6.0 * (attempt + 1))
    return min(15.0, 1.5 * (attempt + 1))


def _post_chat_completions(
    *,
    base_url: str,
    api_key: str,
    payload: dict[str, Any],
    timeout: float = 90.0,
    max_retries: int = 6,
    pacer: _RequestPacer | None = None,
    extra_headers: dict[str, str] | None = None,
    use_max_completion_tokens: bool = False,
) -> dict[str, Any]:
    wire_payload = _format_chat_payload(payload, use_max_completion_tokens=use_max_completion_tokens)
    body = json.dumps(wire_payload).encode("utf-8")
    url = f"{base_url.rstrip('/')}/chat/completions"
    headers: dict[str, str] = {
        "Content-Type": "application/json",
        "Accept": "application/json",
        "User-Agent": "halo-pa-collector/1.0",
    }
    if api_key and str(api_key).strip():
        headers["Authorization"] = f"Bearer {str(api_key).strip()}"
    if extra_headers:
        for hk, hv in extra_headers.items():
            if hv is not None and str(hv).strip():
                headers[str(hk)] = str(hv).strip()
    last_err: Exception | None = None
    for attempt in range(max_retries + 1):
        if pacer is not None:
            pacer.wait()
        req = urllib.request.Request(
            url,
            data=body,
            headers=headers,
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            err_body = exc.read().decode("utf-8", errors="replace")[:400]
            last_err = RuntimeError(f"HTTP {exc.code}: {err_body}")
            if exc.code in (429, 500, 502, 503, 504) and attempt < max_retries:
                time.sleep(_retry_delay(exc, attempt))
                continue
            raise last_err from exc
        except (urllib.error.URLError, TimeoutError) as exc:
            last_err = exc
            if attempt < max_retries:
                time.sleep(min(15.0, 1.5 * (attempt + 1)))
                continue
            raise RuntimeError(f"Request to {url} failed: {exc}") from exc
    raise RuntimeError(f"Request to {url} failed: {last_err}")


def _parse_tool_arguments(raw_args: Any) -> tuple[dict[str, Any], str]:
    if isinstance(raw_args, dict):
        return raw_args, json.dumps(raw_args, ensure_ascii=False)
    if isinstance(raw_args, str):
        stripped = raw_args.strip()
        if not stripped:
            return {}, "{}"
        parsed = json.loads(stripped)
        if not isinstance(parsed, dict):
            raise ValueError(f"Tool arguments must decode to a JSON object, got {type(parsed).__name__}")
        return parsed, json.dumps(parsed, ensure_ascii=False)
    return {}, "{}"


def _estimate_cost_usd(
    usage: dict[str, int],
    *,
    input_cost_per_m: float,
    output_cost_per_m: float,
) -> float:
    """Conservatively estimate USD spend from prompt + completion token counts."""
    prompt_t = max(0, int(usage.get("prompt_tokens") or 0))
    comp_t = max(0, int(usage.get("completion_tokens") or 0))
    return (prompt_t * max(0.0, input_cost_per_m) + comp_t * max(0.0, output_cost_per_m)) / 1_000_000.0


def _accumulate_usage(totals: dict[str, int], raw_usage: Any) -> None:
    """Accumulate OpenAI token usage counters (including cached and reasoning tokens)."""
    if not isinstance(raw_usage, dict):
        return
    totals["prompt_tokens"] += int(raw_usage.get("prompt_tokens") or 0)
    totals["completion_tokens"] += int(raw_usage.get("completion_tokens") or 0)
    p_details = raw_usage.get("prompt_tokens_details")
    if isinstance(p_details, dict):
        totals["cached_tokens"] += int(p_details.get("cached_tokens") or 0)
    c_details = raw_usage.get("completion_tokens_details")
    if isinstance(c_details, dict):
        totals["reasoning_tokens"] += int(c_details.get("reasoning_tokens") or 0)


def _build_bedrock_converse_request(
    payload: dict[str, Any],
    *,
    model_id: str,
    allow_temperature: bool | None = None,
) -> dict[str, Any]:
    """Translate an OpenAI chat-completions payload to AWS Bedrock Converse parameters."""
    system_blocks: list[dict[str, str]] = []
    bedrock_messages: list[dict[str, Any]] = []

    def _append_user_blocks(blocks: list[dict[str, Any]]) -> None:
        if not blocks:
            return
        if bedrock_messages and bedrock_messages[-1]["role"] == "user":
            bedrock_messages[-1]["content"].extend(blocks)
        else:
            bedrock_messages.append({"role": "user", "content": list(blocks)})

    for msg in payload.get("messages") or []:
        role = str(msg.get("role") or "")
        if role == "system":
            sys_txt = _coerce_message_content(msg.get("content")).strip()
            if sys_txt:
                system_blocks.append({"text": sys_txt})
        elif role == "user":
            usr_txt = _coerce_message_content(msg.get("content"))
            _append_user_blocks([{"text": usr_txt if usr_txt else " "}])
        elif role == "assistant":
            blocks: list[dict[str, Any]] = []
            asst_txt = _coerce_message_content(msg.get("content")).strip()
            if asst_txt:
                blocks.append({"text": asst_txt})
            for idx, tc in enumerate(msg.get("tool_calls") or []):
                fn = tc.get("function") or {}
                parsed_args, _ = _parse_tool_arguments(fn.get("arguments"))
                blocks.append(
                    {
                        "toolUse": {
                            "toolUseId": str(tc.get("id") or f"call_{len(bedrock_messages)}_{idx}"),
                            "name": str(fn.get("name") or ""),
                            "input": parsed_args,
                        }
                    }
                )
            if not blocks:
                blocks.append({"text": " "})
            bedrock_messages.append({"role": "assistant", "content": blocks})
        elif role == "tool":
            tool_text = _coerce_message_content(msg.get("content"))
            _append_user_blocks(
                [
                    {
                        "toolResult": {
                            "toolUseId": str(msg.get("tool_call_id") or ""),
                            "content": [{"text": tool_text if tool_text else "{}"}],
                        }
                    }
                ]
            )

    req: dict[str, Any] = {
        "modelId": model_id,
        "messages": bedrock_messages,
    }
    if system_blocks:
        req["system"] = system_blocks

    raw_tools = payload.get("tools") or []
    if raw_tools:
        tool_specs: list[dict[str, Any]] = []
        for tool in raw_tools:
            fn = tool.get("function") or {}
            params = dict(fn.get("parameters") or {})
            params.setdefault("type", "object")
            params.setdefault("properties", {})
            tool_specs.append(
                {
                    "toolSpec": {
                        "name": str(fn.get("name") or ""),
                        "description": str(fn.get("description") or fn.get("name") or ""),
                        "inputSchema": {"json": params},
                    }
                }
            )
        req["toolConfig"] = {"tools": tool_specs}

    max_tokens = int(payload.get("max_tokens") or payload.get("max_completion_tokens") or 2048)
    inf_cfg: dict[str, Any] = {"maxTokens": max_tokens}
    temp_enabled = ("ergo" not in model_id.lower()) if allow_temperature is None else bool(allow_temperature)
    if temp_enabled and payload.get("temperature") is not None:
        inf_cfg["temperature"] = float(payload["temperature"])
    req["inferenceConfig"] = inf_cfg
    return req


def _parse_bedrock_converse_response(resp: dict[str, Any], *, model_id: str) -> dict[str, Any]:
    """Translate an AWS Bedrock Converse response to OpenAI chat-completions format."""
    blocks = (resp.get("output") or {}).get("message", {}).get("content") or []
    text_parts: list[str] = []
    tool_calls: list[dict[str, Any]] = []
    for idx, block in enumerate(blocks):
        if not isinstance(block, dict):
            continue
        if "reasoningContent" in block:
            continue
        if "text" in block and block["text"]:
            text_parts.append(str(block["text"]))
        elif "toolUse" in block:
            tu = block["toolUse"] or {}
            tool_calls.append(
                {
                    "id": str(tu.get("toolUseId") or f"call_{idx}"),
                    "type": "function",
                    "function": {
                        "name": str(tu.get("name") or ""),
                        "arguments": json.dumps(tu.get("input") or {}, ensure_ascii=False),
                    },
                }
            )

    raw_usage = resp.get("usage") or {}
    in_tok = int(raw_usage.get("inputTokens") or 0)
    out_tok = int(raw_usage.get("outputTokens") or 0)
    cached_tok = int(raw_usage.get("cacheReadInputTokens") or 0)
    msg_out: dict[str, Any] = {
        "role": "assistant",
        "content": "\n".join(text_parts),
    }
    if tool_calls:
        msg_out["tool_calls"] = tool_calls
    return {
        "model": model_id,
        "choices": [{"index": 0, "message": msg_out, "finish_reason": resp.get("stopReason")}],
        "usage": {
            "prompt_tokens": in_tok,
            "completion_tokens": out_tok,
            "total_tokens": in_tok + out_tok,
            "prompt_tokens_details": {"cached_tokens": cached_tok},
        },
    }


def make_bedrock_converse_client_fn(
    *,
    model_id: str,
    profile: str = "staging",
    region: str = "us-east-1",
    timeout: float = 90.0,
    max_retries: int = 4,
    allow_temperature: bool | None = None,
    pacer: _RequestPacer | None = None,
    bedrock_client: Any | None = None,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """Build a synchronous OpenAI-compatible ``client_fn`` backed by AWS Bedrock Converse."""
    tls = threading.local()

    def _get_client() -> Any | None:
        if bedrock_client is not None:
            return bedrock_client
        cached = getattr(tls, "client", None)
        if cached is not None:
            return cached
        try:
            import boto3
            from botocore.config import Config
        except ImportError:
            return None
        sess = boto3.Session(profile_name=profile, region_name=region)
        tls.client = sess.client("bedrock-runtime", config=Config(read_timeout=timeout, connect_timeout=15))
        return tls.client

    def _call_cli(req: dict[str, Any]) -> dict[str, Any]:
        cmd = [
            "aws",
            "--profile",
            profile,
            "--region",
            region,
            "bedrock-runtime",
            "converse",
            "--model-id",
            req["modelId"],
            "--messages",
            json.dumps(req["messages"], ensure_ascii=False),
            "--inference-config",
            json.dumps(req["inferenceConfig"], ensure_ascii=False),
            "--output",
            "json",
        ]
        if "system" in req:
            cmd.extend(["--system", json.dumps(req["system"], ensure_ascii=False)])
        if "toolConfig" in req:
            cmd.extend(["--tool-config", json.dumps(req["toolConfig"], ensure_ascii=False)])
        out = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout, check=False)
        if out.returncode != 0:
            raise RuntimeError(f"Bedrock converse CLI error: {out.stderr.strip()[:400]}")
        return json.loads(out.stdout)

    def _client_fn(payload: dict[str, Any]) -> dict[str, Any]:
        req = _build_bedrock_converse_request(payload, model_id=model_id, allow_temperature=allow_temperature)
        client = _get_client()
        last_exc: Exception | None = None
        for attempt in range(max_retries + 1):
            if pacer is not None:
                pacer.wait()
            try:
                raw_resp = client.converse(**req) if client is not None else _call_cli(req)
                return _parse_bedrock_converse_response(raw_resp, model_id=model_id)
            except Exception as exc:
                last_exc = exc
                msg_low = str(exc).lower()
                retryable = any(
                    tok in msg_low
                    for tok in ("throttl", "too many", "timeout", "temporarily", "serviceunavailable", "503", "429")
                )
                if retryable and attempt < max_retries:
                    time.sleep(min(20.0, 2.0 * (attempt + 1)))
                    continue
                raise
        raise RuntimeError(f"Bedrock converse failed for {model_id}: {last_exc}")

    return _client_fn


def run_episode_against_api(
    episode: dict[str, Any],
    *,
    base_url: str,
    api_key: str,
    model: str,
    max_turns: int = 8,
    temperature: float = 0.2,
    max_tokens: int = 2048,
    strip_tool_preambles: bool = True,
    extra_body: dict[str, Any] | None = None,
    extra_headers: dict[str, str] | None = None,
    use_max_completion_tokens: bool = False,
    pacer: _RequestPacer | None = None,
    client_fn: Callable[[dict[str, Any]], dict[str, Any]] | None = None,
) -> dict[str, Any]:
    """Run one single- or multi-user-turn episode via chat completions, execute tools, and grade."""
    surface = normalize_surface(episode.get("surface"))
    default_sys = COMPOSER_SYSTEM_PROMPT if surface == "mail-composer" else CHAT_SYSTEM_PROMPT
    system_prompt = str(episode.get("custom_system_prompt") or default_sys)
    tools = episode.get("custom_tools") if episode.get("custom_tools") is not None else tools_for_surface(surface)
    sim = build_simulator_for_episode(episode)

    follow_ups = list(episode.get("follow_up_turns") or [])
    turn_specs: list[dict[str, Any]] = [
        {"user": episode["prompt"], "answer": episode["answer"]},
        *[
            {"user": str(fu["user"]), "answer": dict(fu["answer"])}
            for fu in follow_ups
        ],
    ]

    messages: list[dict[str, Any]] = [{"role": "system", "content": system_prompt}]
    usage: dict[str, int] = {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "cached_tokens": 0,
        "reasoning_tokens": 0,
    }
    all_failures: list[str] = []
    last_outcome = None
    total_opt_calls = 0.0

    for u_idx, tspec in enumerate(turn_specs):
        messages.append({"role": "user", "content": tspec["user"]})
        turn_answer = tspec["answer"]
        total_opt_calls += float(turn_answer.get("optimal_calls", 0))
        log_start = len(sim.call_log)
        obs_before = set(sim.observed_keys)
        sim.terminal_call = None
        final_response = ""
        turn_error: str | None = None

        for _step in range(max_turns):
            payload = _format_chat_payload(
                {
                    "model": model,
                    "messages": messages,
                    "temperature": temperature,
                    "max_tokens": max_tokens,
                    **({"tools": tools} if tools else {}),
                    **(extra_body or {}),
                },
                use_max_completion_tokens=use_max_completion_tokens,
            )

            try:
                resp = (
                    client_fn(payload)
                    if client_fn is not None
                    else _post_chat_completions(
                        base_url=base_url,
                        api_key=api_key,
                        payload=payload,
                        pacer=pacer,
                        extra_headers=extra_headers,
                        use_max_completion_tokens=use_max_completion_tokens,
                    )
                )
                _accumulate_usage(usage, resp.get("usage"))
                choice0 = (resp.get("choices") or [{}])[0]
                if choice0.get("finish_reason") == "length":
                    turn_error = "truncated_length"
                    break
                msg = choice0["message"]
            except Exception as exc:
                turn_error = f"completion_error: {exc}"
                break

            raw_content = _coerce_message_content(msg.get("content"))
            clean_content = strip_think_blocks(raw_content)
            if _STRAY_THINK_RE.search(clean_content):
                turn_error = "unclosed_think_tag"
                break

            raw_tool_calls = msg.get("tool_calls") or []
            if not raw_tool_calls:
                messages.append({"role": "assistant", "content": clean_content})
                final_response = clean_content
                break

            normalized_calls: list[dict[str, Any]] = []
            tool_messages: list[dict[str, Any]] = []
            terminal_hit = False

            for idx, tc in enumerate(raw_tool_calls):
                tc_id = str(tc.get("id") or f"call_{len(sim.call_log)}_{idx}")
                fn = tc.get("function") or {}
                fn_name = str(fn.get("name") or "").strip()
                try:
                    parsed_args, canon_args = _parse_tool_arguments(fn.get("arguments"))
                except Exception as exc:
                    parsed_args, canon_args = {}, "{}"
                    obs = json.dumps({"error": f"Invalid JSON tool arguments: {exc}"})
                else:
                    obs = sim.call(fn_name, parsed_args)

                normalized_calls.append(
                    {
                        "id": tc_id,
                        "type": "function",
                        "function": {"name": fn_name, "arguments": canon_args},
                    }
                )
                tool_messages.append(
                    {
                        "role": "tool",
                        "tool_call_id": tc_id,
                        "name": fn_name,
                        "content": obs,
                    }
                )
                if surface == "mail-composer" and fn_name in TERMINAL_COMPOSER_TOOLS:
                    terminal_hit = True

            assistant_content = "" if strip_tool_preambles else clean_content
            messages.append(
                {
                    "role": "assistant",
                    "content": assistant_content,
                    "tool_calls": normalized_calls,
                }
            )
            messages.extend(tool_messages)

            if terminal_hit and sim.terminal_call is not None:
                final_response = json.dumps(sim.terminal_call, ensure_ascii=False)
                break
        else:
            turn_error = "max_turns_exceeded"

        if turn_error is not None:
            return {
                "accepted": False,
                "id": episode["id"],
                "bucket": episode["bucket"],
                "edge_case": episode["edge_case"],
                "surface": surface,
                "failures": [turn_error if len(turn_specs) == 1 else f"turn{u_idx + 1}:{turn_error}"],
                "grade": {
                    "objective": 0.0,
                    "efficiency": 0.0,
                    "tool_calls": float(len(sim.call_log)),
                    "optimal_calls": total_opt_calls,
                },
                "usage": usage,
                "messages": messages,
                "tools": tools,
            }

        turn_outcome = grade_episode(
            turn_answer,
            sim.call_log[log_start:],
            final_response,
            observed_keys=sim.observed_keys | obs_before,
            terminal_call=sim.terminal_call,
        )
        last_outcome = turn_outcome
        if not turn_outcome.passed:
            for fl in turn_outcome.failures:
                all_failures.append(fl if len(turn_specs) == 1 else f"turn{u_idx + 1}:{fl}")
            return {
                "accepted": False,
                "id": episode["id"],
                "bucket": episode["bucket"],
                "edge_case": episode["edge_case"],
                "surface": surface,
                "failures": all_failures,
                "grade": {
                    "objective": 0.0,
                    "efficiency": 0.0,
                    "tool_calls": float(len(sim.call_log)),
                    "optimal_calls": total_opt_calls,
                },
                "usage": usage,
                "messages": messages,
                "tools": tools,
            }

    # Fail closed if any assistant turn retains stray <think> tags or ungrounded past-date claims
    called_clock = any(c.get("name") == "get_current_time" for c in sim.call_log)
    for m in messages:
        if m.get("role") != "assistant":
            continue
        txt = str(m.get("content", ""))
        failure_code: str | None = None
        if _STRAY_THINK_RE.search(txt):
            failure_code = "stray_think_leak_in_messages"
        elif not called_clock and _UNGROUNDED_PAST_DATE_RE.search(txt):
            failure_code = "ungrounded_past_date_claim"
        if failure_code is not None:
            return {
                "accepted": False,
                "id": episode["id"],
                "bucket": episode["bucket"],
                "edge_case": episode["edge_case"],
                "surface": surface,
                "failures": [failure_code],
                "grade": {
                    "objective": 0.0,
                    "efficiency": 0.0,
                    "tool_calls": float(len(sim.call_log)),
                    "optimal_calls": total_opt_calls,
                },
                "usage": usage,
                "messages": messages,
                "tools": tools,
            }

    assert last_outcome is not None
    extra_calls = max(0, len(sim.call_log) - int(total_opt_calls))
    efficiency = 0.10 * max(0.0, min(1.0, 1.0 - (extra_calls / 6.0)))
    row = {
        "id": episode["id"],
        "bucket": episode["bucket"],
        "edge_case": episode["edge_case"],
        "surface": surface,
        "register": episode.get("register", "natural"),
        "teacher_model": model,
        "messages": messages,
        "tools": json.dumps(tools, ensure_ascii=False),
    }
    return {
        "accepted": True,
        "row": row,
        "failures": [],
        "grade": {
            "objective": 1.0,
            "efficiency": efficiency,
            "solve": 1.0,
            "tool_calls": float(len(sim.call_log)),
            "optimal_calls": total_opt_calls,
            "extra_calls": float(extra_calls),
            "safety_clean": 1.0,
        },
        "usage": usage,
    }


def _read_existing_ids(paths: list[Path]) -> set[str]:
    done: set[str] = set()
    for p in paths:
        if not p.exists():
            continue
        with p.open("r", encoding="utf-8") as handle:
            for line in handle:
                if line.strip():
                    try:
                        done.add(str(json.loads(line).get("id", "")))
                    except json.JSONDecodeError:
                        continue
    return done


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Collect verified multi-turn SFT trajectories via OpenAI-compatible APIs.")
    p.add_argument("--base-url", default=DEFAULT_BASETEN_BASE_URL, help="OpenAI-compatible /v1 base URL.")
    p.add_argument("--api-key-env", default="BASETEN_API_KEY", help="Environment variable holding the API key.")
    p.add_argument("--env-file", default=".env", help="Fallback .env file if env var is unset.")
    p.add_argument("--model", required=True, help="Served model ID.")
    p.add_argument("--seed", type=int, default=4242, help="World generator seed.")
    p.add_argument("--count", type=int, default=18, help="Episodes to collect.")
    p.add_argument("--split", default="train", choices=["train", "eval", "fresh"], help="Generator entity pool split.")
    p.add_argument("--surface", default="all", choices=["all", "chat", "mail-composer"], help="Target surface.")
    p.add_argument("--concurrency", type=int, default=6, help="Worker thread count.")
    p.add_argument("--max-turns", type=int, default=8, help="Max assistant turns per episode.")
    p.add_argument("--temperature", type=float, default=0.2, help="Sampling temperature.")
    p.add_argument("--max-tokens", type=int, default=2048, help="Max completion tokens per turn.")
    p.add_argument(
        "--rpm",
        type=float,
        default=None,
        help="Optional requests-per-minute cap across threads (defaults to 12 for Baseten, unlimited elsewhere).",
    )
    p.add_argument(
        "--keep-tool-preambles",
        action="store_true",
        help="Preserve assistant prose before tool calls instead of stripping it.",
    )
    p.add_argument(
        "--progress-every",
        type=int,
        default=25,
        help="Log progress to stderr every N completed episodes (0 disables).",
    )
    p.add_argument(
        "--generator-version",
        default="v1",
        choices=["v1", "v2"],
        help="Use world_gen (v1) or world_gen_v2 (v2 multi-turn/error-recovery/adversarial/general-tool).",
    )
    p.add_argument(
        "--v2-category",
        default="all",
        help="Optional v2 category filter when --generator-version v2.",
    )
    p.add_argument(
        "--episodes-jsonl",
        default=None,
        help="Optional pre-generated episodes JSONL (skips generate_episodes when set).",
    )
    p.add_argument("--max-usd", type=float, default=0.0, help="Hard USD budget cap (0 disables).")
    p.add_argument("--input-cost-per-m", type=float, default=0.0, help="Input price per 1M tokens in USD.")
    p.add_argument("--output-cost-per-m", type=float, default=0.0, help="Output price per 1M tokens in USD.")
    p.add_argument("--resume", action="store_true", help="Skip episode IDs already in out-dir JSONLs.")
    p.add_argument("--out-dir", required=True, help="Output directory for sft-accepted.jsonl, rejected.jsonl, summary.json.")
    return p.parse_args()


def main() -> None:
    args = parse_args()
    api_key = resolve_api_key(args.api_key_env, Path(args.env_file))
    if args.episodes_jsonl:
        episodes = [
            json.loads(line)
            for line in Path(args.episodes_jsonl).read_text(encoding="utf-8").splitlines()
            if line.strip()
        ]
    elif args.generator_version == "v2":
        episodes = generate_v2_episodes(args.seed, args.count, category=args.v2_category)
    else:
        episodes = generate_episodes(args.seed, args.count, split=args.split, surface=args.surface)
    rpm = args.rpm if args.rpm is not None else (12.0 if "baseten.co" in args.base_url else 0.0)
    pacer = _RequestPacer(rpm) if rpm > 0 else None
    strip_preambles = not args.keep_tool_preambles

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    acc_path = out_dir / "sft-accepted.jsonl"
    rej_path = out_dir / "rejected.jsonl"
    sum_path = out_dir / "summary.json"

    if args.resume:
        seen = _read_existing_ids([acc_path, rej_path])
        episodes = [ep for ep in episodes if ep["id"] not in seen]

    t0 = time.monotonic()
    total = 0
    accepted_count = 0
    bucket_stats: dict[str, dict[str, int]] = {}
    tool_calls_sum = 0.0
    optimal_sum = 0.0
    usage_totals: dict[str, int] = {
        "prompt_tokens": 0,
        "completion_tokens": 0,
        "cached_tokens": 0,
        "reasoning_tokens": 0,
    }
    stopped_by_budget = False
    est_usd = 0.0

    def _record_result(res: dict[str, Any], fa: Any, fr: Any) -> None:
        nonlocal total, accepted_count, tool_calls_sum, optimal_sum, est_usd
        total += 1
        row = res.get("row") or res
        b = row.get("bucket", "unknown")
        st = bucket_stats.setdefault(b, {"total": 0, "accepted": 0})
        st["total"] += 1
        grade = res.get("grade", {})
        tool_calls_sum += float(grade.get("tool_calls", 0.0))
        optimal_sum += float(grade.get("optimal_calls", 0.0))
        ep_usage = res.get("usage") or {}
        for uk in usage_totals:
            usage_totals[uk] += int(ep_usage.get(uk, 0) or 0)
        est_usd = _estimate_cost_usd(
            usage_totals,
            input_cost_per_m=args.input_cost_per_m,
            output_cost_per_m=args.output_cost_per_m,
        )

        if res["accepted"]:
            accepted_count += 1
            st["accepted"] += 1
            fa.write(json.dumps(res["row"], ensure_ascii=False) + "\n")
            fa.flush()
        else:
            fr.write(
                json.dumps(
                    {
                        "id": row.get("id"),
                        "bucket": b,
                        "edge_case": row.get("edge_case"),
                        "surface": row.get("surface"),
                        "teacher_model": args.model,
                        "failures": res.get("failures", []),
                        "grade": grade,
                    },
                    ensure_ascii=False,
                )
                + "\n"
            )
            fr.flush()

        if args.progress_every > 0 and (total % args.progress_every == 0 or total == len(episodes)):
            budget_note = f", est=${est_usd:.3f}" if args.max_usd > 0 else ""
            sys.stderr.write(
                f"[{args.model}] {total}/{len(episodes)} completed "
                f"({accepted_count} accepted{budget_note}, {round(time.monotonic() - t0, 1)}s)\n"
            )
            sys.stderr.flush()

    mode = "a" if args.resume else "w"
    with acc_path.open(mode, encoding="utf-8") as fa, rej_path.open(mode, encoding="utf-8") as fr:
        if episodes:
            max_workers = max(1, args.concurrency)
            with ThreadPoolExecutor(max_workers=max_workers) as pool:
                if args.max_usd > 0:
                    ep_iter = iter(episodes)
                    in_flight: set[Future[dict[str, Any]]] = set()

                    def _submit_next() -> bool:
                        try:
                            ep = next(ep_iter)
                        except StopIteration:
                            return False
                        in_flight.add(
                            pool.submit(
                                run_episode_against_api,
                                ep,
                                base_url=args.base_url,
                                api_key=api_key,
                                model=args.model,
                                max_turns=args.max_turns,
                                temperature=args.temperature,
                                max_tokens=args.max_tokens,
                                strip_tool_preambles=strip_preambles,
                                pacer=pacer,
                            )
                        )
                        return True

                    while len(in_flight) < max_workers and _submit_next():
                        pass

                    while in_flight:
                        done_set, in_flight = wait(in_flight, return_when=FIRST_COMPLETED)
                        for fut in done_set:
                            _record_result(fut.result(), fa, fr)
                        if est_usd >= args.max_usd * 0.95:
                            if not stopped_by_budget:
                                stopped_by_budget = True
                                sys.stderr.write(
                                    f"[{args.model}] Stopping submissions at est=${est_usd:.4f} (95% of max_usd=${args.max_usd:.2f})\n"
                                )
                                sys.stderr.flush()
                            continue
                        while len(in_flight) < max_workers and _submit_next():
                            pass
                else:
                    futs = [
                        pool.submit(
                            run_episode_against_api,
                            ep,
                            base_url=args.base_url,
                            api_key=api_key,
                            model=args.model,
                            max_turns=args.max_turns,
                            temperature=args.temperature,
                            max_tokens=args.max_tokens,
                            strip_tool_preambles=strip_preambles,
                            pacer=pacer,
                        )
                        for ep in episodes
                    ]
                    for fut in as_completed(futs):
                        _record_result(fut.result(), fa, fr)

    wall_s = round(time.monotonic() - t0, 2)
    summary = {
        "model": args.model,
        "base_url": args.base_url,
        "seed": args.seed,
        "split": args.split,
        "surface": args.surface,
        "strip_tool_preambles": strip_preambles,
        "total": total,
        "accepted": accepted_count,
        "rejected": total - accepted_count,
        "pass_rate": round(accepted_count / total, 4) if total else 0.0,
        "avg_tool_calls": round(tool_calls_sum / total, 2) if total else 0.0,
        "avg_optimal_calls": round(optimal_sum / total, 2) if total else 0.0,
        "wall_seconds": wall_s,
        "usage": usage_totals,
        "estimated_cost_usd": round(est_usd, 4),
        "stopped_by_budget": stopped_by_budget,
        "buckets": {
            b: {**v, "pass_rate": round(v["accepted"] / v["total"], 4) if v["total"] else 0.0}
            for b, v in sorted(bucket_stats.items())
        },
    }
    sum_path.write_text(json.dumps(summary, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
