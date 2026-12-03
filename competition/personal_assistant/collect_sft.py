#!/usr/bin/env python3
"""Multi-turn synthetic SFT trajectory collector against OpenAI-compatible APIs (e.g. Baseten)."""

import argparse
from concurrent.futures import FIRST_COMPLETED, Future, ThreadPoolExecutor, as_completed, wait
import json
import os
from pathlib import Path
import re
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
) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    url = f"{base_url.rstrip('/')}/chat/completions"
    last_err: Exception | None = None
    for attempt in range(max_retries + 1):
        if pacer is not None:
            pacer.wait()
        req = urllib.request.Request(
            url,
            data=body,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "Accept": "application/json",
                "User-Agent": "halo-pa-collector/1.0",
            },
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
            payload: dict[str, Any] = {
                "model": model,
                "messages": messages,
                "temperature": temperature,
                "max_tokens": max_tokens,
            }
            if tools:
                payload["tools"] = tools
            if extra_body:
                payload.update(extra_body)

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

    # Fail closed if any assistant turn retains stray <think> tags after cleanup
    for m in messages:
        if m.get("role") == "assistant" and _STRAY_THINK_RE.search(str(m.get("content", ""))):
            return {
                "accepted": False,
                "id": episode["id"],
                "bucket": episode["bucket"],
                "edge_case": episode["edge_case"],
                "surface": surface,
                "failures": ["stray_think_leak_in_messages"],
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
