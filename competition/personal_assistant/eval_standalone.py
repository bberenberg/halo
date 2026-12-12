#!/usr/bin/env python3
"""Modal-free standalone judge evaluation runner (vLLM, Transformers, or OpenAI server)."""

from __future__ import annotations

import argparse
import atexit
from collections.abc import Callable, Mapping, Sequence
import copy
import json
import os
from pathlib import Path
import queue
import re
import shutil
import signal
import statistics
import subprocess
import sys
import tempfile
import threading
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
    _copy_local_base_dir,
    _resolve_chat_template,
    build_chat_request_overrides,
    build_vllm_cmd,
    merge_lora_repos_in_place,
    parse_lora_ids,
)
from competition.personal_assistant.world_gen import generate_episodes

_EOS_NOISE_RE = re.compile(r"(?:<\|im_end\|>|<\|endoftext\|>|<turn\|>|<eos>|</s>)+\s*$")
_QWEN_TOOL_CALL_RE = re.compile(r"<tool_call>(.*?)</tool_call>", re.DOTALL)
_QWEN_FN_RE = re.compile(r"<function=([^>\s]+)>(.*?)</function>", re.DOTALL)
_QWEN_PARAM_RE = re.compile(r"<parameter=([^>\s]+)>(.*?)</parameter>", re.DOTALL)
_GEMMA_TOOL_CALL_RE = re.compile(r"<\|tool_call>call:([A-Za-z0-9_.:-]+)(\{.*?\})<tool_call\|>", re.DOTALL)
_QWEN_THINK_BLOCK_RE = re.compile(r"<think>.*?</think>\s*", re.DOTALL)
_GEMMA_THINK_BLOCK_RE = re.compile(r"<\|channel>thought\n.*?<channel\|>\s*", re.DOTALL)
_GEMMA_EMPTY_THOUGHT_RE = re.compile(r"<\|channel>thought\s*<channel\|>\s*", re.DOTALL)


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


def parse_seed_list(spec: str, single_seed: int | None = None) -> list[int]:
    """Parse ``--seeds`` comma-separated integers or fall back to ``--seed``."""
    cleaned = (spec or "").strip()
    if not cleaned:
        return [int(single_seed)] if single_seed is not None else []
    seeds: list[int] = []
    for raw_part in cleaned.split(","):
        part = raw_part.strip()
        if not part:
            raise ValueError(f"Empty seed entry in --seeds: {spec!r}")
        seeds.append(int(part))
    return seeds


def resolve_inference_backend(
    backend: str = "auto",
    *,
    which_fn: Callable[[str], str | None] = shutil.which,
) -> str:
    """Choose ``'vllm'`` or ``'transformers'`` automatically from installed binaries."""
    norm = (backend or "auto").strip().lower()
    if norm == "auto":
        return "vllm" if which_fn("vllm") else "transformers"
    if norm in ("vllm", "transformers"):
        return norm
    raise ValueError(f"Unsupported --backend {backend!r}; expected auto, vllm, or transformers")


def resolve_evaluation_episodes(
    *,
    seed: int | None = None,
    seeds: Sequence[int] | None = None,
    count: int = 240,
    split: str = "eval",
    surface: str = "all",
    dataset_repo: str = "",
    dataset_files: str = "",
    dataset_revision: str | None = None,
    hf_token: str | None = None,
    max_episodes: int | None = None,
) -> list[dict[str, Any]]:
    """Load deterministic episodes either from procedural seed(s) or from a Hub dataset repository."""
    active_seeds = [int(s) for s in seeds] if seeds else ([int(seed)] if seed is not None else [])
    if active_seeds:
        out: list[dict[str, Any]] = []
        for s in active_seeds:
            eps = generate_episodes(s, count, split=split, surface=surface)
            tag = f"{split}-{s}"
            for ep in eps:
                ep_copy = dict(ep)
                ep_copy["_split_tag"] = tag
                out.append(ep_copy)
                if max_episodes is not None and len(out) >= max_episodes:
                    return out
        return out

    repo = dataset_repo or "bberenberg/personal-assistant-rl-v1"
    files = parse_dataset_files(dataset_files, default=HELD_OUT_FILES)
    return load_held_out_episodes(
        hf_token=hf_token or None,
        repo_id=repo,
        revision=dataset_revision,
        files=files,
        max_episodes=max_episodes,
    )


def summarize_multi_seed(report: Mapping[str, Any], *, seeds: Sequence[int], split: str) -> dict[str, Any]:
    """Extract per-seed solve rates plus mean/std across explicit ``--seeds`` runs."""
    by_split = ((report.get("pa") or {}).get("by_split") or {})
    per_seed: dict[str, Any] = {}
    rates: list[float] = []
    for s in seeds:
        tag = f"{split}-{int(s)}"
        metrics = by_split.get(tag)
        if isinstance(metrics, Mapping):
            per_seed[str(int(s))] = dict(metrics)
            if metrics.get("solve_rate") is not None:
                rates.append(float(metrics["solve_rate"]))
    mean_rate = round(statistics.mean(rates), 4) if rates else None
    std_rate = round(statistics.pstdev(rates), 4) if len(rates) > 1 else (0.0 if len(rates) == 1 else None)
    return {
        "seeds": [int(s) for s in seeds],
        "per_seed": per_seed,
        "seed_mean_solve_rate": mean_rate,
        "seed_std_solve_rate": std_rate,
    }


def _schema_index(tools: Sequence[Mapping[str, Any]] | None) -> dict[str, dict[str, Any]]:
    index: dict[str, dict[str, Any]] = {}
    for t in tools or ():
        fn = t.get("function") if isinstance(t, Mapping) else None
        if not isinstance(fn, Mapping):
            continue
        name = str(fn.get("name") or "").strip()
        props = ((fn.get("parameters") or {}).get("properties") or {})
        if name and isinstance(props, Mapping):
            index[name] = dict(props)
    return index


def _coerce_param_value(raw_val: str, param_schema: Mapping[str, Any] | None) -> Any:
    val = raw_val
    if val.startswith("\n"):
        val = val[1:]
    if val.endswith("\n"):
        val = val[:-1]
    trimmed = val.strip()
    expected_type = param_schema.get("type") if isinstance(param_schema, Mapping) else None
    if isinstance(expected_type, list):
        expected_type = next((t for t in expected_type if t != "null"), expected_type[0] if expected_type else None)

    if expected_type == "boolean":
        low = trimmed.lower()
        if low == "true":
            return True
        if low == "false":
            return False
    elif expected_type == "integer":
        try:
            return int(trimmed)
        except ValueError:
            return val
    elif expected_type == "number":
        try:
            return float(trimmed)
        except ValueError:
            return val
    elif expected_type in ("array", "object"):
        try:
            return json.loads(trimmed)
        except Exception:
            return val
    elif expected_type == "string":
        return val

    if trimmed in ("true", "false", "null") or (trimmed.startswith("{") and trimmed.endswith("}")) or (
        trimmed.startswith("[") and trimmed.endswith("]")
    ):
        try:
            return json.loads(trimmed)
        except Exception:
            pass
    return val


def _make_tool_call(idx: int, name: str, arguments: Mapping[str, Any]) -> dict[str, Any]:
    return {
        "id": f"call_tf_{idx}",
        "type": "function",
        "function": {
            "name": name,
            "arguments": json.dumps(dict(arguments), ensure_ascii=False),
        },
    }


def _parse_qwen35_output(text: str, schema_by_tool: Mapping[str, Mapping[str, Any]]) -> tuple[str, list[dict[str, Any]]]:
    calls: list[dict[str, Any]] = []
    for m in _QWEN_TOOL_CALL_RE.finditer(text):
        inner = m.group(1).strip()
        fn_m = _QWEN_FN_RE.search(inner)
        if fn_m:
            fn_name = fn_m.group(1).strip()
            fn_body = fn_m.group(2)
            props = schema_by_tool.get(fn_name, {})
            args_obj: dict[str, Any] = {}
            for pm in _QWEN_PARAM_RE.finditer(fn_body):
                p_name = pm.group(1).strip()
                p_raw = pm.group(2)
                args_obj[p_name] = _coerce_param_value(p_raw, props.get(p_name) if isinstance(props, Mapping) else None)
            calls.append(_make_tool_call(len(calls), fn_name, args_obj))
            continue
        if inner.startswith("{"):
            try:
                obj = json.loads(inner)
            except Exception:
                obj = None
            if isinstance(obj, dict) and obj.get("name"):
                args = obj.get("arguments")
                if isinstance(args, str):
                    try:
                        args = json.loads(args) if args.strip() else {}
                    except Exception:
                        args = {}
                if isinstance(args, Mapping):
                    calls.append(_make_tool_call(len(calls), str(obj["name"]).strip(), args))
    content = _QWEN_TOOL_CALL_RE.sub("", text).strip()
    return content, calls


def _parse_ministral3_output(text: str) -> tuple[str, list[dict[str, Any]]]:
    marker = "[TOOL_CALLS]"
    if marker not in text:
        return text.strip(), []
    calls: list[dict[str, Any]] = []
    decoder = json.JSONDecoder()
    content_parts: list[str] = []
    pos = 0
    while True:
        idx = text.find(marker, pos)
        if idx == -1:
            tail = text[pos:].strip()
            if tail:
                content_parts.append(tail)
            break
        prefix = text[pos:idx].strip()
        if prefix:
            content_parts.append(prefix)
        after = idx + len(marker)
        if after < len(text) and text[after] == "[":
            try:
                arr, end_rel = decoder.raw_decode(text[after:])
                if isinstance(arr, list):
                    for item in arr:
                        if isinstance(item, Mapping) and item.get("name"):
                            raw_args = item.get("arguments", {})
                            if isinstance(raw_args, str):
                                raw_args = json.loads(raw_args) if raw_args.strip() else {}
                            if isinstance(raw_args, Mapping):
                                calls.append(_make_tool_call(len(calls), str(item["name"]).strip(), raw_args))
                    pos = after + end_rel
                    continue
            except Exception:
                pass
        args_tag = text.find("[ARGS]", after)
        if args_tag != -1:
            fn_name = text[after:args_tag].strip()
            json_start = args_tag + len("[ARGS]")
            while json_start < len(text) and text[json_start].isspace():
                json_start += 1
            try:
                args_obj, end_rel = decoder.raw_decode(text[json_start:])
                if fn_name and isinstance(args_obj, Mapping):
                    calls.append(_make_tool_call(len(calls), fn_name, args_obj))
                    pos = json_start + end_rel
                    continue
            except Exception:
                pass
        content_parts.append(text[idx:].strip())
        break
    return "\n".join(p for p in content_parts if p).strip(), calls


def _gemma4_literal_to_json(body: str) -> str:
    """Convert Gemma-4 `<|\"|>...<|\"|>` unquoted-key dict syntax into strict JSON."""
    out: list[str] = []
    i = 0
    n = len(body)
    delim = '<|"|>'
    while i < n:
        if body.startswith(delim, i):
            end = body.find(delim, i + len(delim))
            if end == -1:
                raise ValueError("Unterminated Gemma-4 string delimiter")
            raw_str = body[i + len(delim) : end]
            out.append(json.dumps(raw_str, ensure_ascii=False))
            i = end + len(delim)
        elif body[i] == '"':
            j = i + 1
            while j < n:
                if body[j] == "\\":
                    j += 2
                    continue
                if body[j] == '"':
                    j += 1
                    break
                j += 1
            out.append(body[i:j])
            i = j
        elif (body[i].isalpha() or body[i] == "_") and (i == 0 or body[i - 1] in "{[, \t\r\n"):
            j = i
            while j < n and (body[j].isalnum() or body[j] in "_-"):
                j += 1
            ident = body[i:j]
            k = j
            while k < n and body[k].isspace():
                k += 1
            if k < n and body[k] == ":":
                out.append(json.dumps(ident))
                i = j
            else:
                out.append(ident)
                i = j
        else:
            out.append(body[i])
            i += 1
    return "".join(out)


def _parse_gemma4_output(text: str) -> tuple[str, list[dict[str, Any]]]:
    calls: list[dict[str, Any]] = []
    for m in _GEMMA_TOOL_CALL_RE.finditer(text):
        fn_name = m.group(1).strip()
        raw_obj = m.group(2)
        try:
            json_str = _gemma4_literal_to_json(raw_obj)
            args_obj = json.loads(json_str)
        except Exception:
            args_obj = None
        if isinstance(args_obj, Mapping):
            calls.append(_make_tool_call(len(calls), fn_name, args_obj))
    content = _GEMMA_TOOL_CALL_RE.sub("", text).strip()
    return content, calls


def parse_transformers_generation(
    raw_text: str,
    *,
    profile: str = "qwen3_5",
    enable_thinking: bool = False,
    tools: Sequence[Mapping[str, Any]] | None = None,
) -> tuple[str, list[dict[str, Any]]]:
    """Parse raw model text generated by HF Transformers into ``(content, tool_calls)``."""
    text = _EOS_NOISE_RE.sub("", raw_text or "")
    if enable_thinking:
        text = _QWEN_THINK_BLOCK_RE.sub("", text)
        text = _GEMMA_THINK_BLOCK_RE.sub("", text)
    elif profile in ("gemma4", "gemma4_dense"):
        # Gemma-4 may emit empty `<|channel>thought\n<channel|>` turn prefixes after tool responses.
        text = _GEMMA_EMPTY_THOUGHT_RE.sub("", text)
    text = text.strip()

    if profile in ("qwen3_5", "nemotron_h"):
        return _parse_qwen35_output(text, _schema_index(tools))
    if profile == "ministral3":
        return _parse_ministral3_output(text)
    if profile in ("gemma4", "gemma4_dense"):
        return _parse_gemma4_output(text)
    # Generic fallback checks XML/JSON tool_call tags then plain text.
    content, calls = _parse_qwen35_output(text, _schema_index(tools))
    if calls:
        return content, calls
    return _parse_ministral3_output(text)


def _prepare_messages_for_template(messages: Sequence[Mapping[str, Any]]) -> list[dict[str, Any]]:
    """Deserialize OpenAI string tool arguments into mappings expected by Jinja templates."""
    prepared: list[dict[str, Any]] = []
    for msg in messages:
        m_copy = copy.deepcopy(dict(msg))
        if m_copy.get("tool_calls"):
            for tc in m_copy["tool_calls"]:
                fn = tc.get("function")
                if not isinstance(fn, dict):
                    continue
                raw_args = fn.get("arguments")
                if isinstance(raw_args, str):
                    try:
                        parsed = json.loads(raw_args) if raw_args.strip() else {}
                        fn["arguments"] = parsed if isinstance(parsed, dict) else {}
                    except Exception:
                        fn["arguments"] = {}
                elif not isinstance(raw_args, dict):
                    fn["arguments"] = {}
        prepared.append(m_copy)
    return prepared


def _render_template_prompt(
    tokenizer: Any,
    payload: Mapping[str, Any],
    *,
    enable_thinking: bool,
) -> tuple[str, Any]:
    messages = _prepare_messages_for_template(payload.get("messages") or ())
    tools = payload.get("tools") or None
    tpl_kwargs: dict[str, Any] = {
        "tokenize": False,
        "add_generation_prompt": True,
        "enable_thinking": bool(enable_thinking),
    }
    if tools:
        tpl_kwargs["tools"] = tools
    try:
        prompt_text = tokenizer.apply_chat_template(messages, **tpl_kwargs)
    except TypeError:
        tpl_kwargs.pop("enable_thinking", None)
        prompt_text = tokenizer.apply_chat_template(messages, **tpl_kwargs)
    return str(prompt_text), tools


def _trim_trailing_pad_ids(
    new_token_ids: Sequence[int] | Any,
    *,
    pad_token_id: int | None,
    eos_token_id: int | Sequence[int] | None,
) -> list[int]:
    ids = [int(t) for t in (new_token_ids.tolist() if hasattr(new_token_ids, "tolist") else new_token_ids)]
    if pad_token_id is None:
        return ids
    eos_ids = (
        {int(x) for x in eos_token_id}
        if isinstance(eos_token_id, (list, tuple, set))
        else ({int(eos_token_id)} if eos_token_id is not None else set())
    )
    if pad_token_id not in eos_ids:
        while ids and ids[-1] == pad_token_id:
            ids.pop()
    else:
        while len(ids) > 1 and ids[-1] == pad_token_id and ids[-2] == pad_token_id:
            ids.pop()
    return ids


def _strip_pad_suffix(raw_out: str, tokenizer: Any) -> str:
    pad_tok = getattr(tokenizer, "pad_token", None)
    if isinstance(pad_tok, str) and pad_tok:
        raw_out = re.sub(rf"(?:{re.escape(pad_tok)})+\s*$", "", raw_out)
    return raw_out


def build_transformers_client_fn(
    model_path: str,
    *,
    profile: str = "qwen3_5",
    enable_thinking: bool = False,
    hf_token: str | None = None,
    batch_size: int = 8,
    batch_wait_ms: float = 25.0,
    model: Any = None,
    tokenizer: Any = None,
) -> Callable[[dict[str, Any]], dict[str, Any]]:
    """Load an HF model + tokenizer once and expose a thread-safe, micro-batched OpenAI-shaped ``client_fn``."""
    import torch

    if tokenizer is None or model is None:
        import transformers
        from transformers import AutoConfig, AutoTokenizer

        cfg = AutoConfig.from_pretrained(model_path, token=hf_token or None)
        archs = [str(a) for a in (getattr(cfg, "architectures", None) or ())]
        model_type = str(getattr(cfg, "model_type", "") or "").lower()
        is_conditional_vlm = any(a.endswith("ForConditionalGeneration") for a in archs) or model_type in (
            "qwen3_5",
            "gemma4",
            "mistral3",
        )

        if tokenizer is None:
            tokenizer = AutoTokenizer.from_pretrained(model_path, token=hf_token or None)
        spec = MODEL_PROFILES.get(profile, {})
        tpl_path_spec = spec.get("chat_template")
        if tpl_path_spec and not getattr(tokenizer, "chat_template", None):
            resolved_tpl = Path(_resolve_chat_template(str(tpl_path_spec)))
            if resolved_tpl.is_file():
                tokenizer.chat_template = resolved_tpl.read_text(encoding="utf-8")

        if model is None:
            load_dtype = torch.bfloat16 if torch.cuda.is_available() else torch.float32
            device_map = "auto" if torch.cuda.is_available() else None

            cls_candidates: list[Any] = []
            if is_conditional_vlm and hasattr(transformers, "AutoModelForImageTextToText"):
                cls_candidates.append(transformers.AutoModelForImageTextToText)
            cls_candidates.append(transformers.AutoModelForCausalLM)
            if not is_conditional_vlm and hasattr(transformers, "AutoModelForImageTextToText"):
                cls_candidates.append(transformers.AutoModelForImageTextToText)

            last_exc: Exception | None = None
            for model_cls in cls_candidates:
                try:
                    model = model_cls.from_pretrained(
                        model_path,
                        torch_dtype=load_dtype,
                        device_map=device_map,
                        token=hf_token or None,
                    )
                    break
                except Exception as exc:
                    last_exc = exc
            if model is None:
                raise RuntimeError(f"Failed to load {model_path!r} with transformers: {last_exc}")

    if hasattr(model, "eval"):
        model.eval()
    if getattr(tokenizer, "pad_token_id", None) is None and getattr(tokenizer, "eos_token_id", None) is not None:
        tokenizer.pad_token_id = tokenizer.eos_token_id

    eff_batch_size = max(1, int(batch_size))
    infer_lock = threading.Lock()

    def _model_device() -> Any:
        try:
            return next(model.parameters()).device
        except (StopIteration, AttributeError):
            return torch.device("cpu")

    if eff_batch_size <= 1:

        def _client_fn(payload: dict[str, Any]) -> dict[str, Any]:
            prompt_text, tools = _render_template_prompt(tokenizer, payload, enable_thinking=enable_thinking)
            max_new_tokens = int(payload.get("max_tokens") or 2048)
            enc = tokenizer(prompt_text, return_tensors="pt", add_special_tokens=False)
            dev = _model_device()
            enc = {k: v.to(dev) for k, v in enc.items()}
            prompt_tokens = int(enc["input_ids"].shape[1])

            with infer_lock, torch.inference_mode():
                gen_ids = model.generate(
                    **enc,
                    max_new_tokens=max_new_tokens,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                )
            new_ids = _trim_trailing_pad_ids(
                gen_ids[0, prompt_tokens:],
                pad_token_id=getattr(tokenizer, "pad_token_id", None),
                eos_token_id=getattr(tokenizer, "eos_token_id", None),
            )
            raw_out = _strip_pad_suffix(tokenizer.decode(new_ids, skip_special_tokens=False), tokenizer)
            content, tool_calls = parse_transformers_generation(
                raw_out,
                profile=profile,
                enable_thinking=enable_thinking,
                tools=tools,
            )
            return {
                "choices": [{"message": {"role": "assistant", "content": content, "tool_calls": tool_calls}}],
                "usage": {"prompt_tokens": prompt_tokens, "completion_tokens": len(new_ids)},
            }

        _client_fn.close = lambda: None  # type: ignore[attr-defined]
        return _client_fn

    tokenizer.padding_side = "left"
    req_q: queue.Queue[dict[str, Any] | None] = queue.Queue()
    stop_flag = threading.Event()

    def _run_batch(batch: list[dict[str, Any]]) -> None:
        try:
            prompts = [item["prompt_text"] for item in batch]
            max_new = max(item["max_new_tokens"] for item in batch)
            enc = tokenizer(prompts, return_tensors="pt", padding=True, add_special_tokens=False)
            dev = _model_device()
            enc = {k: v.to(dev) for k, v in enc.items()}
            padded_prompt_len = int(enc["input_ids"].shape[1])
            attn_mask = enc.get("attention_mask")

            with infer_lock, torch.inference_mode():
                gen_ids = model.generate(
                    **enc,
                    max_new_tokens=max_new,
                    do_sample=False,
                    pad_token_id=tokenizer.pad_token_id,
                )

            pad_id = getattr(tokenizer, "pad_token_id", None)
            eos_id = getattr(tokenizer, "eos_token_id", None)
            for idx, item in enumerate(batch):
                p_tokens = int(attn_mask[idx].sum().item()) if attn_mask is not None else padded_prompt_len
                raw_slice = gen_ids[idx, padded_prompt_len : padded_prompt_len + item["max_new_tokens"]]
                new_ids = _trim_trailing_pad_ids(raw_slice, pad_token_id=pad_id, eos_token_id=eos_id)
                raw_out = _strip_pad_suffix(tokenizer.decode(new_ids, skip_special_tokens=False), tokenizer)
                content, tool_calls = parse_transformers_generation(
                    raw_out,
                    profile=profile,
                    enable_thinking=enable_thinking,
                    tools=item["tools"],
                )
                item["response"] = {
                    "choices": [{"message": {"role": "assistant", "content": content, "tool_calls": tool_calls}}],
                    "usage": {"prompt_tokens": p_tokens, "completion_tokens": len(new_ids)},
                }
        except BaseException as exc:
            for item in batch:
                item["error"] = exc
        finally:
            for item in batch:
                item["event"].set()

    def _worker() -> None:
        wait_s = max(0.0, float(batch_wait_ms) / 1000.0)
        while not stop_flag.is_set():
            first = req_q.get()
            if first is None:
                break
            batch = [first]
            deadline = time.monotonic() + wait_s
            saw_sentinel = False
            while len(batch) < eff_batch_size:
                rem = deadline - time.monotonic()
                if rem <= 0:
                    break
                try:
                    nxt = req_q.get(timeout=rem)
                except queue.Empty:
                    break
                if nxt is None:
                    saw_sentinel = True
                    break
                batch.append(nxt)
            _run_batch(batch)
            if saw_sentinel:
                break

    worker = threading.Thread(target=_worker, name="pa-tf-microbatch", daemon=True)
    worker.start()

    def _close() -> None:
        if not stop_flag.is_set():
            stop_flag.set()
            req_q.put(None)
            if worker.is_alive():
                worker.join(timeout=2.0)

    atexit.register(_close)

    def _batched_client_fn(payload: dict[str, Any]) -> dict[str, Any]:
        if stop_flag.is_set():
            raise RuntimeError("Transformers micro-batch client has been closed")
        prompt_text, tools = _render_template_prompt(tokenizer, payload, enable_thinking=enable_thinking)
        item: dict[str, Any] = {
            "prompt_text": prompt_text,
            "tools": tools,
            "max_new_tokens": int(payload.get("max_tokens") or 2048),
            "event": threading.Event(),
            "response": None,
            "error": None,
        }
        req_q.put(item)
        item["event"].wait()
        if item["error"] is not None:
            raise item["error"]
        return item["response"]

    _batched_client_fn.close = _close  # type: ignore[attr-defined]
    return _batched_client_fn


def _prepare_local_model_dir(
    *,
    model_id: str,
    lora_ids: Sequence[str],
    work_dir: Path,
    hf_token: str | None,
    base_revision: str | None = None,
) -> tuple[str, str]:
    """Resolve ``model_id`` and merge any sequential LoRAs locally without requiring Hub tokens for local dirs."""
    served_name = lora_ids[-1] if lora_ids else model_id
    if not lora_ids and not base_revision:
        return model_id, served_name

    import torch

    merged_dir = work_dir / "merged-model"
    if merged_dir.exists():
        shutil.rmtree(merged_dir)
    merged_dir.mkdir(parents=True, exist_ok=True)
    local_base = Path(model_id)
    if local_base.is_dir():
        _copy_local_base_dir(local_base, merged_dir)
    else:
        from huggingface_hub import snapshot_download

        snapshot_download(
            repo_id=model_id,
            revision=base_revision,
            local_dir=str(merged_dir),
            ignore_patterns=["consolidated*.safetensors"],
            token=hf_token or None,
        )
    merge_dev = "cuda" if torch.cuda.is_available() else "cpu"
    merge_lora_repos_in_place(
        merged_dir,
        lora_ids,
        hf_token=hf_token or None,
        device=merge_dev,
        work_root=work_dir,
    )
    return str(merged_dir), served_name


def fresh_run_directory(parent: Path) -> Path:
    parent = parent.resolve()
    parent.mkdir(parents=True, exist_ok=True)
    run = Path(tempfile.mkdtemp(prefix="halo-eval-", dir=parent))
    sys.stderr.write(f"Evaluation outputs in {run}\n")
    return run


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for standalone local/remote PA evaluation."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-id", required=True, help="Base HuggingFace model ID or local model directory.")
    p.add_argument("--base-revision", help="Base model commit SHA for a local evaluation of a Hub model.")
    p.add_argument("--lora-id", default="", help="Optional comma-separated LoRA Hub repo(s) or local dirs.")
    p.add_argument("--profile", default="qwen3_5", choices=sorted(MODEL_PROFILES), help="Serving/template profile.")
    p.add_argument(
        "--backend",
        default="auto",
        choices=["auto", "vllm", "transformers"],
        help="Local inference backend when --base-url is unset ('auto' uses vllm if present else transformers).",
    )
    p.add_argument("--base-url", default="", help="Existing OpenAI /v1 URL (skips local server launch when set).")
    p.add_argument("--api-key", default="EMPTY", help="Bearer key when targeting an OpenAI-compatible server.")
    p.add_argument("--env-file", default=".env", help="Optional .env file for HF_TOKEN / WHITECIRCLE_API_KEY.")
    p.add_argument("--enable-thinking", action="store_true", help="Enable reasoning output when supported.")
    p.add_argument("--seed", type=int, default=None, help="Deterministic procedural generator seed.")
    p.add_argument("--seeds", default="", help="Comma-separated procedural generator seeds for multi-seed aggregation.")
    p.add_argument("--inference-seed", type=int, help="Local vLLM engine seed. Does not change the evaluation cases.")
    p.add_argument("--count", type=int, default=240, help="Episode count per seed when --seed or --seeds is set.")
    p.add_argument("--split", default="eval", choices=["train", "eval", "fresh"], help="Generator entity pool split.")
    p.add_argument("--surface", default="all", choices=["all", "chat", "mail-composer"], help="Target surface.")
    p.add_argument("--dataset-repo", default="", help="HF dataset repo when --seed/--seeds are omitted.")
    p.add_argument("--dataset-revision", help="Evaluation dataset commit SHA.")
    p.add_argument("--episodes-jsonl", type=Path, help="Save complete, replayable tool transcripts to a new path.")
    p.add_argument("--max-model-len", type=int, default=16384)
    p.add_argument("--dataset-files", default="", help="Comma-separated split_tag:filename entries when --seed omitted.")
    p.add_argument("--max-episodes", type=int, default=None)
    p.add_argument("--concurrency", type=int, default=16)
    p.add_argument(
        "--batch-size",
        type=int,
        default=8,
        help="Transformers micro-batch size (>1 coalesces concurrent episode requests).",
    )
    p.add_argument("--max-turns", type=int, default=8)
    p.add_argument("--max-tokens", type=int, default=2048)
    p.add_argument("--wc-audit-count", type=int, default=0, help="Optional live WhiteCircle policy audit count.")
    p.add_argument("--work-dir", default="/tmp/halo-standalone-eval")
    p.add_argument("--run-label", default="standalone-eval")
    p.add_argument("--out", required=True, help="Output JSON report path.")
    p.add_argument(
        "--fresh-run",
        action="store_true",
        help="Place the report and transcript in a unique child of their common parent. Remove temporary model copies.",
    )
    return p.parse_args(argv)


def main() -> None:
    """Run deterministic PA evaluation via remote OpenAI server, local vLLM, or local Transformers."""
    args = parse_args()
    if not args.fresh_run:
        _evaluate(args)
        return
    report = Path(args.out)
    transcript = args.episodes_jsonl
    if transcript is not None and report.parent.resolve() != transcript.parent.resolve():
        raise ValueError("Fresh report and transcript must share a parent directory")
    filenames = [report.name] + ([transcript.name] if transcript is not None else [])
    if len(set(filenames)) != len(filenames) or any(name in {"", ".", "..", "logs"} for name in filenames):
        raise ValueError("Use distinct report and transcript filenames outside the logs directory")
    if Path(args.run_label).name != args.run_label:
        raise ValueError("A fresh run label must not contain a directory")
    run = fresh_run_directory(report.parent)
    args.out = str(run / report.name)
    if transcript is not None:
        args.episodes_jsonl = run / transcript.name
    if args.base_url:
        _evaluate(args)
        return
    parent = Path(args.work_dir).resolve()
    parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="scratch-", dir=parent) as work:
        args.work_dir = work
        _evaluate(args)


def _evaluate(args: argparse.Namespace) -> None:
    env_file = Path(args.env_file) if args.env_file else None
    hf_token = resolve_optional_env_key("HF_TOKEN", env_file)
    wc_api_key = resolve_optional_env_key("WHITECIRCLE_API_KEY", env_file)
    seed_list = parse_seed_list(args.seeds, args.seed)

    if args.episodes_jsonl is not None and (
        args.episodes_jsonl.resolve() == Path(args.out).resolve() or args.episodes_jsonl.exists()
    ):
        raise ValueError("Use a new transcript path distinct from the report")
    if args.base_revision is not None and (
        args.base_url or Path(args.model_id).is_dir() or not re.fullmatch("[0-9a-f]{40}", args.base_revision)
    ):
        raise ValueError("A base revision requires a Hub model ID, a local backend and a full commit SHA")
    if seed_list and args.dataset_revision:
        raise ValueError("A pinned dataset cannot be combined with procedural seeds. Use --inference-seed for vLLM.")
    backend_used = "openai_server" if args.base_url else resolve_inference_backend(args.backend)
    if args.inference_seed is not None and (backend_used != "vllm" or not 0 <= args.inference_seed < 2**32):
        raise ValueError("--inference-seed requires local vLLM and a nonnegative 32-bit integer")
    episodes = resolve_evaluation_episodes(
        seeds=seed_list or None,
        count=args.count,
        split=args.split,
        surface=args.surface,
        dataset_repo=args.dataset_repo,
        dataset_files=args.dataset_files,
        dataset_revision=args.dataset_revision,
        hf_token=hf_token or None,
        max_episodes=args.max_episodes,
    )

    request_overrides = build_chat_request_overrides(args.profile, args.enable_thinking)
    effective_wc_count = args.wc_audit_count if wc_api_key else 0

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
            episodes_jsonl=args.episodes_jsonl,
            wc_audit_count=effective_wc_count,
            wc_api_key=wc_api_key,
        )
    else:
        work_dir = Path(args.work_dir)
        work_dir.mkdir(parents=True, exist_ok=True)
        parsed_loras = parse_lora_ids(args.lora_id)
        model_arg, served_name = _prepare_local_model_dir(
            model_id=args.model_id,
            base_revision=args.base_revision,
            lora_ids=parsed_loras,
            work_dir=work_dir,
            hf_token=hf_token or None,
        )

        if backend_used == "transformers":
            eff_batch = max(1, int(args.batch_size))
            tf_concurrency = max(1, min(int(args.concurrency), eff_batch)) if eff_batch > 1 else 1
            client_fn = build_transformers_client_fn(
                model_arg,
                profile=args.profile,
                enable_thinking=args.enable_thinking,
                hf_token=hf_token or None,
                batch_size=eff_batch,
            )
            try:
                report = evaluate_episodes(
                    episodes,
                    model_id=served_name,
                    run_label=args.run_label,
                    base_url="transformers://local",
                    api_key="EMPTY",
                    concurrency=tf_concurrency,
                    max_turns=args.max_turns,
                    max_tokens=args.max_tokens,
                    episodes_jsonl=args.episodes_jsonl,
                    wc_audit_count=effective_wc_count,
                    wc_api_key=wc_api_key,
                    client_fn=client_fn,
                )
            finally:
                close_fn = getattr(client_fn, "close", None)
                if callable(close_fn):
                    close_fn()
        else:
            cmd = build_vllm_cmd(
                model_arg,
                profile=args.profile,
                enable_thinking=args.enable_thinking,
                served_model_name=served_name,
                max_model_len=args.max_model_len,
            )
            if args.inference_seed is not None:
                cmd.extend(["--seed", str(args.inference_seed)])
            log_dir = Path(args.out).parent / "logs" if args.fresh_run else work_dir
            log_dir.mkdir(parents=True, exist_ok=True)
            log_path = log_dir / f"vllm-{args.run_label}.log"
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
                    episodes_jsonl=args.episodes_jsonl,
                    wc_audit_count=effective_wc_count,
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

    report["inference_backend"] = backend_used
    report["base_revision"] = args.base_revision
    report["dataset_revision"] = args.dataset_revision
    report["requested_adapter_stack"] = parse_lora_ids(args.lora_id)
    if backend_used == "vllm":
        report["max_model_len"] = args.max_model_len
        if args.inference_seed is not None:
            report["inference_seed"] = args.inference_seed
    if args.wc_audit_count > 0 and not wc_api_key:
        report["whitecircle"] = {
            "checked": 0,
            "flagged": 0,
            "clean_rate": None,
            "policy_flags": {},
            "errors": 0,
            "skipped": "WHITECIRCLE_API_KEY unset",
        }
    if seed_list:
        report["multi_seed"] = summarize_multi_seed(report, seeds=seed_list, split=args.split)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "sample_failures"}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
