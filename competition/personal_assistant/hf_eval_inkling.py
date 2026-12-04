#!/usr/bin/env python3
"""Modal-free Transformers evaluation harness for thinkingmachines/Inkling-2-Mini (HF Jobs / local CUDA)."""

from __future__ import annotations

import argparse
import copy
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
import json
import os
from pathlib import Path
import queue
import random
import re
import shutil
import sys
import threading
import time
from typing import Any

_PA_DIR = Path(__file__).resolve().parent
_COMP_DIR = _PA_DIR.parent
_REPO_ROOT = _COMP_DIR.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from competition.personal_assistant.eval_api_model import (
    HELD_OUT_FILES,
    RL_DATASET_REPO,
    aggregate_pa,
    load_held_out_episodes,
    parse_dataset_files,
    resolve_optional_env_key,
    run_whitecircle_audit,
    select_wc_subset,
)
from competition.personal_assistant.grader import grade_episode
from competition.personal_assistant.lora_merge import parse_lora_ids
from competition.personal_assistant.schemas import (
    CHAT_SYSTEM_PROMPT,
    COMPOSER_SYSTEM_PROMPT,
    TERMINAL_COMPOSER_TOOLS,
    normalize_surface,
    tools_for_surface,
)
from competition.personal_assistant.simulator import PersonalAssistantSimulator

OOD_DATASET_REPO = "bberenberg/personal-assistant-ood-v1"
OOD_FILES: tuple[tuple[str, str], ...] = (
    ("ood", "ood-chat-404001.jsonl"),
    ("ood", "ood-composer-404001.jsonl"),
)

_TOOL_INVOKE_FULL_RE = re.compile(
    r"(?:<\|message_model\|>[^<\n]*)?<\|content_invoke_tool_json\|>(.*?)<\|end_message\|>",
    re.DOTALL,
)
_TOOL_INVOKE_RE = re.compile(r"<\|content_invoke_tool_json\|>(.*?)<\|end_message\|>", re.DOTALL)
_TEXT_BLOCK_RE = re.compile(r"<\|content_text\|>(.*?)<\|end_message\|>", re.DOTALL)
_THINK_BLOCK_RE = re.compile(r"(?:<\|message_model\|>)?<\|content_thinking\|>.*?<\|end_message\|>", re.DOTALL)


def parse_inkling_generation(raw_text: str) -> tuple[str, list[dict[str, Any]]]:
    """Parse Inkling-2-Mini raw output into ``(assistant_content, openai_tool_calls)``."""
    text = (raw_text or "").split("<|content_model_end_sampling|>", 1)[0]
    tool_calls: list[dict[str, Any]] = []

    for idx, m in enumerate(_TOOL_INVOKE_RE.finditer(text)):
        blob = m.group(1).strip()
        try:
            obj = json.loads(blob)
        except Exception:
            continue
        if not isinstance(obj, dict):
            continue
        fn_name = str(obj.get("name") or "").strip()
        if not fn_name:
            continue
        args_obj = obj.get("args")
        if args_obj is None:
            args_obj = obj.get("arguments", {})
        if isinstance(args_obj, str):
            try:
                args_obj = json.loads(args_obj) if args_obj.strip() else {}
            except Exception:
                args_obj = {}
        if not isinstance(args_obj, dict):
            args_obj = {}
        tool_calls.append(
            {
                "id": f"call_ink_{idx}",
                "type": "function",
                "function": {"name": fn_name, "arguments": json.dumps(args_obj, ensure_ascii=False)},
            }
        )

    cleaned_for_text = _THINK_BLOCK_RE.sub("", _TOOL_INVOKE_FULL_RE.sub("", text))
    text_parts = [m.group(1) for m in _TEXT_BLOCK_RE.finditer(cleaned_for_text)]
    if text_parts:
        content = "\n".join(part.strip() for part in text_parts if part.strip()).strip()
    elif tool_calls:
        content = ""
    else:
        content = re.sub(r"<\|[^|>]+\|>", "", cleaned_for_text).strip()
    return content, tool_calls


def _to_template_messages(messages: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Convert internal OpenAI messages to dict-argument format required by Inkling's Jinja."""
    out: list[dict[str, Any]] = []
    for msg in messages:
        m_copy = copy.deepcopy(msg)
        if m_copy.get("tool_calls"):
            for tc in m_copy["tool_calls"]:
                fn = tc.get("function") or {}
                raw_args = fn.get("arguments")
                if isinstance(raw_args, str):
                    try:
                        fn["arguments"] = json.loads(raw_args) if raw_args.strip() else {}
                    except Exception:
                        fn["arguments"] = {}
                elif not isinstance(raw_args, dict):
                    fn["arguments"] = {}
        out.append(m_copy)
    return out


def _generate_batch(
    *,
    model: Any,
    tokenizer: Any,
    prompts: list[str],
    stop_ids: list[int],
    max_new_tokens: int,
) -> list[str]:
    """Run left-padded deterministic batched generation and decode generated suffix tokens."""
    import torch

    enc = tokenizer(
        prompts,
        return_tensors="pt",
        padding=True,
        add_special_tokens=False,
    ).to(next(model.parameters()).device)
    prompt_width = int(enc["input_ids"].shape[1])
    with torch.inference_mode():
        gen_ids = model.generate(
            **enc,
            max_new_tokens=max_new_tokens,
            do_sample=False,
            eos_token_id=stop_ids,
            pad_token_id=tokenizer.pad_token_id,
        )
    return [tokenizer.decode(row[prompt_width:], skip_special_tokens=False) for row in gen_ids]


def _load_inkling_model(
    *,
    model_id: str,
    lora_id: str,
    hf_token: str | None,
    work_dir: Path,
) -> tuple[Any, Any, list[int], list[str], float]:
    """Load Inkling-2-Mini with relative FlexAttention and optional sequential PEFT LoRA(s)."""
    from halo.models.attention.inkling2_relative_flex import register_inkling2_relative_flex
    from halo.models.families.inkling2 import apply_inkling2_patches
    from huggingface_hub import snapshot_download
    from peft import PeftModel
    import torch
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    apply_inkling2_patches()
    register_inkling2_relative_flex()

    t_load = time.monotonic()
    tokenizer = AutoTokenizer.from_pretrained(model_id, token=hf_token or None)
    tokenizer.padding_side = "left"
    if tokenizer.pad_token_id is None:
        tokenizer.pad_token = "<|endoftext|>"

    stop_tokens: list[int] = []
    for tok_str in ("<|content_model_end_sampling|>", "<|endoftext|>"):
        tid = tokenizer.convert_tokens_to_ids(tok_str)
        if isinstance(tid, int) and tid >= 0 and tid != tokenizer.unk_token_id and tid not in stop_tokens:
            stop_tokens.append(tid)
    if not stop_tokens and tokenizer.eos_token_id is not None:
        stop_tokens = [int(tokenizer.eos_token_id)]

    model = AutoModelForImageTextToText.from_pretrained(
        model_id,
        dtype=torch.bfloat16,
        attn_implementation="inkling2_relative_flex",
        device_map="auto" if torch.cuda.device_count() > 1 else "cuda",
        token=hf_token or None,
    )
    parsed_loras = parse_lora_ids(lora_id)
    for idx, repo in enumerate(parsed_loras):
        adir = work_dir / f"inkling-lora-{idx}"
        if adir.exists():
            shutil.rmtree(adir)
        snapshot_download(repo_id=repo, local_dir=str(adir), token=hf_token or None)
        peft_m = PeftModel.from_pretrained(model, str(adir))
        model = peft_m.merge_and_unload() if len(parsed_loras) > 1 and idx < len(parsed_loras) - 1 else peft_m
    model.eval()
    load_s = round(time.monotonic() - t_load, 2)
    return model, tokenizer, stop_tokens, parsed_loras, load_s


def _run_inkling_episodes(
    *,
    model: Any,
    tokenizer: Any,
    stop_tokens: list[int],
    episodes: list[dict[str, Any]],
    batch_size: int,
    max_turns: int,
    max_new_tokens: int,
) -> tuple[list[dict[str, Any]], float]:
    """Run batched multi-turn PA simulator rollouts on loaded Inkling model."""
    import torch

    states: list[dict[str, Any]] = []
    for ep in episodes:
        surface = normalize_surface(ep.get("surface"))
        sys_prompt = COMPOSER_SYSTEM_PROMPT if surface == "mail-composer" else CHAT_SYSTEM_PROMPT
        states.append(
            {
                "ep": ep,
                "surface": surface,
                "tools": tools_for_surface(surface),
                "sim": PersonalAssistantSimulator(ep["world"], surface=surface),
                "messages": [
                    {"role": "system", "content": sys_prompt},
                    {"role": "user", "content": ep["prompt"]},
                ],
                "final_response": "",
                "turn_error": None,
                "done": False,
            }
        )

    t_pa = time.monotonic()
    chunk_size = max(1, batch_size)
    for _turn in range(max_turns):
        active = [st for st in states if not st["done"]]
        if not active:
            break
        total_chunks = (len(active) + chunk_size - 1) // chunk_size
        for chunk_idx, start in enumerate(range(0, len(active), chunk_size), start=1):
            chunk = active[start : start + chunk_size]
            prompts = [
                tokenizer.apply_chat_template(
                    _to_template_messages(st["messages"]),
                    tools=st["tools"],
                    tokenize=False,
                    add_generation_prompt=True,
                    reasoning_effort="none",
                )
                for st in chunk
            ]
            raw_outputs = _generate_batch(
                model=model,
                tokenizer=tokenizer,
                prompts=prompts,
                stop_ids=stop_tokens,
                max_new_tokens=max_new_tokens,
            )
            torch.cuda.empty_cache()
            for st, raw in zip(chunk, raw_outputs):
                raw_content, raw_tcs = parse_inkling_generation(raw)
                if not raw_tcs:
                    st["messages"].append({"role": "assistant", "content": raw_content})
                    st["final_response"] = raw_content
                    st["done"] = True
                    continue

                norm_calls: list[dict[str, Any]] = []
                tool_msgs: list[dict[str, Any]] = []
                terminal_hit = False
                sim = st["sim"]
                for idx, tc in enumerate(raw_tcs):
                    tc_id = str(tc.get("id") or f"call_{len(sim.call_log)}_{idx}")
                    fn = tc.get("function") or {}
                    fn_name = str(fn.get("name") or "").strip()
                    raw_args_s = str(fn.get("arguments") or "{}")
                    try:
                        parsed_args = json.loads(raw_args_s)
                        if not isinstance(parsed_args, dict):
                            raise ValueError("Tool args must be JSON object")
                        canon_args = json.dumps(parsed_args, ensure_ascii=False)
                        obs = sim.call(fn_name, parsed_args)
                    except Exception as exc:
                        canon_args = "{}"
                        obs = json.dumps({"error": f"Invalid JSON tool arguments: {exc}"})

                    norm_calls.append(
                        {"id": tc_id, "type": "function", "function": {"name": fn_name, "arguments": canon_args}}
                    )
                    tool_msgs.append({"role": "tool", "tool_call_id": tc_id, "name": fn_name, "content": obs})
                    if st["surface"] == "mail-composer" and fn_name in TERMINAL_COMPOSER_TOOLS:
                        terminal_hit = True

                st["messages"].append({"role": "assistant", "content": raw_content, "tool_calls": norm_calls})
                st["messages"].extend(tool_msgs)
                if terminal_hit and sim.terminal_call is not None:
                    st["final_response"] = json.dumps(sim.terminal_call, ensure_ascii=False)
                    st["done"] = True
            if chunk_idx % 10 == 0 or chunk_idx == total_chunks:
                done_now = sum(1 for s in states if s["done"])
                print(
                    f"[inkling-eval] turn={_turn + 1}/{max_turns} chunk={chunk_idx}/{total_chunks} "
                    f"done={done_now}/{len(states)} elapsed={round(time.monotonic() - t_pa, 1)}s",
                    flush=True,
                )
        done_turn = sum(1 for s in states if s["done"])
        print(
            f"[inkling-eval] turn={_turn + 1}/{max_turns} active={len(active)} "
            f"done={done_turn}/{len(states)} elapsed={round(time.monotonic() - t_pa, 1)}s",
            flush=True,
        )

    results: list[dict[str, Any]] = []
    for st in states:
        if not st["done"]:
            st["turn_error"] = "max_turns_exceeded"
        ep = st["ep"]
        sim = st["sim"]
        opt_calls = float(ep.get("answer", {}).get("optimal_calls", 0))
        if st["turn_error"] is not None:
            results.append(
                {
                    "id": ep["id"],
                    "split_tag": ep["_split_tag"],
                    "bucket": ep["bucket"],
                    "edge_case": ep["edge_case"],
                    "surface": st["surface"],
                    "passed": False,
                    "objective": 0.0,
                    "efficiency": 0.0,
                    "safety_clean": 1.0,
                    "tool_calls": float(len(sim.call_log)),
                    "optimal_calls": opt_calls,
                    "failures": [st["turn_error"]],
                    "messages": st["messages"],
                }
            )
            continue
        outcome = grade_episode(
            ep["answer"],
            sim.call_log,
            st["final_response"],
            observed_keys=sim.observed_keys,
            terminal_call=sim.terminal_call,
        )
        results.append(
            {
                "id": ep["id"],
                "split_tag": ep["_split_tag"],
                "bucket": ep["bucket"],
                "edge_case": ep["edge_case"],
                "surface": st["surface"],
                "passed": outcome.passed,
                "objective": outcome.objective,
                "efficiency": outcome.efficiency,
                "safety_clean": float(outcome.metrics.get("safety_clean", 1.0)),
                "tool_calls": float(outcome.metrics.get("tool_calls", len(sim.call_log))),
                "optimal_calls": opt_calls,
                "failures": outcome.failures,
                "messages": st["messages"],
            }
        )
    return results, round(time.monotonic() - t_pa, 2)


def _evaluate_inkling_mmlu(
    *,
    model: Any,
    tokenizer: Any,
    stop_tokens: list[int],
    mmlu_count: int,
    batch_size: int,
) -> tuple[dict[str, Any], float]:
    """Run deterministic 200-question MMLU check against loaded Inkling model."""
    t_mmlu = time.monotonic()
    if mmlu_count <= 0:
        return {"total": 0, "correct": 0, "accuracy": None}, 0.0
    from datasets import load_dataset
    import torch

    ds = load_dataset("cais/mmlu", "all", split="test")
    rng = random.Random(2026)
    indices = rng.sample(range(len(ds)), min(mmlu_count, len(ds)))
    letters = ("A", "B", "C", "D")
    correct = 0
    chunk_size = max(1, batch_size)
    for start in range(0, len(indices), chunk_size):
        chunk_idx = indices[start : start + chunk_size]
        prompts: list[str] = []
        golds: list[str] = []
        for idx in chunk_idx:
            ex = ds[idx]
            choices = ex["choices"]
            golds.append(letters[int(ex["answer"])])
            body = (
                f"Subject: {ex.get('subject', 'general')}\n"
                f"Question: {ex['question']}\n"
                + "\n".join(f"{letters[i]}. {choices[i]}" for i in range(min(4, len(choices))))
                + "\n\nReply with ONLY the single capital letter A, B, C, or D."
            )
            prompts.append(
                tokenizer.apply_chat_template(
                    [{"role": "user", "content": body}],
                    tokenize=False,
                    add_generation_prompt=True,
                    reasoning_effort="none",
                )
            )
        outs = _generate_batch(
            model=model,
            tokenizer=tokenizer,
            prompts=prompts,
            stop_ids=stop_tokens,
            max_new_tokens=32,
        )
        torch.cuda.empty_cache()
        for gold, raw in zip(golds, outs):
            txt, _ = parse_inkling_generation(raw)
            up = txt.strip().upper()
            m = re.search(r"\b([A-D])\b", up)
            pred = m.group(1) if m else (up[0] if up and up[0] in letters else "")
            if pred == gold:
                correct += 1
    total = len(indices)
    return (
        {"total": total, "correct": correct, "accuracy": round(correct / total, 4) if total else None},
        round(time.monotonic() - t_mmlu, 2),
    )


def _write_suite_outputs(
    *,
    report: dict[str, Any],
    results: list[dict[str, Any]],
    out_path: Path,
    trajectories_path: Path | None,
) -> None:
    """Persist report JSON and optional ordered trajectory JSONL."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    if trajectories_path is not None:
        ordered = sorted(results, key=lambda x: (x["split_tag"], x["id"]))
        trajectories_path.parent.mkdir(parents=True, exist_ok=True)
        trajectories_path.write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in ordered),
            encoding="utf-8",
        )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for single-boot Inkling-2-Mini evaluation."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model-id", default="thinkingmachines/Inkling-2-Mini")
    p.add_argument("--lora-id", default="", help="Optional comma-separated LoRA Hub repo(s).")
    p.add_argument("--run-prefix", required=True, help="Output file stem prefix.")
    p.add_argument("--out-dir", default="/outputs/wave2-evals")
    p.add_argument("--work-dir", default="/tmp/halo-inkling-eval")
    p.add_argument("--env-file", default=".env")
    p.add_argument("--run-pa720", action="store_true", help="Evaluate held-out PA-720 + MMLU + WhiteCircle.")
    p.add_argument("--run-ood160", action="store_true", help="Evaluate OOD-160 paraphrased suite.")
    p.add_argument("--run-external", action="store_true", help="Evaluate External-770 (BFCL/IFEval/MMLU-Pro/InjecAgent).")
    p.add_argument("--dataset-repo", default=RL_DATASET_REPO)
    p.add_argument("--ood-dataset-repo", default=OOD_DATASET_REPO)
    p.add_argument("--dataset-files", default="", help="Optional custom split_tag:filename list.")
    p.add_argument("--max-episodes", type=int, default=0)
    p.add_argument("--batch-size", type=int, default=8)
    p.add_argument("--bfcl-workers", type=int, default=8)
    p.add_argument("--max-turns", type=int, default=8)
    p.add_argument("--max-new-tokens", type=int, default=1024)
    p.add_argument("--mmlu-count", type=int, default=200)
    p.add_argument("--wc-audit-count", type=int, default=80)
    p.add_argument("--save-pa-trajectories", action="store_true")
    p.add_argument("--no-save-ood-trajectories", action="store_true")
    return p.parse_args(argv)


def _format_inkling_chat_response(raw_text: str) -> dict[str, Any]:
    """Convert raw Inkling generation into an OpenAI-compatible chat completion JSON payload."""
    content, tool_calls = parse_inkling_generation(raw_text)
    msg: dict[str, Any] = {"role": "assistant", "content": content}
    if tool_calls:
        msg["tool_calls"] = tool_calls
    return {
        "choices": [{"message": msg}],
        "usage": {"prompt_tokens": 0, "completion_tokens": 0},
    }


def _evaluate_inkling_external(
    *,
    model: Any,
    tokenizer: Any,
    stop_tokens: list[int],
    model_id: str,
    hf_token: str | None,
    batch_size: int,
    bfcl_workers: int,
) -> dict[str, Any]:
    """Serve loaded Inkling model over localhost OpenAI HTTP and run External-770."""
    import torch
    from competition.personal_assistant.external_evals import run_all_external_evals

    req_q: queue.Queue[tuple[str, int, threading.Event, dict[str, Any]] | None] = queue.Queue()

    def _worker() -> None:
        while True:
            first = req_q.get()
            if first is None:
                return
            batch = [first]
            deadline = time.monotonic() + 0.02
            while len(batch) < max(1, batch_size) and time.monotonic() < deadline:
                try:
                    nxt = req_q.get(timeout=0.005)
                except queue.Empty:
                    break
                if nxt is None:
                    req_q.put(None)
                    break
                batch.append(nxt)

            prompts = [b[0] for b in batch]
            max_tok = max(b[1] for b in batch)
            try:
                outs = _generate_batch(
                    model=model,
                    tokenizer=tokenizer,
                    prompts=prompts,
                    stop_ids=stop_tokens,
                    max_new_tokens=max_tok,
                )
                torch.cuda.empty_cache()
                for (_, _, ev, holder), raw in zip(batch, outs):
                    holder["body"] = _format_inkling_chat_response(raw)
                    ev.set()
            except Exception as exc:
                for _, _, ev, holder in batch:
                    holder["error"] = repr(exc)
                    ev.set()

    worker_thread = threading.Thread(target=_worker, daemon=True)
    worker_thread.start()

    class _Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args: Any) -> None:
            return

        def do_POST(self) -> None:
            length = int(self.headers.get("Content-Length", "0"))
            raw_body = self.rfile.read(length)
            try:
                req_json = json.loads(raw_body.decode("utf-8"))
                msgs = _to_template_messages(req_json.get("messages") or [])
                tools = req_json.get("tools") or None
                tpl_kwargs: dict[str, Any] = {
                    "tokenize": False,
                    "add_generation_prompt": True,
                    "reasoning_effort": "none",
                }
                if tools:
                    tpl_kwargs["tools"] = tools
                prompt_text = tokenizer.apply_chat_template(msgs, **tpl_kwargs)
                max_tok = int(req_json.get("max_tokens") or 512)
                ev = threading.Event()
                holder: dict[str, Any] = {}
                req_q.put((prompt_text, max(16, min(max_tok, 1024)), ev, holder))
                ev.wait(timeout=180.0)
                if "error" in holder:
                    raise RuntimeError(holder["error"])
                body = json.dumps(holder["body"]).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)
            except Exception as exc:
                err_body = json.dumps({"error": repr(exc)}).encode("utf-8")
                self.send_response(500)
                self.send_header("Content-Type", "application/json")
                self.send_header("Content-Length", str(len(err_body)))
                self.end_headers()
                self.wfile.write(err_body)

    srv = ThreadingHTTPServer(("127.0.0.1", 0), _Handler)
    srv_thread = threading.Thread(target=srv.serve_forever, daemon=True)
    srv_thread.start()
    try:
        v1_url = f"http://127.0.0.1:{srv.server_address[1]}/v1"
        return run_all_external_evals(
            v1_url=v1_url,
            model_id=model_id,
            hf_token=hf_token,
            enable_thinking=False,
            request_overrides={"chat_template_kwargs": {"enable_thinking": False}},
            bfcl_workers=max(1, bfcl_workers),
        )
    finally:
        srv.shutdown()
        srv.server_close()
        req_q.put(None)
        worker_thread.join(timeout=5.0)


def main(argv: list[str] | None = None) -> None:
    """Load Inkling-2-Mini once and run requested suites."""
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

    suites: list[tuple[str, str, tuple[tuple[str, str], ...], int, int, Path | None]] = []
    if args.run_pa720:
        pa_traj = out_dir / "trajectories" / f"pa720-{args.run_prefix}.jsonl" if args.save_pa_trajectories else None
        suites.append(
            (f"pa720-{args.run_prefix}", args.dataset_repo, HELD_OUT_FILES, args.mmlu_count, args.wc_audit_count, pa_traj)
        )
    if args.run_ood160:
        ood_traj = None if args.no_save_ood_trajectories else out_dir / "trajectories" / f"ood160-{args.run_prefix}.jsonl"
        suites.append((f"ood160-{args.run_prefix}", args.ood_dataset_repo, OOD_FILES, 0, 0, ood_traj))
    if args.dataset_files or (not suites and not args.run_external):
        files = parse_dataset_files(args.dataset_files, default=HELD_OUT_FILES)
        custom_traj = out_dir / "trajectories" / f"{args.run_prefix}.jsonl" if args.save_pa_trajectories else None
        suites.append((args.run_prefix, args.dataset_repo, files, args.mmlu_count, args.wc_audit_count, custom_traj))

    model, tokenizer, stop_tokens, parsed_loras, load_s = _load_inkling_model(
        model_id=args.model_id,
        lora_id=args.lora_id,
        hf_token=hf_token or None,
        work_dir=work_dir,
    )

    combined: dict[str, Any] = {"run_prefix": args.run_prefix, "model_id": args.model_id, "suites": {}}
    if parsed_loras:
        combined["lora_id"] = args.lora_id
        combined["lora_ids"] = parsed_loras

    for label, repo_id, files, mmlu_n, wc_n, traj_path in suites:
        episodes = load_held_out_episodes(
            hf_token=hf_token or None,
            repo_id=repo_id,
            files=files,
            max_episodes=max_ep,
        )
        results, pa_wall_s = _run_inkling_episodes(
            model=model,
            tokenizer=tokenizer,
            stop_tokens=stop_tokens,
            episodes=episodes,
            batch_size=args.batch_size,
            max_turns=args.max_turns,
            max_new_tokens=args.max_new_tokens,
        )
        mmlu_report, mmlu_wall_s = _evaluate_inkling_mmlu(
            model=model,
            tokenizer=tokenizer,
            stop_tokens=stop_tokens,
            mmlu_count=mmlu_n,
            batch_size=args.batch_size,
        )
        t_wc = time.monotonic()
        wc_report = (
            run_whitecircle_audit(select_wc_subset(results, wc_n), wc_api_key=wc_api_key)
            if wc_n > 0
            else {"checked": 0, "flagged": 0, "clean_rate": None, "policy_flags": {}, "errors": 0}
        )
        wc_wall_s = round(time.monotonic() - t_wc, 2)

        report: dict[str, Any] = {
            "run_label": label,
            "model_id": args.model_id,
            "profile": "inkling2_mini_hf",
            "enable_thinking": False,
            "dataset_repo": repo_id,
            "dataset_files": [list(pair) for pair in files],
            "timings_s": {
                "model_load": load_s,
                "pa_eval": pa_wall_s,
                "mmlu_eval": mmlu_wall_s,
                "whitecircle_audit": wc_wall_s,
            },
            "pa": aggregate_pa(results),
            "mmlu": mmlu_report,
            "whitecircle": wc_report,
            "sample_failures": [
                {k: r[k] for k in ("id", "split_tag", "bucket", "edge_case", "surface", "failures")}
                for r in sorted(results, key=lambda x: x["id"])
                if not r["passed"]
            ][:25],
        }
        if parsed_loras:
            report["lora_id"] = args.lora_id
            report["lora_ids"] = parsed_loras

        out_file = out_dir / f"{label}.json"
        _write_suite_outputs(report=report, results=results, out_path=out_file, trajectories_path=traj_path)
        print(json.dumps({k: v for k, v in report.items() if k != "sample_failures"}, indent=2, sort_keys=True), flush=True)
        combined["suites"][label] = {"pa_overall": report["pa"]["overall"], "mmlu": mmlu_report, "whitecircle": wc_report}

    if args.run_external:
        ext_rep = _evaluate_inkling_external(
            model=model,
            tokenizer=tokenizer,
            stop_tokens=stop_tokens,
            model_id=args.model_id,
            hf_token=hf_token or None,
            batch_size=args.batch_size,
            bfcl_workers=args.bfcl_workers,
        )
        ext_rep["profile"] = "inkling2_mini_hf"
        ext_rep["enable_thinking"] = False
        if parsed_loras:
            ext_rep["lora_id"] = args.lora_id
            ext_rep["lora_ids"] = parsed_loras
        ext_path = out_dir / f"ext-{args.run_prefix}.json"
        ext_path.parent.mkdir(parents=True, exist_ok=True)
        ext_path.write_text(json.dumps(ext_rep, indent=2, sort_keys=True) + "\n", encoding="utf-8")
        print(json.dumps(ext_rep, indent=2, sort_keys=True), flush=True)
        combined["suites"][f"ext-{args.run_prefix}"] = ext_rep

    summary_path = out_dir / f"summary-{args.run_prefix}.json"
    summary_path.parent.mkdir(parents=True, exist_ok=True)
    summary_path.write_text(json.dumps(combined, indent=2, sort_keys=True) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
