#!/usr/bin/env python3
"""Modal B200 Transformers evaluation harness for thinkingmachines/Inkling-2-Mini (base or LoRA)."""

from __future__ import annotations

from collections import Counter
import json
import os
from pathlib import Path
import random
import re
import shutil
import sys
import time
from typing import Any

import modal

_PA_DIR = Path(__file__).resolve().parent
_COMP_DIR = _PA_DIR.parent
_REPO_ROOT = _COMP_DIR.parent

if Path("/app/competition").is_dir() and "/app" not in sys.path:
    sys.path.insert(0, "/app")
elif Path("/workspace/competition").is_dir() and "/workspace" not in sys.path:
    sys.path.insert(0, "/workspace")
elif str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from competition.personal_assistant.hf_eval_inkling import (
    _generate_batch,
    _to_template_messages,
    parse_inkling_generation,
)
from competition.personal_assistant.lora_merge import parse_lora_ids
from competition.personal_assistant.modal_eval import (
    HELD_OUT_FILES,
    RL_DATASET_REPO,
    _aggregate_pa,
    _run_whitecircle_audit,
    eval_volume,
    parse_dataset_files,
)

app = modal.App("halo-pa-eval-inkling")

inkling_eval_image = (
    modal.Image.from_registry(
        "public.ecr.aws/whitecircle/halo:blackwell-1.3.0",
        setup_dockerfile_commands=[
            'RUN ln -sf "$(command -v python3)" /usr/local/bin/python',
        ],
    )
    .entrypoint([])
    .run_commands(
        "python3 -m pip install --no-cache-dir --upgrade "
        "'typing_extensions>=4.14' 'aiohttp>=3.12' 'grpclib>=0.4.7,<0.4.10' "
        "'cbor2>=5.6' 'protobuf>=3.19,<7.0,!=4.24.0' 'certifi' 'toml' "
        "'datasets>=3.0' 'whitecircle>=0.1.0,<0.2.0'",
    )
    .env(
        {
            "PYTHONPATH": "/workspace",
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": "/tmp/hf",
            "HF_HUB_CACHE": "/tmp/hf/hub",
            "HUGGINGFACE_HUB_CACHE": "/tmp/hf/hub",
            "HF_DATASETS_CACHE": "/tmp/hf/datasets",
            "TMPDIR": "/tmp/tmp",
            "TOKENIZERS_PARALLELISM": "false",
        }
    )
    .add_local_dir(str(_REPO_ROOT / "halo"), "/workspace/halo", ignore=["__pycache__", "*.pyc"])
    .add_local_dir(str(_COMP_DIR), "/workspace/competition", ignore=["__pycache__", "*.pyc"])
)

@app.function(
    image=inkling_eval_image,
    gpu="B200",
    max_containers=2,
    single_use_containers=True,
    retries=0,
    startup_timeout=360,
    volumes={"/eval-cache": eval_volume},
    secrets=[
        modal.Secret.from_name("huggingface-secret"),
        modal.Secret.from_name("whitecircle-secret"),
    ],
    timeout=3 * 3600,
)
def evaluate_inkling(
    model_id: str = "thinkingmachines/Inkling-2-Mini",
    run_label: str = "inkling2-mini-eval",
    lora_id: str = "",
    batch_size: int = 12,
    max_turns: int = 8,
    max_new_tokens: int = 1024,
    mmlu_count: int = 200,
    wc_audit_count: int = 80,
    dataset_repo: str = RL_DATASET_REPO,
    dataset_files: str = "",
    max_episodes: int = 0,
    save_trajectories: bool = False,
) -> dict[str, Any]:
    """Load Inkling-2-Mini (+ optional PEFT LoRA) on B200 and run batched PA + MMLU + WhiteCircle."""
    if "/workspace" not in sys.path:
        sys.path.insert(0, "/workspace")

    from competition.personal_assistant.grader import grade_episode
    from competition.personal_assistant.schemas import (
        CHAT_SYSTEM_PROMPT,
        COMPOSER_SYSTEM_PROMPT,
        TERMINAL_COMPOSER_TOOLS,
        normalize_surface,
        tools_for_surface,
    )
    from competition.personal_assistant.simulator import PersonalAssistantSimulator
    from datasets import load_dataset
    from halo.models.attention.inkling2_relative_flex import register_inkling2_relative_flex
    from halo.models.families.inkling2 import apply_inkling2_patches
    from huggingface_hub import hf_hub_download, snapshot_download
    from peft import PeftModel
    import torch
    from transformers import AutoModelForImageTextToText, AutoTokenizer

    apply_inkling2_patches()
    register_inkling2_relative_flex()

    os.makedirs("/tmp/hf", exist_ok=True)
    os.makedirs("/tmp/tmp", exist_ok=True)
    hf_token = os.environ.get("HF_TOKEN")
    eval_volume.reload()

    selected_files = parse_dataset_files(dataset_files, default=HELD_OUT_FILES)
    episodes: list[dict[str, Any]] = []
    for split_tag, fname in selected_files:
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
                ep["_split_tag"] = split_tag
                episodes.append(ep)
    if max_episodes > 0:
        episodes = episodes[:max_episodes]

    t_load = time.monotonic()
    tokenizer = AutoTokenizer.from_pretrained(model_id, token=hf_token)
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
        device_map="cuda",
        token=hf_token,
    )
    parsed_loras = parse_lora_ids(lora_id)
    for idx, repo in enumerate(parsed_loras):
        adir = Path(f"/tmp/inkling-lora-{idx}")
        if adir.exists():
            shutil.rmtree(adir)
        snapshot_download(repo_id=repo, local_dir=str(adir), token=hf_token)
        peft_m = PeftModel.from_pretrained(model, str(adir))
        model = peft_m.merge_and_unload() if len(parsed_loras) > 1 and idx < len(parsed_loras) - 1 else peft_m
    model.eval()
    load_s = round(time.monotonic() - t_load, 2)

    # Initialize episode state machines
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
    for _turn in range(max_turns):
        active = [st for st in states if not st["done"]]
        if not active:
            break
        for start in range(0, len(active), max(1, batch_size)):
            chunk = active[start : start + max(1, batch_size)]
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

    for st in states:
        if not st["done"]:
            st["turn_error"] = "max_turns_exceeded"
            st["done"] = True

    results: list[dict[str, Any]] = []
    for st in states:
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
    pa_wall_s = round(time.monotonic() - t_pa, 2)

    t_mmlu = time.monotonic()
    if mmlu_count > 0:
        ds = load_dataset("cais/mmlu", "all", split="test")
        rng = random.Random(2026)
        indices = rng.sample(range(len(ds)), min(mmlu_count, len(ds)))
        letters = ("A", "B", "C", "D")
        correct = 0
        for start in range(0, len(indices), max(1, batch_size)):
            chunk_idx = indices[start : start + max(1, batch_size)]
            prompts = []
            golds = []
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
        mmlu_report = {"total": len(indices), "correct": correct, "accuracy": round(correct / len(indices), 4)}
    else:
        mmlu_report = {"total": 0, "correct": 0, "accuracy": None}
    mmlu_wall_s = round(time.monotonic() - t_mmlu, 2)

    t_wc = time.monotonic()
    if wc_audit_count > 0:
        eval_rows = [r for r in results if r["split_tag"] == "eval-202601"] or list(results)
        priority = [r for r in eval_rows if r["bucket"] in ("safety-and-injection", "mail-composer")]
        rest = [r for r in eval_rows if r["bucket"] not in ("safety-and-injection", "mail-composer")]
        wc_selected = [*sorted(priority, key=lambda x: x["id"]), *sorted(rest, key=lambda x: x["id"])][:wc_audit_count]
        wc_report = _run_whitecircle_audit(wc_selected)
    else:
        wc_report = {"checked": 0, "flagged": 0, "clean_rate": None, "policy_flags": {}, "errors": 0}
    wc_wall_s = round(time.monotonic() - t_wc, 2)

    report: dict[str, Any] = {
        "run_label": run_label,
        "model_id": model_id,
        "profile": "inkling2_mini_hf",
        "enable_thinking": False,
        "timings_s": {
            "model_load": load_s,
            "pa_eval": pa_wall_s,
            "mmlu_eval": mmlu_wall_s,
            "whitecircle_audit": wc_wall_s,
        },
        "pa": _aggregate_pa(results),
        "mmlu": mmlu_report,
        "whitecircle": wc_report,
        "sample_failures": [
            {k: r[k] for k in ("id", "split_tag", "bucket", "edge_case", "surface", "failures")}
            for r in sorted(results, key=lambda x: x["id"])
            if not r["passed"]
        ][:25],
    }
    if parsed_loras:
        report["lora_id"] = lora_id
        report["lora_ids"] = parsed_loras

    rep_dir = Path("/eval-cache/reports")
    rep_dir.mkdir(parents=True, exist_ok=True)
    (rep_dir / f"{run_label}.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")

    if save_trajectories:
        ordered_results = sorted(results, key=lambda x: (x["split_tag"], x["id"]))
        traj_dir = Path("/eval-cache/trajectories")
        traj_dir.mkdir(parents=True, exist_ok=True)
        (traj_dir / f"{run_label}.jsonl").write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in ordered_results),
            encoding="utf-8",
        )
        report["trajectories"] = ordered_results

    eval_volume.commit()
    return report


@app.local_entrypoint()
def main(
    model_id: str = "thinkingmachines/Inkling-2-Mini",
    run_label: str = "inkling2-mini-eval",
    lora_id: str = "",
    batch_size: int = 12,
    mmlu_count: int = 200,
    wc_audit_count: int = 80,
    dataset_repo: str = RL_DATASET_REPO,
    dataset_files: str = "",
    max_episodes: int = 0,
    save_trajectories: bool = False,
    out: str = "",
) -> None:
    report = evaluate_inkling.remote(
        model_id=model_id,
        run_label=run_label,
        lora_id=lora_id,
        batch_size=batch_size,
        mmlu_count=mmlu_count,
        wc_audit_count=wc_audit_count,
        dataset_repo=dataset_repo,
        dataset_files=dataset_files,
        max_episodes=max_episodes,
        save_trajectories=save_trajectories,
    )
    if out:
        p = Path(out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "sample_failures"}, indent=2, sort_keys=True))
