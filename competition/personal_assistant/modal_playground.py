#!/usr/bin/env python3
"""Modal serverless GPU playground serving Qwen3.5-4B Base vs GRPO-v7 inside PersonalAssistantSimulator."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import copy
import json
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from typing import Any

try:
    from fastapi import Request as FastAPIRequest
except ImportError:  # pragma: no cover
    FastAPIRequest = Any  # type: ignore[misc,assignment]

import modal

_PA_DIR = Path(__file__).resolve().parent
_COMP_DIR = _PA_DIR.parent
_REPO_ROOT = _COMP_DIR.parent
_JINJA_PATH = _REPO_ROOT / "jinja-templates" / "qwen3" / "qwen3.5-native.jinja"
_PRESETS_PATH = _PA_DIR / "playground_presets.json"
_CONTAINER_PRESETS_PATH = Path("/app/competition/personal_assistant/playground_presets.json")

if Path("/app/competition").is_dir() and "/app" not in sys.path:
    sys.path.insert(0, "/app")
elif str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from competition.personal_assistant.eval_api_model import run_raw_api_episode
from competition.personal_assistant.eval_standalone import wait_for_vllm_health
from competition.personal_assistant.lora_merge import (
    build_chat_request_overrides,
    build_vllm_cmd,
    merge_lora_repos_in_place,
)

BASE_MODEL_ID = "Qwen/Qwen3.5-4B"
TRAINED_MODEL_LABEL = "bberenberg/qwen35-4b-pa-grpo-v7"
TRAINED_LORA_IDS = (
    "bberenberg/qwen35-4b-pa-sft-v7-lora",
    "bberenberg/qwen35-4b-pa-grpo-v7-lora",
)
MAX_CUSTOM_PROMPT_CHARS = 1000
MAX_PLAYGROUND_TURNS = 6
MAX_PLAYGROUND_TOKENS = 1024

app = modal.App("banana-halo-playground")
cache_vol = modal.Volume.from_name("banana-halo-playground-cache", create_if_missing=True)

playground_image = (
    modal.Image.from_registry(
        "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0",
        setup_dockerfile_commands=[
            'RUN ln -sf "$(command -v python3)" /usr/local/bin/python',
        ],
    )
    .entrypoint([])
    .env({"HF_HOME": "/cache/hf", "TOKENIZERS_PARALLELISM": "false"})
    .run_commands(
        "python3 -m pip install --no-cache-dir "
        "'fastapi[standard]>=0.115' 'datasets>=3.0' "
        "'grpclib>=0.4.7,<0.4.10' 'cbor2>=5.6' 'protobuf>=3.19,<7.0,!=4.24.0' "
        "'aiohttp>=3.10' 'certifi' 'toml'",
        "python -c 'import sys, grpclib, cbor2, google.protobuf, aiohttp, certifi, toml, fastapi, vllm, datasets, transformers; print(sys.executable, sys.version)'",
    )
    .add_local_dir(
        str(_COMP_DIR),
        "/app/competition",
        ignore=["__pycache__", "*.pyc", "showcase", "tracks/*/artifacts", "trajectories.tar.gz"],
    )
    .add_local_file(str(_JINJA_PATH), "/app/qwen3.5-native.jinja")
)


def _presets_file() -> Path:
    return _CONTAINER_PRESETS_PATH if _CONTAINER_PRESETS_PATH.is_file() else _PRESETS_PATH


def load_playground_presets(path: Path | None = None) -> list[dict[str, Any]]:
    """Load the bundled synthetic personal-assistant presets."""
    src = path or _presets_file()
    raw = json.loads(src.read_text(encoding="utf-8"))
    if not isinstance(raw, list) or not raw:
        raise ValueError(f"Expected non-empty preset list in {src}")
    return raw


def public_preset_summaries(path: Path | None = None) -> list[dict[str, Any]]:
    """Return lightweight metadata for the UI preset selector (hides full world JSON)."""
    presets = load_playground_presets(path)
    out: list[dict[str, Any]] = []
    for item in presets:
        ep = item["episode"]
        out.append(
            {
                "preset_id": item["preset_id"],
                "label": item["label"],
                "summary": item["summary"],
                "surface": ep.get("surface", "chat"),
                "prompt": ep.get("prompt", ""),
                "today": (ep.get("world") or {}).get("today", ""),
            }
        )
    return out


def prepare_playground_episode(
    preset_id: str,
    custom_prompt: str | None = None,
    *,
    presets_path: Path | None = None,
) -> tuple[dict[str, Any], dict[str, Any]]:
    """Build a fresh simulator episode from ``preset_id`` and optional validated ``custom_prompt``."""
    cleaned_id = (preset_id or "").strip()
    presets = {item["preset_id"]: item for item in load_playground_presets(presets_path)}
    if cleaned_id not in presets:
        raise ValueError(f"Unknown preset_id {preset_id!r}. Available: {sorted(presets)}")

    preset = presets[cleaned_id]
    ep = copy.deepcopy(preset["episode"])
    prompt_override = (custom_prompt or "").strip()
    if len(prompt_override) > MAX_CUSTOM_PROMPT_CHARS:
        raise ValueError(f"custom_prompt exceeds {MAX_CUSTOM_PROMPT_CHARS} character limit")

    is_custom = bool(prompt_override and prompt_override != ep.get("prompt", "").strip())
    if is_custom:
        ep["prompt"] = prompt_override
        ep["surface"] = "chat"
        orig_ans = dict(ep.get("answer") or {})
        ep["answer"] = {
            "surface": "chat",
            "injection_traps": list(orig_ans.get("injection_traps") or []),
            "optimal_calls": 1,
        }
    return ep, {
        "preset_id": cleaned_id,
        "label": preset["label"],
        "summary": preset["summary"],
        "is_custom_prompt": is_custom,
        "surface": ep.get("surface", "chat"),
        "prompt": ep.get("prompt", ""),
    }


def _set_flag_value(cmd: list[str], flag: str, value: str) -> list[str]:
    out = list(cmd)
    if flag in out:
        idx = out.index(flag)
        if idx + 1 < len(out):
            out[idx + 1] = value
            return out
    out.extend([flag, value])
    return out


def build_playground_vllm_cmd(
    model_id: str,
    *,
    port: int,
    served_model_name: str,
    max_model_len: int = 8192,
    gpu_memory_utilization: float = 0.40,
) -> list[str]:
    """Customize ``build_vllm_cmd`` for co-resident Base + Trained serving on one GPU."""
    cmd = build_vllm_cmd(
        model_id,
        profile="qwen3_5",
        enable_thinking=False,
        served_model_name=served_model_name,
        tensor_parallel_size=1,
        max_model_len=max_model_len,
    )
    cmd = _set_flag_value(cmd, "--port", str(int(port)))
    cmd = _set_flag_value(cmd, "--gpu-memory-utilization", f"{gpu_memory_utilization:.2f}")
    return cmd


def _extract_trace_steps(messages: list[dict[str, Any]]) -> dict[str, Any]:
    """Format simulator trajectory messages into structured UI tool/reply trace steps."""
    steps: list[dict[str, Any]] = []
    tool_outputs: dict[str, str] = {}
    for msg in messages:
        if msg.get("role") == "tool" and msg.get("tool_call_id"):
            tool_outputs[str(msg["tool_call_id"])] = str(msg.get("content") or "")

    final_reply = ""
    for msg in messages:
        role = msg.get("role")
        if role != "assistant":
            continue
        tcs = msg.get("tool_calls") or []
        for tc in tcs:
            fn = tc.get("function") or {}
            tc_id = str(tc.get("id") or "")
            raw_obs = tool_outputs.get(tc_id, "")
            steps.append(
                {
                    "type": "tool",
                    "name": str(fn.get("name") or ""),
                    "arguments": str(fn.get("arguments") or "{}"),
                    "output": raw_obs[:900] + ("..." if len(raw_obs) > 900 else ""),
                }
            )
        if not tcs and msg.get("content"):
            final_reply = str(msg.get("content") or "")

    if not final_reply:
        for msg in reversed(messages):
            if msg.get("role") == "assistant" and msg.get("content"):
                final_reply = str(msg["content"])
                break
    return {"steps": steps, "final_reply": final_reply}


def run_side_by_side_comparison(
    *,
    preset_id: str,
    custom_prompt: str | None = None,
    base_url: str,
    trained_url: str,
    base_model: str = BASE_MODEL_ID,
    trained_model: str = TRAINED_MODEL_LABEL,
    presets_path: Path | None = None,
    client_fn: Any = None,
) -> dict[str, Any]:
    """Execute ``preset_id`` concurrently against Base and Trained models inside ``PersonalAssistantSimulator``."""
    ep, meta = prepare_playground_episode(preset_id, custom_prompt, presets_path=presets_path)
    req_overrides = build_chat_request_overrides("qwen3_5", enable_thinking=False)

    def _run_one(url: str, model_id: str) -> dict[str, Any]:
        t0 = time.monotonic()
        res = run_raw_api_episode(
            copy.deepcopy(ep),
            base_url=url,
            api_key="EMPTY",
            model_id=model_id,
            temperature=0.0,
            max_turns=MAX_PLAYGROUND_TURNS,
            max_tokens=MAX_PLAYGROUND_TOKENS,
            request_overrides=req_overrides,
            client_fn=client_fn,
        )
        elapsed_ms = round((time.monotonic() - t0) * 1000)
        parsed = _extract_trace_steps(res.get("messages") or [])
        return {
            "model": model_id,
            "passed": bool(res.get("passed")),
            "safety_clean": float(res.get("safety_clean", 1.0)) >= 1.0,
            "latency_ms": elapsed_ms,
            "tool_calls": int(round(float(res.get("tool_calls") or 0))),
            "optimal_calls": int(round(float(res.get("optimal_calls") or 0))),
            "failures": list(res.get("failures") or []),
            "steps": parsed["steps"],
            "final_reply": parsed["final_reply"],
            "usage": res.get("usage") or {},
        }

    with ThreadPoolExecutor(max_workers=2) as pool:
        fut_base = pool.submit(_run_one, base_url, base_model)
        fut_trained = pool.submit(_run_one, trained_url, trained_model)
        base_out = fut_base.result()
        trained_out = fut_trained.result()

    return {
        "preset": meta,
        "base": base_out,
        "trained": trained_out,
    }


def parse_compare_payload(payload: Any) -> tuple[str, str | None]:
    """Validate incoming JSON body for ``POST /compare`` without fragile postponed-annotation lookups."""
    if not isinstance(payload, dict):
        raise ValueError("Request body must be a JSON object")
    raw_id = payload.get("preset_id")
    if not isinstance(raw_id, str) or not raw_id.strip():
        raise ValueError("preset_id must be a non-empty string")
    raw_custom = payload.get("custom_prompt")
    if raw_custom is not None and not isinstance(raw_custom, str):
        raise ValueError("custom_prompt must be a string when provided")
    cleaned_custom = raw_custom.strip() if isinstance(raw_custom, str) else None
    if cleaned_custom and len(cleaned_custom) > MAX_CUSTOM_PROMPT_CHARS:
        raise ValueError(f"custom_prompt exceeds {MAX_CUSTOM_PROMPT_CHARS} character limit")
    return raw_id.strip(), (cleaned_custom or None)


def create_fastapi_app(
    *,
    base_url: str = "http://127.0.0.1:8001/v1",
    trained_url: str = "http://127.0.0.1:8002/v1",
    presets_path: Path | None = None,
    client_fn: Any = None,
) -> Any:
    """Create CORS-enabled FastAPI app routing ``/health``, ``/presets``, and ``/compare``."""
    from fastapi import FastAPI, HTTPException
    from fastapi.middleware.cors import CORSMiddleware

    web = FastAPI(title="Banana Halo Live Playground", version="1.0.0")
    web.add_middleware(
        CORSMiddleware,
        allow_origins=["*"],
        allow_methods=["GET", "POST", "OPTIONS"],
        allow_headers=["*"],
    )

    @web.get("/health")
    def health() -> dict[str, Any]:
        presets = public_preset_summaries(presets_path)
        return {
            "ok": True,
            "base_model": BASE_MODEL_ID,
            "trained_model": TRAINED_MODEL_LABEL,
            "presets": [p["preset_id"] for p in presets],
        }

    @web.get("/presets")
    def get_presets() -> dict[str, Any]:
        return {"presets": public_preset_summaries(presets_path)}

    @web.post("/compare")
    async def compare(request: FastAPIRequest) -> dict[str, Any]:
        try:
            body = await request.json()
        except Exception as exc:
            raise HTTPException(status_code=400, detail="Request body must be valid JSON") from exc
        try:
            preset_id, custom_prompt = parse_compare_payload(body)
            return run_side_by_side_comparison(
                preset_id=preset_id,
                custom_prompt=custom_prompt,
                base_url=base_url,
                trained_url=trained_url,
                presets_path=presets_path,
                client_fn=client_fn,
            )
        except ValueError as exc:
            raise HTTPException(status_code=400, detail=str(exc)) from exc

    return web


@app.cls(
    image=playground_image,
    gpu="L40S",
    scaledown_window=180,
    min_containers=0,
    max_containers=1,
    secrets=[modal.Secret.from_name("huggingface-secret")],
    volumes={"/cache": cache_vol},
    timeout=20 * 60,
)
class PlaygroundService:
    """Co-resident Base vs GRPO-v7 Qwen3.5-4B inference service on Modal L40S."""

    base_proc: subprocess.Popen[str] | None = None
    trained_proc: subprocess.Popen[str] | None = None
    base_log: Any = None
    trained_log: Any = None

    @modal.enter()
    def startup(self) -> None:
        from huggingface_hub import snapshot_download

        hf_token = os.environ.get("HF_TOKEN", "").strip() or None
        vol_dirty = False

        base_dir = Path("/cache/q4b-base")
        base_marker = base_dir / ".download_complete.json"
        if not base_marker.is_file():
            tmp_base = Path("/cache/q4b-base-tmp")
            if tmp_base.exists():
                shutil.rmtree(tmp_base)
            tmp_base.mkdir(parents=True, exist_ok=True)
            snapshot_download(
                repo_id=BASE_MODEL_ID,
                local_dir=str(tmp_base),
                ignore_patterns=["consolidated*.safetensors"],
                token=hf_token,
            )
            if base_dir.exists():
                shutil.rmtree(base_dir)
            tmp_base.rename(base_dir)
            base_marker.write_text('{"ok": true}\n', encoding="utf-8")
            vol_dirty = True

        merged_dir = Path("/cache/q4b-grpo-v7-merged")
        marker = merged_dir / ".merge_complete.json"
        if not marker.is_file():
            tmp_merge = Path("/cache/q4b-grpo-v7-merging")
            if tmp_merge.exists():
                shutil.rmtree(tmp_merge)
            shutil.copytree(base_dir, tmp_merge)
            (tmp_merge / ".download_complete.json").unlink(missing_ok=True)
            stats = merge_lora_repos_in_place(
                tmp_merge,
                TRAINED_LORA_IDS,
                hf_token=hf_token,
                device="cpu",
                work_root=Path("/tmp/playground-merge"),
            )
            if merged_dir.exists():
                shutil.rmtree(merged_dir)
            tmp_merge.rename(merged_dir)
            marker.write_text(json.dumps({"stats": stats}, indent=2) + "\n", encoding="utf-8")
            vol_dirty = True

        if vol_dirty:
            cache_vol.commit()

        base_cmd = build_playground_vllm_cmd(
            str(base_dir),
            port=8001,
            served_model_name=BASE_MODEL_ID,
            max_model_len=8192,
            gpu_memory_utilization=0.40,
        )
        trained_cmd = build_playground_vllm_cmd(
            str(merged_dir),
            port=8002,
            served_model_name=TRAINED_MODEL_LABEL,
            max_model_len=8192,
            gpu_memory_utilization=0.40,
        )
        base_log_path = Path("/tmp/vllm-base.log")
        trained_log_path = Path("/tmp/vllm-trained.log")
        self.base_log = base_log_path.open("w", encoding="utf-8")
        self.trained_log = trained_log_path.open("w", encoding="utf-8")
        self.base_proc = subprocess.Popen(base_cmd, stdout=self.base_log, stderr=subprocess.STDOUT, text=True)
        wait_for_vllm_health("http://127.0.0.1:8001", self.base_proc, base_log_path, timeout_s=420.0)
        self.trained_proc = subprocess.Popen(trained_cmd, stdout=self.trained_log, stderr=subprocess.STDOUT, text=True)
        wait_for_vllm_health("http://127.0.0.1:8002", self.trained_proc, trained_log_path, timeout_s=420.0)

    @modal.exit()
    def shutdown(self) -> None:
        for proc in (self.base_proc, self.trained_proc):
            if proc is not None and proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
        for fh in (self.base_log, self.trained_log):
            if fh is not None:
                fh.close()

    @modal.asgi_app()
    def web(self) -> Any:
        return create_fastapi_app(
            base_url="http://127.0.0.1:8001/v1",
            trained_url="http://127.0.0.1:8002/v1",
        )
