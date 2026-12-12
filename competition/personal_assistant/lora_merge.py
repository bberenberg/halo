#!/usr/bin/env python3
"""Modal-free streaming safetensors LoRA merge and vLLM command profile helpers."""

from __future__ import annotations

import argparse
from collections.abc import Mapping, Sequence
import json
import math
import os
from pathlib import Path
import re
import shutil
from typing import Any

MODEL_PROFILES: dict[str, dict[str, Any]] = {
    "qwen3_5": {
        "gpu": "H100",
        "tool_call_parser": "qwen3_xml",
        "chat_template": "/app/qwen3.5-native.jinja",
        "reasoning_parser": None,
        "always_reasoning_parser": False,
        "extra_args": (),
    },
    "gemma4": {
        "gpu": "H200",
        "tool_call_parser": "gemma4",
        "chat_template": None,
        "reasoning_parser": "gemma4",
        "always_reasoning_parser": False,
        "extra_args": ("--moe-backend", "triton"),
    },
    "gemma4_dense": {
        "gpu": "H100",
        "tool_call_parser": "gemma4",
        "chat_template": None,
        "reasoning_parser": "gemma4",
        "always_reasoning_parser": False,
        "extra_args": (),
    },
    "nemotron_h": {
        "gpu": "H200",
        "tool_call_parser": "qwen3_coder",
        "chat_template": None,
        "reasoning_parser": "nemotron_v3",
        "always_reasoning_parser": False,
        "extra_args": ("--mamba-ssm-cache-dtype", "float32"),
    },
    "ministral3": {
        "gpu": "H100",
        "tool_call_parser": "mistral",
        "chat_template": None,
        "reasoning_parser": None,
        "always_reasoning_parser": False,
        "extra_args": ("--config-format", "hf", "--load-format", "safetensors", "--tokenizer-mode", "hf"),
    },
    "muse_glimmer": {
        "gpu": "H200",
        "tool_call_parser": "muse_glimmer",
        "chat_template": "/app/muse-glimmer-reasoning-effort.jinja",
        "reasoning_parser": "muse_glimmer",
        "always_reasoning_parser": True,
        "chat_template_kwargs_off": {"reasoning_effort": "low"},
        "chat_template_kwargs_on": {"reasoning_effort": "high"},
        "extra_args": (),
    },
    "gpt_oss": {
        "gpu": "H200",
        "tool_call_parser": "gpt_oss_text",
        "chat_template": "/app/gpt-oss-harmony.jinja",
        "reasoning_parser": "openai_gptoss",
        "always_reasoning_parser": True,
        "chat_template_kwargs_off": {"reasoning_effort": "low"},
        "chat_template_kwargs_on": {"reasoning_effort": "high"},
        "stop_tokens": ("<|call|>",),
        "extra_args": (
            "--tool-parser-plugin",
            "/opt/gpt_oss_text_tool_parser.py",
            "--reasoning-parser-plugin",
            "/opt/gpt_oss_reasoning_parser.py",
        ),
    },
}

_TOKENIZER_SIDECAR_FILES: tuple[str, ...] = (
    "chat_template.jinja",
    "tokenizer_config.json",
    "tokenizer.json",
    "processor_config.json",
    "special_tokens_map.json",
)


def parse_lora_ids(lora_id: str) -> list[str]:
    """Parse a comma-separated LoRA Hub repo string into stripped non-empty IDs."""
    return [part.strip() for part in (lora_id or "").split(",") if part.strip()]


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
    candidates: list[str] = []
    if target.startswith("model."):
        candidates.append("backbone." + target[len("model.") :])
        if not target.startswith("model.language_model."):
            candidates.append("model.language_model." + target[len("model.") :])
    if target.startswith("model.language_model."):
        candidates.append("language_model.model." + target[len("model.language_model.") :])
    elif target.startswith("language_model.") and not target.startswith("language_model.model."):
        candidates.append("language_model.model." + target[len("language_model.") :])
    for cand in candidates:
        if cand in weight_map:
            return cand
    raise ValueError(f"Unresolved LoRA adapter target for {adapter_key!r} (tried {[target, *candidates]!r})")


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


def split_adapter_revision(spec: str) -> tuple[str, str | None]:
    repo, sep, revision = spec.partition("@")
    if sep and (not repo or not re.fullmatch("[0-9a-f]{40}", revision)):
        raise ValueError("Expected a Hub repository followed by @ and a full commit SHA")
    return repo, revision or None


def merge_lora_repos_in_place(
    base_dir: Path,
    lora_ids: Sequence[str],
    *,
    hf_token: str | None = None,
    device: str = "cuda",
    work_root: Path = Path("/tmp"),
) -> list[dict[str, Any]]:
    """Fold each local directory or Hub LoRA repo in order in-place into ``base_dir``."""
    results: list[dict[str, Any]] = []
    for idx, repo_id in enumerate(lora_ids):
        local_candidate = Path(repo_id)
        if local_candidate.is_dir():
            stats = merge_lora_directory_in_place(base_dir, local_candidate, device=device)
        else:
            from huggingface_hub import snapshot_download

            adapter_dir = work_root / f"lora-adapter-{idx}"
            if adapter_dir.exists():
                shutil.rmtree(adapter_dir)
            repo, revision = split_adapter_revision(repo_id)
            snapshot_download(repo_id=repo, revision=revision, local_dir=str(adapter_dir), token=hf_token or None)
            stats = merge_lora_directory_in_place(base_dir, adapter_dir, device=device)
        stats["lora_id"] = repo_id
        results.append(stats)
    return results


def _resolve_chat_template(path_spec: str) -> str:
    """Resolve container chat-template paths to the repository copy when running outside Modal."""
    if Path(path_spec).is_file():
        return path_spec
    templates_root = Path(__file__).resolve().parents[2] / "jinja-templates"
    fname = Path(path_spec).name
    for subdir in ("qwen3", "muse-glimmer", "gpt-oss"):
        repo_candidate = templates_root / subdir / fname
        if repo_candidate.is_file():
            return str(repo_candidate)
    return path_spec


def build_chat_request_overrides(profile: str = "qwen3_5", enable_thinking: bool = False) -> dict[str, Any]:
    """Return OpenAI ``/chat/completions`` request overrides (reasoning kwargs and stops) for a profile."""
    if profile not in MODEL_PROFILES:
        raise ValueError(
            f"Unknown model profile {profile!r}. Supported: {sorted(MODEL_PROFILES)}"
        )
    spec = MODEL_PROFILES[profile]
    overrides: dict[str, Any] = {}
    if "chat_template_kwargs_off" in spec or "chat_template_kwargs_on" in spec:
        key = "chat_template_kwargs_on" if enable_thinking else "chat_template_kwargs_off"
        overrides["chat_template_kwargs"] = dict(spec.get(key) or {})
    else:
        overrides["chat_template_kwargs"] = {"enable_thinking": bool(enable_thinking)}
    stop_tokens = spec.get("stop_tokens")
    if stop_tokens:
        overrides["stop"] = list(stop_tokens)
    return overrides


def build_vllm_cmd(
    model_id: str,
    *,
    profile: str = "qwen3_5",
    enable_thinking: bool = False,
    served_model_name: str | None = None,
    tensor_parallel_size: int = 1,
    max_model_len: int = 16384,
) -> list[str]:
    """Build the ``vllm serve`` CLI invocation for a supported model profile."""
    if profile not in MODEL_PROFILES:
        raise ValueError(
            f"Unknown model profile {profile!r}. Supported: {sorted(MODEL_PROFILES)}"
        )
    if tensor_parallel_size < 1:
        raise ValueError(f"tensor_parallel_size must be >= 1, got {tensor_parallel_size}")
    if max_model_len < 1024:
        raise ValueError(f"max_model_len must be >= 1024, got {max_model_len}")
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
        cmd.extend(["--chat-template", _resolve_chat_template(str(spec["chat_template"]))])
    if spec["reasoning_parser"] and (enable_thinking or spec.get("always_reasoning_parser")):
        cmd.extend(["--reasoning-parser", str(spec["reasoning_parser"])])
    cmd.extend(str(arg) for arg in spec["extra_args"])
    if tensor_parallel_size > 1:
        cmd.extend(["--tensor-parallel-size", str(tensor_parallel_size)])
    cmd.extend(
        [
            "--max-model-len",
            str(max_model_len),
            "--gpu-memory-utilization",
            "0.88",
            "--enable-prefix-caching",
        ]
    )
    return cmd


def _copy_local_base_dir(src_dir: Path, out_dir: Path) -> None:
    """Copy a local HuggingFace checkpoint directory into ``out_dir``, skipping consolidated shards."""
    for item in src_dir.iterdir():
        if item.name.startswith(".") or (
            item.name.startswith("consolidated") and item.name.endswith(".safetensors")
        ):
            continue
        dest = out_dir / item.name
        if item.is_dir():
            shutil.copytree(item, dest, dirs_exist_ok=True)
        else:
            shutil.copy2(item, dest)


def main() -> None:
    parser = argparse.ArgumentParser(description="Load base checkpoint and fold comma-separated LoRA adapters.")
    parser.add_argument("--base-id", required=True, help="Base HuggingFace model ID or local model directory.")
    parser.add_argument("--lora-id", required=True, help="Comma-separated LoRA Hub repo IDs or local adapter dirs.")
    parser.add_argument("--out-dir", required=True, help="Local output directory for merged checkpoint.")
    parser.add_argument("--device", default="auto", help="Torch merge device (auto, cuda, or cpu).")
    args = parser.parse_args()

    import torch

    device = args.device
    if device == "auto":
        device = "cuda" if torch.cuda.is_available() else "cpu"
    elif device == "cuda" and not torch.cuda.is_available():
        device = "cpu"

    hf_token = os.environ.get("HF_TOKEN", "").strip() or None
    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    local_base = Path(args.base_id)
    if local_base.is_dir():
        _copy_local_base_dir(local_base, out_dir)
    else:
        from huggingface_hub import snapshot_download

        snapshot_download(
            repo_id=args.base_id,
            revision=os.environ.get('HALO_PA_BASE_REVISION') or None,
            local_dir=str(out_dir),
            ignore_patterns=["consolidated*.safetensors"],
            token=hf_token,
        )
    lora_ids = parse_lora_ids(args.lora_id)
    if not lora_ids:
        raise ValueError("--lora-id must contain at least one repo ID or directory")
    merges = merge_lora_repos_in_place(
        out_dir,
        lora_ids,
        hf_token=hf_token,
        device=device,
        work_root=out_dir.parent,
    )
    print(json.dumps({"base_id": args.base_id, "out_dir": str(out_dir), "device": device, "merges": merges}, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
