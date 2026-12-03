#!/usr/bin/env python3
"""Modal cloud 4-bit MLX quantization and private Hub upload (zero local Mac disk usage)."""

from __future__ import annotations

import json
import os
from pathlib import Path
import shutil
import sys
from typing import Any

import modal

_PA_DIR = Path(__file__).resolve().parent
_COMP_DIR = _PA_DIR.parent
_REPO_ROOT = _COMP_DIR.parent

if Path("/app/competition").is_dir() and "/app" not in sys.path:
    sys.path.insert(0, "/app")
elif str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from competition.personal_assistant.lora_merge import merge_lora_repos_in_place, parse_lora_ids

app = modal.App("halo-pa-mlx-quant")

mlx_image = (
    modal.Image.debian_slim(python_version="3.12")
    .env({"HF_HOME": "/tmp/hf", "TOKENIZERS_PARALLELISM": "false"})
    .run_commands(
        "python3 -m pip install --no-cache-dir "
        "'mlx[cpu]==0.32.5' 'mlx-lm==0.32.2' 'transformers==5.24.1' "
        "'torch>=2.5' 'safetensors>=0.4' 'huggingface_hub>=0.28' 'sentencepiece' 'protobuf'",
    )
    .add_local_dir(str(_COMP_DIR), "/app/competition", ignore=["__pycache__", "*.pyc"])
)


@app.function(
    image=mlx_image,
    cpu=8,
    memory=49152,
    ephemeral_disk=524288,
    max_containers=1,
    single_use_containers=True,
    retries=0,
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=40 * 60,
)
def smoke_check() -> dict[str, Any]:
    """Verify mlx[cpu] + mlx_lm convert availability inside the Modal Linux container."""
    import mlx.core as mx
    import mlx_lm
    import transformers

    return {
        "ok": True,
        "mlx": getattr(mx, "__version__", "unknown"),
        "mlx_lm": getattr(mlx_lm, "__version__", "unknown"),
        "transformers": getattr(transformers, "__version__", "unknown"),
        "default_device": str(mx.default_device()),
    }


@app.function(
    image=mlx_image,
    cpu=16,
    memory=65536,
    ephemeral_disk=524288,
    max_containers=1,
    single_use_containers=True,
    retries=0,
    secrets=[modal.Secret.from_name("huggingface-secret")],
    timeout=45 * 60,
)
def quantize_to_mlx_4bit(
    model_id: str,
    upload_repo: str,
    lora_id: str = "",
    q_bits: int = 4,
    q_group_size: int = 64,
) -> dict[str, Any]:
    """Download BF16 model (+ optional sequential LoRAs), quantize to MLX 4-bit, and upload privately."""
    if "/app" not in sys.path:
        sys.path.insert(0, "/app")
    from huggingface_hub import HfApi, snapshot_download
    from mlx_lm import convert

    hf_token = os.environ.get("HF_TOKEN")
    parsed_loras = parse_lora_ids(lora_id)
    src_arg = model_id
    merge_stats: list[dict[str, Any]] | None = None

    if parsed_loras:
        merged_dir = Path("/tmp/mlx-src-merged")
        if merged_dir.exists():
            shutil.rmtree(merged_dir)
        snapshot_download(
            repo_id=model_id,
            local_dir=str(merged_dir),
            ignore_patterns=["consolidated*.safetensors"],
            token=hf_token,
        )
        merge_stats = merge_lora_repos_in_place(
            merged_dir, parsed_loras, hf_token=hf_token, device="cpu", work_root=Path("/tmp")
        )
        src_arg = str(merged_dir)

    out_dir = Path("/tmp/mlx-out-4bit")
    if out_dir.exists():
        shutil.rmtree(out_dir)

    convert(
        hf_path=src_arg,
        mlx_path=str(out_dir),
        quantize=True,
        q_bits=q_bits,
        q_group_size=q_group_size,
    )

    files = [{"name": p.name, "bytes": p.stat().st_size} for p in sorted(out_dir.iterdir()) if p.is_file()]
    total_bytes = sum(f["bytes"] for f in files)

    api = HfApi(token=hf_token)
    api.create_repo(upload_repo, repo_type="model", private=True, exist_ok=True)
    res = api.upload_folder(
        repo_id=upload_repo,
        repo_type="model",
        folder_path=str(out_dir),
        commit_message=f"Upload {q_bits}-bit MLX (gs={q_group_size}) conversion of {model_id}",
    )

    return {
        "model_id": model_id,
        "lora_ids": parsed_loras,
        "merge_stats": merge_stats,
        "upload_repo": upload_repo,
        "q_bits": q_bits,
        "q_group_size": q_group_size,
        "total_gb": round(total_bytes / 1e9, 3),
        "file_count": len(files),
        "files": files,
        "commit_url": str(res.commit_url),
    }


@app.local_entrypoint()
def main(
    model_id: str = "",
    upload_repo: str = "",
    lora_id: str = "",
    q_bits: int = 4,
    q_group_size: int = 64,
    out: str = "",
    smoke_only: bool = False,
) -> None:
    if smoke_only:
        print(json.dumps(smoke_check.remote(), indent=2, sort_keys=True))
        return
    if not model_id or not upload_repo:
        raise ValueError("--model-id and --upload-repo are required unless --smoke-only is set")
    report = quantize_to_mlx_4bit.remote(
        model_id=model_id,
        upload_repo=upload_repo,
        lora_id=lora_id,
        q_bits=q_bits,
        q_group_size=q_group_size,
    )
    if out:
        out_path = Path(out)
        out_path.parent.mkdir(parents=True, exist_ok=True)
        out_path.write_text(json.dumps(report, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    print(json.dumps(report, indent=2, sort_keys=True))
