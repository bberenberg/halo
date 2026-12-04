#!/usr/bin/env python3
"""Credit-guarded Hugging Face Jobs launcher, bundle sync, and eval downloader for Halo Wave 2B."""

from __future__ import annotations

import argparse
from collections.abc import Callable, Mapping, Sequence
import json
import os
from pathlib import Path
import shlex
import shutil
import subprocess
import sys
import tarfile
import time
from typing import Any
import urllib.error
import urllib.request

_PA_DIR = Path(__file__).resolve().parent
_COMP_DIR = _PA_DIR.parent
_REPO_ROOT = _COMP_DIR.parent
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from competition.personal_assistant.eval_api_model import resolve_optional_env_key
from competition.personal_assistant.lora_merge import MODEL_PROFILES

HF_CREDITS_URL = "https://huggingface.co/api/settings/billing/credits"
DEFAULT_MIN_USD = 8.0
DEFAULT_RUNS_BUCKET = "bberenberg/halo-runs"
DEFAULT_ARTIFACTS_BUCKET = "bberenberg/jobs-artifacts"
BUNDLE_FILENAME = "halo-checkout.tar.gz"
HOPPER_IMAGE = "public.ecr.aws/whitecircle/halo:hopper-1.3.0"
BLACKWELL_IMAGE = "public.ecr.aws/whitecircle/halo:blackwell-1.3.0"
VLLM_IMAGE = "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0"

_BUNDLE_TOP_LEVELS: tuple[str, ...] = (
    "halo",
    "competition",
    "configs",
    "scripts",
    "jinja-templates",
    "examples",
    "pyproject.toml",
)
_EXCLUDED_DIR_NAMES = frozenset({"__pycache__", ".git", ".pytest_cache", "tmp", "logs", "wandb", "outputs", "artifacts"})
_EXCLUDED_FILE_SUFFIXES = (".pyc", ".pyo", ".DS_Store")


def _default_urlopen(req: urllib.request.Request, timeout: float) -> bytes:
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        return resp.read()


def check_hf_credits(
    hf_token: str,
    *,
    min_usd: float = DEFAULT_MIN_USD,
    timeout: float = 20.0,
    fetcher: Callable[[urllib.request.Request, float], bytes] | None = None,
) -> dict[str, Any]:
    """Verify Hugging Face billing is prepaid with remaining balance >= ``min_usd``."""
    token = (hf_token or "").strip()
    if not token:
        raise RuntimeError("HF_TOKEN is required to query HF prepaid credits.")
    req = urllib.request.Request(
        HF_CREDITS_URL,
        headers={"Authorization": f"Bearer {token}", "Accept": "application/json"},
        method="GET",
    )
    read_fn = fetcher or _default_urlopen
    try:
        raw = read_fn(req, timeout)
    except urllib.error.HTTPError as exc:
        raise RuntimeError(f"HF billing credits API returned HTTP {exc.code}") from exc
    data = json.loads(raw.decode("utf-8"))
    billing_mode = str(data.get("billingMode") or "")
    balance_usd = float(data.get("balanceUsd") or 0.0)
    balances = data.get("balances")
    grant_count = len(balances) if isinstance(balances, list) else 0
    if billing_mode != "prepaid":
        raise RuntimeError(
            f"Refusing HF Job launch: billingMode={billing_mode!r}, expected 'prepaid'."
        )
    if balance_usd < float(min_usd):
        raise RuntimeError(
            f"Refusing HF Job launch: prepaid balanceUsd=${balance_usd:.2f} is below guard floor ${min_usd:.2f}."
        )
    return {
        "billing_mode": billing_mode,
        "balance_usd": round(balance_usd, 4),
        "min_usd": float(min_usd),
        "grant_count": grant_count,
    }


def _should_skip_tar_path(rel_parts: tuple[str, ...], name: str) -> bool:
    if any(part in _EXCLUDED_DIR_NAMES or part.startswith(".env") for part in rel_parts):
        return True
    if name.startswith(".env") or name.endswith(_EXCLUDED_FILE_SUFFIXES):
        return True
    return False


def build_checkout_tarball(repo_root: Path, out_path: Path) -> dict[str, Any]:
    """Archive Halo source, scripts, templates, and competition code without secrets or caches."""
    out_path.parent.mkdir(parents=True, exist_ok=True)
    added_files = 0
    t0 = time.monotonic()
    with tarfile.open(out_path, "w:gz") as tf:
        for entry_name in _BUNDLE_TOP_LEVELS:
            target = repo_root / entry_name
            if not target.exists():
                continue
            if target.is_file():
                if not _should_skip_tar_path((entry_name,), target.name):
                    tf.add(target, arcname=entry_name)
                    added_files += 1
                continue
            for root_str, dir_names, file_names in os.walk(target):
                root_path = Path(root_str)
                rel_dir = root_path.relative_to(repo_root)
                dir_names[:] = sorted(
                    d for d in dir_names if not _should_skip_tar_path((*rel_dir.parts, d), d)
                )
                for fname in sorted(file_names):
                    fpath = root_path / fname
                    rel_path = fpath.relative_to(repo_root)
                    if _should_skip_tar_path(rel_path.parts, fname):
                        continue
                    tf.add(fpath, arcname=rel_path.as_posix())
                    added_files += 1
    return {
        "archive": str(out_path),
        "files": added_files,
        "size_mb": round(out_path.stat().st_size / (1024 * 1024), 2),
        "wall_s": round(time.monotonic() - t0, 2),
    }


def resolve_sft_image(flavor: str, image_override: str = "") -> str:
    """Select Hopper or Blackwell Halo container image matching ``flavor``."""
    if image_override.strip():
        return image_override.strip()
    if flavor.startswith("rtx-pro-6000"):
        return BLACKWELL_IMAGE
    return HOPPER_IMAGE


def build_hf_job_cli_cmd(
    *,
    name: str,
    flavor: str,
    timeout: str,
    image: str,
    inner_script: str,
    runs_bucket: str = DEFAULT_RUNS_BUCKET,
    artifacts_bucket: str = DEFAULT_ARTIFACTS_BUCKET,
    env: Mapping[str, str] | None = None,
    secret_names: Sequence[str] = ("HF_TOKEN",),
    detach: bool = True,
    dry_run: bool = False,
    hf_bin: str = "hf",
) -> list[str]:
    """Construct ``hf jobs run`` invocation without embedding secret values in CLI args."""
    cmd = [hf_bin, "jobs", "run"]
    if detach and not dry_run:
        cmd.append("--detach")
    if dry_run:
        cmd.append("--dry-run")
    cmd.extend(["--name", name, "--flavor", flavor, "--timeout", timeout])
    for s_name in secret_names:
        cmd.extend(["--secrets", s_name])
    for k, v in sorted((env or {}).items()):
        cmd.extend(["-e", f"{k}={v}"])
    cmd.extend(
        [
            "-v",
            f"hf://buckets/{runs_bucket}:/outputs",
            "-v",
            f"hf://buckets/{artifacts_bucket}:/job-bundle:ro",
            image,
            "--",
            "bash",
            "-lc",
            inner_script,
        ]
    )
    return cmd


def resolve_hf_cli() -> str:
    """Resolve the modern ``hf`` CLI binary, bypassing older pyenv shims."""
    override = os.environ.get("HF_CLI", "").strip()
    if override:
        return override
    local_bin = Path.home() / ".local" / "bin" / "hf"
    if local_bin.is_file():
        return str(local_bin)
    resolved = shutil.which("hf")
    return resolved or "hf"


def _subprocess_env(hf_token: str, wc_api_key: str) -> dict[str, str]:
    sub_env = dict(os.environ)
    sub_env["HF_TOKEN"] = hf_token
    if wc_api_key:
        sub_env["WHITECIRCLE_API_KEY"] = wc_api_key
    return sub_env


def _run_hf_cli(cmd: list[str], *, sub_env: Mapping[str, str], check: bool = True) -> subprocess.CompletedProcess[str]:
    res = subprocess.run(cmd, env=dict(sub_env), check=False, capture_output=True, text=True)
    if check and res.returncode != 0:
        detail = (res.stderr or res.stdout or "").strip()
        raise RuntimeError(f"Command failed (exit {res.returncode}): {detail}")
    return res


def _sft_inner_script(config_rel: str, output_subdir: str, extra_args: Sequence[str]) -> str:
    quoted_cfg = shlex.quote(config_rel)
    override_part = f" --output_dir={shlex.quote(f'/outputs/{output_subdir}')}" if output_subdir else ""
    extra_tail = " ".join(shlex.quote(a) for a in extra_args)
    if extra_tail:
        override_part = f"{override_part} {extra_tail}"
    return (
        "set -euo pipefail\n"
        "mkdir -p /workspace /tmp/hf /tmp/hf/datasets /tmp/tmp /tmp/out /outputs\n"
        f"tar -xzf /job-bundle/{BUNDLE_FILENAME} -C /workspace\n"
        "cd /workspace\n"
        "export PYTHONPATH=/workspace\n"
        f"exec python3 -u scripts/training/sft.py {quoted_cfg}{override_part}\n"
    )


def _eval_vllm_inner_script(eval_args: Sequence[str], *, install_deps: bool = True) -> str:
    pip_step = (
        "python3 -c 'import datasets, whitecircle, pyarrow' 2>/dev/null || "
        "python3 -m pip install --no-cache-dir -q 'datasets>=3.0' 'whitecircle>=0.1.0,<0.2.0' 'pyarrow>=18.0'\n"
        if install_deps
        else ""
    )
    joined = " ".join(shlex.quote(a) for a in eval_args)
    return (
        "set -euo pipefail\n"
        "mkdir -p /workspace /tmp/hf /tmp/hf/datasets /tmp/tmp /outputs/wave2-evals\n"
        f"tar -xzf /job-bundle/{BUNDLE_FILENAME} -C /workspace\n"
        "cd /workspace\n"
        "export PYTHONPATH=/workspace\n"
        f"{pip_step}"
        f"exec python3 competition/personal_assistant/hf_eval_all.py {joined}\n"
    )


def _eval_inkling_inner_script(eval_args: Sequence[str], *, install_deps: bool = True) -> str:
    pip_step = (
        "python3 -c 'import datasets, whitecircle' 2>/dev/null || "
        "python3 -m pip install --no-cache-dir -q 'whitecircle>=0.1.0,<0.2.0'\n"
        if install_deps
        else ""
    )
    joined = " ".join(shlex.quote(a) for a in eval_args)
    return (
        "set -euo pipefail\n"
        "mkdir -p /workspace /tmp/hf /tmp/hf/datasets /tmp/tmp /outputs/wave2-evals\n"
        f"tar -xzf /job-bundle/{BUNDLE_FILENAME} -C /workspace\n"
        "cd /workspace\n"
        "export PYTHONPATH=/workspace\n"
        f"{pip_step}"
        f"exec python3 competition/personal_assistant/hf_eval_inkling.py {joined}\n"
    )


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    """Parse CLI arguments for HF Jobs bundle sync, launch, and eval retrieval."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--env-file", default=".env")
    p.add_argument("--min-usd", type=float, default=DEFAULT_MIN_USD)
    p.add_argument("--runs-bucket", default=DEFAULT_RUNS_BUCKET)
    p.add_argument("--artifacts-bucket", default=DEFAULT_ARTIFACTS_BUCKET)

    sub = p.add_subparsers(dest="cmd", required=True)

    sub.add_parser("credits", help="Verify HF prepaid billing balance meets --min-usd.")

    p_sync = sub.add_parser("sync", help="Archive Halo workspace and upload bundle to HF bucket.")
    p_sync.add_argument("--tar-path", default="/tmp/halo-checkout.tar.gz")

    p_sft = sub.add_parser("sft", help="Submit credit-guarded SFT HF Job.")
    p_sft.add_argument("--config", required=True, help="Relative config path inside Halo repo.")
    p_sft.add_argument("--name", required=True, help="HF Job name.")
    p_sft.add_argument("--flavor", default="rtx-pro-6000")
    p_sft.add_argument("--timeout", default="4h")
    p_sft.add_argument("--image", default="")
    p_sft.add_argument("--output-subdir", default="", help="Optional /outputs/<subdir> override (default keeps YAML /tmp/out/*).")
    p_sft.add_argument("--hf-home", default="/tmp/hf")
    p_sft.add_argument("--dry-run", action="store_true")
    p_sft.add_argument("extra_args", nargs="*", help="Optional trailing SFT CLI overrides.")

    p_eval = sub.add_parser("eval", help="Submit credit-guarded single-boot vLLM eval HF Job.")
    p_eval.add_argument("--model-id", required=True)
    p_eval.add_argument("--lora-id", default="")
    p_eval.add_argument("--profile", default="qwen3_5", choices=sorted(MODEL_PROFILES))
    p_eval.add_argument("--run-prefix", required=True)
    p_eval.add_argument("--name", required=True)
    p_eval.add_argument("--flavor", default="rtx-pro-6000")
    p_eval.add_argument("--timeout", default="2h")
    p_eval.add_argument("--image", default=VLLM_IMAGE)
    p_eval.add_argument("--out-dir", default="/outputs/wave2-evals")
    p_eval.add_argument("--hf-home", default="/tmp/hf")
    p_eval.add_argument("--enable-thinking", action="store_true")
    p_eval.add_argument("--run-pa720", action="store_true")
    p_eval.add_argument("--run-ood160", action="store_true")
    p_eval.add_argument("--run-external", action="store_true")
    p_eval.add_argument("--concurrency", type=int, default=24)
    p_eval.add_argument("--bfcl-workers", type=int, default=16)
    p_eval.add_argument("--mmlu-count", type=int, default=200)
    p_eval.add_argument("--wc-audit-count", type=int, default=80)
    p_eval.add_argument("--max-episodes", type=int, default=0)
    p_eval.add_argument("--dry-run", action="store_true")

    p_ink = sub.add_parser("eval-inkling", help="Submit credit-guarded single-boot Inkling-2-Mini eval HF Job.")
    p_ink.add_argument("--model-id", default="thinkingmachines/Inkling-2-Mini")
    p_ink.add_argument("--lora-id", default="")
    p_ink.add_argument("--run-prefix", required=True)
    p_ink.add_argument("--name", required=True)
    p_ink.add_argument("--flavor", default="h200")
    p_ink.add_argument("--timeout", default="3h")
    p_ink.add_argument("--image", default=HOPPER_IMAGE)
    p_ink.add_argument("--out-dir", default="/outputs/wave2-evals")
    p_ink.add_argument("--hf-home", default="/tmp/hf")
    p_ink.add_argument("--run-pa720", action="store_true")
    p_ink.add_argument("--run-ood160", action="store_true")
    p_ink.add_argument("--batch-size", type=int, default=8)
    p_ink.add_argument("--mmlu-count", type=int, default=200)
    p_ink.add_argument("--wc-audit-count", type=int, default=80)
    p_ink.add_argument("--max-episodes", type=int, default=0)
    p_ink.add_argument("--dry-run", action="store_true")

    p_pull = sub.add_parser("pull-evals", help="Sync /wave2-evals from runs bucket to local /tmp/halo-evals.")
    p_pull.add_argument("--local-dir", default="/tmp/halo-evals")
    p_pull.add_argument("--remote-prefix", default="wave2-evals")

    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    """Run credit checks, workspace bundle sync, HF job submission, or eval download."""
    args = parse_args(argv)
    env_file = Path(args.env_file) if args.env_file else None
    hf_token = resolve_optional_env_key("HF_TOKEN", env_file)
    wc_api_key = resolve_optional_env_key("WHITECIRCLE_API_KEY", env_file)
    sub_env = _subprocess_env(hf_token, wc_api_key)
    hf_bin = resolve_hf_cli()

    if args.cmd == "credits":
        info = check_hf_credits(hf_token, min_usd=args.min_usd)
        print(json.dumps(info, indent=2, sort_keys=True))
        return

    if args.cmd == "sync":
        tar_path = Path(args.tar_path)
        stats = build_checkout_tarball(_REPO_ROOT, tar_path)
        dest = f"hf://buckets/{args.artifacts_bucket}/{BUNDLE_FILENAME}"
        _run_hf_cli([hf_bin, "buckets", "cp", str(tar_path), dest], sub_env=sub_env)
        stats["bucket_url"] = dest
        print(json.dumps(stats, indent=2, sort_keys=True))
        return

    if args.cmd == "pull-evals":
        local_dir = Path(args.local_dir)
        local_dir.mkdir(parents=True, exist_ok=True)
        src = f"hf://buckets/{args.runs_bucket}/{args.remote_prefix.strip('/')}"
        res = _run_hf_cli([hf_bin, "buckets", "sync", src, str(local_dir)], sub_env=sub_env)
        print(json.dumps({"src": src, "local_dir": str(local_dir), "stdout": res.stdout.strip()}, indent=2))
        return

    credit_info = check_hf_credits(hf_token, min_usd=args.min_usd)

    if args.cmd == "sft":
        image = resolve_sft_image(args.flavor, args.image)
        inner = _sft_inner_script(args.config, args.output_subdir, args.extra_args)
        env = {
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": args.hf_home,
            "PYTHONUNBUFFERED": "1",
            "TOKENIZERS_PARALLELISM": "false",
        }
        secrets = ["HF_TOKEN"]
    elif args.cmd == "eval":
        image = args.image
        eval_args = [
            "--model-id",
            args.model_id,
            "--profile",
            args.profile,
            "--run-prefix",
            args.run_prefix,
            "--out-dir",
            args.out_dir,
            "--concurrency",
            str(args.concurrency),
            "--bfcl-workers",
            str(args.bfcl_workers),
            "--mmlu-count",
            str(args.mmlu_count),
            "--wc-audit-count",
            str(args.wc_audit_count),
            "--max-episodes",
            str(args.max_episodes),
        ]
        if args.lora_id:
            eval_args.extend(["--lora-id", args.lora_id])
        if args.enable_thinking:
            eval_args.append("--enable-thinking")
        if args.run_pa720:
            eval_args.append("--run-pa720")
        if args.run_ood160:
            eval_args.append("--run-ood160")
        if args.run_external:
            eval_args.append("--run-external")
        inner = _eval_vllm_inner_script(eval_args)
        env = {
            "HF_HOME": args.hf_home,
            "PYTHONUNBUFFERED": "1",
            "TOKENIZERS_PARALLELISM": "false",
        }
        secrets = ["HF_TOKEN", *(["WHITECIRCLE_API_KEY"] if wc_api_key else [])]
    elif args.cmd == "eval-inkling":
        image = args.image
        ink_args = [
            "--model-id",
            args.model_id,
            "--run-prefix",
            args.run_prefix,
            "--out-dir",
            args.out_dir,
            "--batch-size",
            str(args.batch_size),
            "--mmlu-count",
            str(args.mmlu_count),
            "--wc-audit-count",
            str(args.wc_audit_count),
            "--max-episodes",
            str(args.max_episodes),
        ]
        if args.lora_id:
            ink_args.extend(["--lora-id", args.lora_id])
        if args.run_pa720:
            ink_args.append("--run-pa720")
        if args.run_ood160:
            ink_args.append("--run-ood160")
        inner = _eval_inkling_inner_script(ink_args)
        env = {
            "PYTORCH_CUDA_ALLOC_CONF": "expandable_segments:True",
            "HF_HOME": args.hf_home,
            "PYTHONUNBUFFERED": "1",
            "TOKENIZERS_PARALLELISM": "false",
        }
        secrets = ["HF_TOKEN", *(["WHITECIRCLE_API_KEY"] if wc_api_key else [])]
    else:
        raise ValueError(f"Unsupported command: {args.cmd}")

    cli_cmd = build_hf_job_cli_cmd(
        name=args.name,
        flavor=args.flavor,
        timeout=args.timeout,
        image=image,
        inner_script=inner,
        runs_bucket=args.runs_bucket,
        artifacts_bucket=args.artifacts_bucket,
        env=env,
        secret_names=secrets,
        detach=True,
        dry_run=args.dry_run,
        hf_bin=hf_bin,
    )
    proc = _run_hf_cli(cli_cmd, sub_env=sub_env)
    print(
        json.dumps(
            {
                "credits": credit_info,
                "name": args.name,
                "flavor": args.flavor,
                "image": image,
                "stdout": proc.stdout.strip(),
            },
            indent=2,
            sort_keys=True,
        )
    )


if __name__ == "__main__":
    main()
