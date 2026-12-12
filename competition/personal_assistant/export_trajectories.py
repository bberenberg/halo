#!/usr/bin/env python3
"""Secret-scrubbing agent trajectory archive exporter for Halo submission manifests."""

from __future__ import annotations

import argparse
import gzip
import io
import json
import re
import sys
import tarfile
import tempfile
from pathlib import Path
from typing import Any

MAX_TRAJECTORY_ARCHIVE_BYTES = 10 * 1024 * 1024

_HIGH_RISK_PATTERNS: tuple[tuple[str, re.Pattern[str], str], ...] = (
    (
        "signed_token",
        re.compile(r"eyJ[A-Za-z0-9_-]{4,}\.[A-Za-z0-9_-]{4,}\.[A-Za-z0-9_-]{4,}"),
        "[REDACTED_SIGNED_TOKEN]",
    ),
    ("home_path", re.compile(r"/(?:Users|home)/[A-Za-z0-9_.-]+"), "~"),
    ("private_host", re.compile(r"(?i)\b[a-z0-9-]+(?:\.[a-z0-9-]+)*\.(?:local|internal)\b"), "[REDACTED_HOST]"),
    ("hf_token", re.compile(r"\bhf_[A-Za-z0-9]{10,}\b"), "[REDACTED_HF_TOKEN]"),
    ("daytona_key", re.compile(r"\bdtn_[A-Za-z0-9]{10,}\b"), "[REDACTED_DAYTONA_KEY]"),
    ("whitecircle_key", re.compile(r"\bwc_[A-Za-z0-9_-]{10,}\b"), "[REDACTED_WC_KEY]"),
    ("openai_or_api_key", re.compile(r"\bsk-[A-Za-z0-9_-]{12,}\b"), "[REDACTED_API_KEY]"),
    ("groq_key", re.compile(r"\bgsk_[A-Za-z0-9]{12,}\b"), "[REDACTED_GROQ_KEY]"),
    ("cloudflare_token", re.compile(r"\bcfat_[A-Za-z0-9]{10,}\b"), "[REDACTED_CF_TOKEN]"),
    ("tavily_key", re.compile(r"\btvly-[A-Za-z0-9_-]{10,}\b"), "[REDACTED_TAVILY_KEY]"),
    ("tml_key", re.compile(r"\btml-[A-Za-z0-9_-]{10,}\b"), "[REDACTED_TML_KEY]"),
    ("google_api_key", re.compile(r"\bAIza[0-9A-Za-z_-]{16,}\b"), "[REDACTED_GOOGLE_KEY]"),
    ("github_pat", re.compile(r"\b(?:ghp|gho|ghu|ghs)_[A-Za-z0-9]{16,}\b"), "[REDACTED_GH_TOKEN]"),
    ("github_fine_pat", re.compile(r"\bgithub_pat_[A-Za-z0-9_]{16,}\b"), "[REDACTED_GH_PAT]"),
    ("aws_access_key", re.compile(r"\bAKIA[0-9A-Z]{16}\b"), "[REDACTED_AWS_KEY]"),
    ("aws_arn_acct", re.compile(r"(arn:aws:[a-z0-9-]+:[a-z0-9-]*:)(\d{12})(:)"), r"\1[REDACTED_ACCT]\3"),
    ("ecr_host", re.compile(r"(?:\d{12}\.)?dkr\.ecr\.[a-z0-9-]+\.amazonaws\.com"), "[REDACTED_ECR_HOST]"),
    ("aws_acct_bucket_hint", re.compile(r"(?i)(account(?:_id|\s*id)?['\":=\s]+)\d{12}\b"), r"\1[REDACTED_ACCT]"),
    (
        "bearer_header",
        re.compile(r"(?i)(authorization['\":=\s]+bearer\s+|bearer\s+)[A-Za-z0-9._-]{16,}"),
        r"\1[REDACTED_BEARER]",
    ),
    (
        "email_address",
        re.compile(
            r"\b[A-Za-z0-9._%+-]+@(?!plan\.example\b|redwoodops\.example\b|slatebench\.example\b|users\.noreply\.github\.com\b)[A-Za-z0-9.-]+\.[A-Za-z]{2,}\b"
        ),
        "[REDACTED_EMAIL]",
    ),
)


def collect_env_secrets(env_path: Path | None) -> list[str]:
    """Load non-empty secret values (len >= 6) from ``env_path`` without exposing key names."""
    if env_path is None or not env_path.is_file():
        return []
    secrets: list[str] = []
    for raw_line in env_path.read_text(encoding="utf-8", errors="replace").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        _, val = line.split("=", 1)
        cleaned = val.strip().strip('"').strip("'")
        if len(cleaned) >= 6:
            secrets.append(cleaned)
    return sorted(set(secrets), key=len, reverse=True)


def redact_text(text: str, env_secrets: list[str] | tuple[str, ...] = ()) -> str:
    """Scrub exact env values and secret token/account patterns from ``text``."""
    out = text
    for sec in sorted({s for s in env_secrets if len(s) >= 6}, key=len, reverse=True):
        out = out.replace(sec, "[REDACTED_ENV_SECRET]")
    for _name, pattern, repl in _HIGH_RISK_PATTERNS:
        out = pattern.sub(repl, out)
    return out


def scan_for_secrets(text: str, env_secrets: list[str] | tuple[str, ...] = ()) -> dict[str, int]:
    """Return counts of any remaining unredacted secret literals or patterns in ``text``."""
    hits: dict[str, int] = {}
    env_hits = sum(text.count(sec) for sec in {s for s in env_secrets if len(s) >= 6})
    if env_hits:
        hits["env_literals"] = env_hits
    for name, pattern, _repl in _HIGH_RISK_PATTERNS:
        matches = pattern.findall(text)
        if matches:
            hits[name] = len(matches)
    return hits


def verify_clean_archive(
    archive_path: Path,
    env_secrets: list[str] | tuple[str, ...] = (),
    *,
    max_bytes: int = MAX_TRAJECTORY_ARCHIVE_BYTES,
) -> dict[str, Any]:
    """Verify ``archive_path`` is <= ``max_bytes`` and contains zero residual secrets."""
    if not archive_path.is_file():
        raise FileNotFoundError(f"Missing trajectory archive: {archive_path}")
    size_bytes = archive_path.stat().st_size
    if size_bytes > max_bytes:
        raise ValueError(f"Trajectory archive {archive_path} is {size_bytes} bytes (limit {max_bytes})")

    members: list[dict[str, Any]] = []
    with tarfile.open(archive_path, "r:gz") as tf:
        seen = set()
        for member in tf.getmembers():
            path = Path(member.name)
            if path.is_absolute() or ".." in path.parts or path in seen or not (member.isdir() or member.isfile()):
                raise ValueError("Invalid trajectory member")
            seen.add(path)
            metadata = [member.name, member.uname, member.gname, *member.pax_headers.values()]
            if scan_for_secrets("\n".join(metadata), env_secrets):
                raise ValueError("Sensitive trajectory metadata")
            if member.isdir():
                continue
            fsrc = tf.extractfile(member)
            if fsrc is None:
                continue
            content = fsrc.read().decode("utf-8", errors="replace")
            hits = scan_for_secrets(content, env_secrets)
            if hits:
                raise ValueError(f"Residual secrets detected in {member.name}: {hits}")
            members.append(
                {
                    "name": member.name,
                    "bytes": len(content.encode("utf-8")),
                    "lines": content.count("\n"),
                    "hits": hits,
                }
            )
    if not members:
        raise ValueError(f"No files inside trajectory archive {archive_path}")
    return {
        "archive": str(archive_path),
        "tar_gz_bytes": size_bytes,
        "members": members,
    }


def export_scrubbed_trajectories(
    *,
    transcript_path: Path,
    env_path: Path | None = None,
    out_archive: Path,
    arcname: str = "trajectories/agent-session-halo.jsonl",
) -> dict[str, Any]:
    """Read ``transcript_path``, redact all secrets/emails/account IDs, pack ``out_archive``, and verify."""
    if not transcript_path.is_file():
        raise FileNotFoundError(f"Missing transcript file: {transcript_path}")
    if transcript_path.resolve() == out_archive.resolve():
        raise ValueError("Input and output paths must differ")
    raw = transcript_path.read_text(encoding="utf-8", errors="replace")
    env_secrets = collect_env_secrets(env_path)
    redacted = redact_text(raw, env_secrets)
    pre_hits = scan_for_secrets(redacted, env_secrets)
    if pre_hits:
        raise ValueError(f"Post-redaction scan found remaining hits: {pre_hits}")

    out_archive.parent.mkdir(parents=True, exist_ok=True)
    payload = redacted.encode("utf-8")
    member = tarfile.TarInfo(arcname)
    member.size = len(payload)
    with tempfile.TemporaryDirectory(dir=out_archive.parent) as temp:
        staged = Path(temp) / "verified.tar.gz"
        with (
            staged.open("wb") as output,
            gzip.GzipFile(filename="", mode="wb", mtime=0, fileobj=output) as stream,
            tarfile.open(fileobj=stream, mode="w") as tf,
        ):
            tf.addfile(member, io.BytesIO(payload))
        stats = verify_clean_archive(staged, env_secrets)
        staged.replace(out_archive)
    stats["archive"] = str(out_archive)
    stats["raw_bytes"] = len(raw.encode("utf-8"))
    return stats


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--transcript", required=True)
    p.add_argument("--env-file", default=".env")
    p.add_argument("--out", default="competition/trajectories.tar.gz")
    return p.parse_args(argv)


def main(argv: list[str] | None = None) -> None:
    args = parse_args(argv)
    env_path = Path(args.env_file) if args.env_file else None
    report = export_scrubbed_trajectories(
        transcript_path=Path(args.transcript),
        env_path=env_path,
        out_archive=Path(args.out),
    )
    sys.stdout.write(json.dumps(report, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
