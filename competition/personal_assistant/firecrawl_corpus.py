#!/usr/bin/env python3
"""Firecrawl v2 corpus collector for grounded non-personal reference and replay data."""

import argparse
from datetime import datetime, timezone
import hashlib
import json
import os
from pathlib import Path
import re
import sys
import time
from typing import Any
import urllib.error
import urllib.request

DEFAULT_API_BASE = "https://api.firecrawl.dev"
_CONTROL_CHARS_RE = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
_BLANK_LINES_RE = re.compile(r"\n{3,}")

DEFAULT_GROUNDING_PACK: tuple[str, ...] = (
    "IANA timezone database latest release changelog 2026",
    "RFC 3339 ISO 8601 datetime timezone offset specification",
    "RFC 8058 one-click email List-Unsubscribe header specification",
    "iCalendar RFC 5545 recurrence rule RRULE overview",
)

EXPANDED_GROUNDING_PACK: tuple[str, ...] = (
    "CalDAV RFC 4791 calendaring extensions WebDAV specification",
    "CardDAV RFC 6352 vCard contacts access protocol overview",
    "RFC 5322 Internet Message Format headers In-Reply-To References threading",
    "RFC 6376 DKIM DomainKeys Identified Mail email authentication",
    "RFC 7489 DMARC email policy reporting specification",
    "RFC 7208 Sender Policy Framework SPF email authentication",
    "OWASP LLM Prompt Injection Prevention Cheat Sheet",
    "JMAP Mail RFC 8621 modern email synchronization protocol",
    "ISO 8601 duration format P1Y2M3DT4H5M6S repeating intervals",
    "JSON Schema Draft 2020-12 tool function parameters validation",
    "iCalendar VTIMEZONE DAYLIGHT STANDARD DST transition rules",
    "vCard RFC 6350 contact properties FN EMAIL TEL BDAY",
    "MIME multipart email attachments Content-Disposition filename RFC 2183",
    "OAuth 2.0 least privilege scopes read-only vs write permissions",
    "RFC 7464 JSON Text Sequences NDJSON streaming format",
    "Unicode normalization NFC NFKC security considerations identifiers",
)


def load_env_file(path: Path) -> dict[str, str]:
    """Load key=value pairs from a local .env file without mutating process environment."""
    values: dict[str, str] = {}
    if not path.exists():
        return values
    for raw in path.read_text(encoding="utf-8").splitlines():
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        k, v = line.split("=", 1)
        values[k.strip()] = v.strip().strip('"').strip("'")
    return values


def resolve_firecrawl_key(env_file: Path | None = None) -> str:
    """Resolve FIRECRAWL_API_KEY from environment first, then optional .env file."""
    key = os.environ.get("FIRECRAWL_API_KEY", "").strip()
    if key:
        return key
    if env_file is not None:
        key = load_env_file(env_file).get("FIRECRAWL_API_KEY", "").strip()
    if not key:
        raise RuntimeError("FIRECRAWL_API_KEY is unset; export it or pass --env-file.")
    return key


def build_search_payload(query: str, *, limit: int = 3, scrape_markdown: bool = True) -> dict[str, Any]:
    """Build a Firecrawl POST /v2/search request payload."""
    payload: dict[str, Any] = {"query": query, "limit": limit}
    if scrape_markdown:
        payload["scrapeOptions"] = {"formats": ["markdown"]}
    return payload


def build_scrape_payload(
    url: str | None = None,
    *,
    formats: tuple[str, ...] = ("markdown",),
    alexandria: dict[str, Any] | None = None,
) -> dict[str, Any]:
    """Build a Firecrawl POST /v2/scrape request payload (with optional Alexandria config)."""
    payload: dict[str, Any] = {"formats": list(formats)}
    if url:
        payload["url"] = url
    if alexandria is not None:
        payload["alexandria"] = alexandria
    return payload


def _retry_sleep_seconds(err_text: str, headers: Any, attempt: int) -> float:
    """Compute bounded retry delay from Firecrawl body/headers or linear backoff."""
    try:
        parsed = json.loads(err_text)
        if isinstance(parsed, dict) and parsed.get("retry_after_seconds") is not None:
            return max(2.0, min(75.0, float(parsed["retry_after_seconds"])))
    except (ValueError, TypeError):
        pass
    if headers:
        raw_ra = headers.get("Retry-After") or headers.get("retry-after")
        if raw_ra:
            try:
                return max(2.0, min(75.0, float(str(raw_ra).rstrip("s"))))
            except ValueError:
                pass
    return min(60.0, 5.0 * (attempt + 1))


def _post_json(
    url: str,
    payload: dict[str, Any],
    api_key: str,
    *,
    timeout: float = 45.0,
    max_retries: int = 4,
) -> dict[str, Any]:
    body = json.dumps(payload).encode("utf-8")
    for attempt in range(max_retries + 1):
        req = urllib.request.Request(
            url,
            data=body,
            headers={
                "Authorization": f"Bearer {api_key}",
                "Content-Type": "application/json",
                "Accept": "application/json",
                "User-Agent": "halo-personal-assistant-collector/1.0",
            },
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=timeout) as resp:
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as exc:
            err_text = exc.read().decode("utf-8", errors="replace")[:400]
            if exc.code in (429, 500, 502, 503, 504) and attempt < max_retries:
                delay = _retry_sleep_seconds(err_text, exc.headers, attempt)
                sys.stderr.write(f"[firecrawl] HTTP {exc.code}; sleeping {delay:.1f}s before retry...\n")
                sys.stderr.flush()
                time.sleep(delay)
                continue
            raise RuntimeError(f"Firecrawl request to {url} failed ({exc.code}): {err_text}") from exc
    raise RuntimeError(f"Firecrawl request to {url} exhausted retries")


def parse_search_items(response: dict[str, Any]) -> list[dict[str, Any]]:
    """Extract result entries across Firecrawl v2 (data.web) and v1 (data list) envelopes."""
    data = response.get("data")
    if isinstance(data, list):
        return [item for item in data if isinstance(item, dict)]
    if isinstance(data, dict):
        items: list[dict[str, Any]] = []
        for bucket in ("web", "news", "results"):
            entries = data.get(bucket)
            if isinstance(entries, list):
                items.extend(x for x in entries if isinstance(x, dict))
        return items
    return []


def sanitize_text(text: str, *, max_chars: int = 2400) -> str:
    """Strip ASCII control characters, collapse blank lines, and bound excerpt length."""
    cleaned = _CONTROL_CHARS_RE.sub("", text or "").replace("\r\n", "\n").strip()
    cleaned = _BLANK_LINES_RE.sub("\n\n", cleaned)
    if len(cleaned) <= max_chars:
        return cleaned
    return cleaned[:max_chars].rstrip()


def normalize_record(
    raw: dict[str, Any],
    *,
    topic: str,
    fetched_at: str | None = None,
    max_chars: int = 2400,
) -> dict[str, Any] | None:
    """Normalize a raw Firecrawl search/scrape entry into a deterministic grounded record."""
    meta = raw.get("metadata") if isinstance(raw.get("metadata"), dict) else {}
    url = str(raw.get("url") or meta.get("sourceURL") or meta.get("url") or "").strip()
    title = sanitize_text(str(raw.get("title") or meta.get("title") or url or "Untitled"), max_chars=240)
    body = raw.get("markdown") or raw.get("content") or raw.get("description") or ""
    excerpt = sanitize_text(str(body), max_chars=max_chars)
    if not url or not excerpt:
        return None
    sha = hashlib.sha256(f"{url}\n{excerpt}".encode("utf-8")).hexdigest()
    stamp = fetched_at or datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    return {
        "id": f"fc_{sha[:12]}",
        "source_url": url,
        "title": title,
        "topic": topic,
        "fetched_at": stamp,
        "excerpt": excerpt,
        "content_sha256": sha,
        "char_count": len(excerpt),
    }


def search_firecrawl(
    query: str,
    api_key: str,
    *,
    limit: int = 3,
    scrape_markdown: bool = True,
    api_base: str = DEFAULT_API_BASE,
) -> list[dict[str, Any]]:
    """Run a Firecrawl /v2/search query and return normalized document records."""
    payload = build_search_payload(query, limit=limit, scrape_markdown=scrape_markdown)
    resp = _post_json(f"{api_base.rstrip('/')}/v2/search", payload, api_key)
    stamp = datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    records: list[dict[str, Any]] = []
    for item in parse_search_items(resp):
        rec = normalize_record(item, topic=query, fetched_at=stamp)
        if rec is not None:
            records.append(rec)
    return records


def scrape_firecrawl(
    url: str | None,
    api_key: str,
    *,
    topic: str = "scrape",
    formats: tuple[str, ...] = ("markdown",),
    alexandria: dict[str, Any] | None = None,
    api_base: str = DEFAULT_API_BASE,
) -> dict[str, Any] | None:
    """Run a Firecrawl /v2/scrape request and return one normalized record (or None)."""
    payload = build_scrape_payload(url, formats=formats, alexandria=alexandria)
    resp = _post_json(f"{api_base.rstrip('/')}/v2/scrape", payload, api_key)
    data = resp.get("data")
    if not isinstance(data, dict):
        return None
    if alexandria and not data.get("url") and url is None:
        data = {**data, "url": f"alexandria://{alexandria.get('provider', 'unknown')}/{alexandria.get('capability', '')}"}
    return normalize_record(data, topic=topic)


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Collect citation-grounded web reference snippets via Firecrawl v2.")
    p.add_argument("--query", action="append", default=[], help="Search query (repeatable).")
    p.add_argument("--default-pack", action="store_true", help="Use DEFAULT_GROUNDING_PACK queries.")
    p.add_argument("--expanded-pack", action="store_true", help="Include EXPANDED_GROUNDING_PACK queries (CalDAV, CardDAV, security, email RFCs).")
    p.add_argument("--limit", type=int, default=2, help="Results per query (default: 2).")
    p.add_argument("--rpm", type=float, default=8.0, help="Max requests per minute (default: 8.0 for 10/min tier; 0 disables).")
    p.add_argument("--resume", action="store_true", help="Skip topics already present in --out and append new records.")
    p.add_argument("--out", required=True, help="Destination JSONL path.")
    p.add_argument("--env-file", default=".env", help="Optional .env path holding FIRECRAWL_API_KEY.")
    p.add_argument("--dry-run", action="store_true", help="Print resolved queries and exit without calling API.")
    return p.parse_args()


def _load_existing_state(path: Path) -> tuple[set[str], set[str], int]:
    seen_sha: set[str] = set()
    done_topics: set[str] = set()
    count = 0
    if not path.exists():
        return seen_sha, done_topics, count
    with path.open("r", encoding="utf-8") as handle:
        for raw in handle:
            if not raw.strip():
                continue
            try:
                rec = json.loads(raw)
            except json.JSONDecodeError:
                continue
            count += 1
            if rec.get("content_sha256"):
                seen_sha.add(str(rec["content_sha256"]))
            if rec.get("topic"):
                done_topics.add(str(rec["topic"]))
    return seen_sha, done_topics, count


def main() -> None:
    args = parse_args()
    queries = list(args.query)
    if args.expanded_pack:
        queries.extend(q for q in [*DEFAULT_GROUNDING_PACK, *EXPANDED_GROUNDING_PACK] if q not in queries)
    elif args.default_pack or not queries:
        queries = list(DEFAULT_GROUNDING_PACK) if not queries else [*queries, *DEFAULT_GROUNDING_PACK]

    if args.dry_run:
        print(json.dumps({"dry_run": True, "queries": queries, "limit": args.limit, "rpm": args.rpm, "out": args.out}, indent=2))
        return

    api_key = resolve_firecrawl_key(Path(args.env_file))
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    seen_sha: set[str] = set()
    done_topics: set[str] = set()
    existing_count = 0
    if args.resume and out_path.exists():
        seen_sha, done_topics, existing_count = _load_existing_state(out_path)

    pending = [q for q in queries if q not in done_topics] if args.resume else queries
    min_interval = 60.0 / args.rpm if args.rpm and args.rpm > 0 else 0.0
    next_at = 0.0
    added = 0
    mode = "a" if (args.resume and out_path.exists()) else "w"

    with out_path.open(mode, encoding="utf-8") as handle:
        for idx, q in enumerate(pending, start=1):
            if min_interval > 0:
                now = time.monotonic()
                if next_at > now:
                    time.sleep(next_at - now)
                next_at = time.monotonic() + min_interval
            for rec in search_firecrawl(q, api_key, limit=args.limit):
                if rec["content_sha256"] not in seen_sha:
                    seen_sha.add(rec["content_sha256"])
                    handle.write(json.dumps(rec, ensure_ascii=False) + "\n")
                    handle.flush()
                    added += 1
            sys.stderr.write(f"[firecrawl] {idx}/{len(pending)} queries done (+{added} new records)\n")
            sys.stderr.flush()

    print(
        f"Wrote {added} new grounded records ({existing_count + added} total) "
        f"from {len(pending)}/{len(queries)} queries to {out_path}"
    )


if __name__ == "__main__":
    main()
