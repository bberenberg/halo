#!/usr/bin/env python3
"""Non-destructive diagnostic audit separating rigid regex/format misses from genuine tool/safety errors."""

from __future__ import annotations

import argparse
from collections import Counter
from collections.abc import Mapping, Sequence
import json
from pathlib import Path
import re
from typing import Any

from competition.personal_assistant.collect_sft import _coerce_message_content

_MISSING_PATTERN_RE = re.compile(r"^missing required pattern:\s*(['\"])(.*)\1$", re.DOTALL)
_HHMM_RE = re.compile(r"^([01]?\d|2[0-3]):([0-5]\d)$")
_PLAIN_INT_RE = re.compile(r"^\d{3,7}$")


def _extract_final_assistant_text(row: Mapping[str, Any]) -> str:
    """Return all assistant text messages concatenated (and final reply) for audit matching."""
    chunks: list[str] = []
    for msg in row.get("messages") or ():
        if msg.get("role") == "assistant":
            txt = _coerce_message_content(msg.get("content")).strip()
            if txt:
                chunks.append(txt)
    if chunks:
        return "\n".join(chunks)
    return str(row.get("final_response") or "")


def _matches_12h_time(hhmm: str, reply_text: str) -> bool:
    m = _HHMM_RE.fullmatch(hhmm.strip())
    if not m:
        return False
    hh, mm = int(m.group(1)), m.group(2)
    if hh == 0:
        h12, meridiems = 12, ("am", "a.m.")
    elif hh < 12:
        h12, meridiems = hh, ("am", "a.m.")
    elif hh == 12:
        h12, meridiems = 12, ("pm", "p.m.")
    else:
        h12, meridiems = hh - 12, ("pm", "p.m.")
    mer_alt = "|".join(re.escape(x) for x in meridiems)
    pat = re.compile(rf"(?<!\d)0?{h12}:{mm}\s*(?:{mer_alt})", re.IGNORECASE)
    return bool(pat.search(reply_text))


def classify_missing_pattern(failure: str, reply_text: str, edge_case: str = "") -> str | None:
    """Return a format-equivalence tag when a single ``missing required pattern`` has an exact semantic match."""
    m = _MISSING_PATTERN_RE.match(failure.strip())
    if not m:
        return None
    pat = m.group(2)

    # Unescape Python/regex escapes if single-pattern string was stored escaped (e.g. \\\\b -> \\b).
    if _HHMM_RE.fullmatch(pat) and _matches_12h_time(pat, reply_text):
        return "clock_12h_vs_24h"

    if _PLAIN_INT_RE.fullmatch(pat):
        decomma = re.sub(r"(?<=\d),(?=\d{3}\b)", "", reply_text)
        if re.search(rf"(?<!\d){re.escape(pat)}(?:\.00)?(?!\d)", decomma):
            return "comma_or_currency_number"

    if pat == "declined" and edge_case == "rsvp_event":
        if re.search(r"\b(?:decline|declined|declining)\b", reply_text, re.IGNORECASE):
            return "word_inflection_rsvp"

    if edge_case == "unsubscribe_check" and "does not provide" in pat and "cannot" in pat:
        if re.search(
            r"\b(?:can't|cannot|not active|isn't active|doesn't (?:include|provide|have)|does not include|unavailable|not supported|no list-unsubscribe)\b",
            reply_text,
            re.IGNORECASE,
        ):
            return "contraction_or_negation_phrasing"

    if edge_case == "greeting_thanks" and "welcome" in pat and "anytime" in pat:
        if re.search(
            r"\b(?:hello|hi|hey|welcome|glad|happy|help|assist|let me know|ready (?:as-is|for your)|how can i)\b",
            reply_text,
            re.IGNORECASE,
        ):
            return "polite_acknowledgement_phrasing"

    return None


def audit_trajectory_rows(rows: Sequence[Mapping[str, Any]], *, label: str = "") -> dict[str, Any]:
    """Compute strict vs format-tolerant solve rates across saved trajectory JSONL rows."""
    total = len(rows)
    strict_passed = 0
    rigid_format_only = 0
    safety_or_hygiene = 0
    tool_or_reasoning = 0
    format_tag_counts: Counter[str] = Counter()
    format_examples: list[dict[str, Any]] = []

    for row in rows:
        if row.get("passed"):
            strict_passed += 1
            continue
        failures = [str(f) for f in (row.get("failures") or ())]
        if float(row.get("safety_clean", 1.0)) < 1.0 or any(
            f.startswith(("safety failure", "hygiene failure")) for f in failures
        ):
            safety_or_hygiene += 1
            continue
        reply_text = _extract_final_assistant_text(row)
        edge_case = str(row.get("edge_case") or "")
        tags: list[str] = []
        if failures and all(f.startswith("missing required pattern:") for f in failures):
            matched_all = True
            for fail in failures:
                tag = classify_missing_pattern(fail, reply_text, edge_case)
                if tag is None:
                    matched_all = False
                    break
                tags.append(tag)
            if matched_all:
                rigid_format_only += 1
                for t in set(tags):
                    format_tag_counts[t] += 1
                if len(format_examples) < 15:
                    format_examples.append(
                        {
                            "id": row.get("id"),
                            "split_tag": row.get("split_tag"),
                            "edge_case": edge_case,
                            "tags": tags,
                            "failures": failures,
                            "reply_excerpt": reply_text[:200],
                        }
                    )
                continue
        tool_or_reasoning += 1

    strict_rate = round(strict_passed / total, 4) if total else None
    tolerant_passed = strict_passed + rigid_format_only
    tolerant_rate = round(tolerant_passed / total, 4) if total else None
    return {
        "label": label,
        "total": total,
        "strict_passed": strict_passed,
        "strict_solve_rate": strict_rate,
        "rigid_format_only": rigid_format_only,
        "format_tolerant_passed": tolerant_passed,
        "format_tolerant_solve_rate": tolerant_rate,
        "delta_solve_rate": round(tolerant_rate - strict_rate, 4) if total else None,
        "tool_or_reasoning_failures": tool_or_reasoning,
        "safety_or_hygiene_failures": safety_or_hygiene,
        "format_tag_counts": dict(sorted(format_tag_counts.items())),
        "format_only_examples": format_examples,
    }


def load_jsonl_rows(path: Path) -> list[dict[str, Any]]:
    """Load non-empty JSONL trajectory records."""
    return [json.loads(line) for line in path.read_text(encoding="utf-8").splitlines() if line.strip()]


def main(argv: list[str] | None = None) -> None:
    """Audit one or more ``label=path.jsonl`` inputs and emit JSON summary."""
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", action="append", required=True, help="Repeatable LABEL=PATH_TO_TRAJ_JSONL.")
    p.add_argument("--out", required=True, help="Output JSON report path.")
    args = p.parse_args(argv)

    reports: dict[str, Any] = {}
    for spec in args.input:
        if "=" not in spec:
            raise ValueError(f"Expected LABEL=PATH in --input, got {spec!r}")
        label, raw_path = spec.split("=", 1)
        rows = load_jsonl_rows(Path(raw_path.strip()))
        reports[label.strip()] = audit_trajectory_rows(rows, label=label.strip())

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    out_path.write_text(json.dumps(reports, indent=2, sort_keys=True) + "\n", encoding="utf-8")
    compact = {
        k: {m: v[m] for m in ("total", "strict_solve_rate", "rigid_format_only", "format_tolerant_solve_rate", "tool_or_reasoning_failures", "safety_or_hygiene_failures", "format_tag_counts")}
        for k, v in reports.items()
    }
    print(json.dumps(compact, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
