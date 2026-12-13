import argparse
import json
import re
import sys
from collections import Counter
from pathlib import Path

from competition.personal_assistant.calendar_consistency import alternate_clock_present, diagnose
from competition.personal_assistant.replay_audit import (
    HELD_OUT_FILES,
    PA_REVISION,
    RL_DATASET_REPO,
    digest,
    load_suite,
    replay,
)


def comma_amount(text, reason):
    match = re.fullmatch("missing required pattern: '([1-9][0-9]{3,})'", reason)
    if not match:
        return False
    amount = format(int(match[1]), ",")
    return bool(re.search(r"(?<![\d,.+-])" + amount + r"(?!\d|[.,]\d)", text))


def discrepancy(row, check):
    last = row["messages"][-1]
    text = (last.get("content") or "") if last["role"] == "assistant" else ""
    if check["original"]:
        return "passed"
    reasons = row["failures"]
    if reasons and not check["flags"] and not check["incomplete"]:
        if all(comma_amount(text, f) for f in reasons):
            return "comma"
        if all(alternate_clock_present(text, [f]) for f in reasons):
            return "clock"
    return "failed"


def analyze(cases, paths):
    if len(paths) != 3 or len({digest(p) for p in paths}) != 3:
        raise ValueError("Three distinct runs required")
    runs = []
    for path in paths:
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        checks = replay(cases, rows)
        if any(c["api_error"] for c in checks.values()):
            raise ValueError("An API error interrupted the comparison")
        result = {}
        for row in rows:
            key = row["split_tag"], row["id"]
            c = checks[key]
            result[key] = {
                "original": c["original"],
                "strict": c["audited"],
                "edge": row["edge_case"],
                "kind": discrepancy(row, c),
                **diagnose(row, abbreviations=True),
            }
        runs.append(result)
    rows = [r for g in runs for r in g.values()]
    consistent = [runs[0][key] for key in cases if all(not g[key]["original"] for g in runs)]
    stable = {kind: sum(all(g[key]["kind"] == kind for g in runs) for key in cases) for kind in ["comma", "clock"]}
    return {
        "sha256": [digest(p) for p in paths],
        "passes": [sum(r["original"] for r in g.values()) for g in runs],
        "audited": [sum(r["strict"] for r in g.values()) for g in runs],
        "persist": len(consistent),
        "persistent_format": stable,
        "formats": dict(Counter(r["kind"] for r in rows)),
        "clock_conflict": sum(r["kind"] == "clock" and r["weekday_conflict"] for r in rows),
        "weekday": sum(r["weekday_conflict"] for r in rows),
        "passed_with_wrong_weekday": sum(r["weekday_conflict"] and r["strict"] for r in rows),
        "exact_date": sum(r["has_explicit_weekday_date"] for r in rows),
        "fully_reliable": sum(all(g[key]["strict"] and not g[key]["weekday_conflict"] for g in runs) for key in cases),
        "persistent_failures": dict(Counter(r["edge"] for r in consistent)),
    }


def audit(root):
    cases = load_suite(RL_DATASET_REPO, PA_REVISION, HELD_OUT_FILES, 720)
    return {
        side: analyze(cases, sorted((root / side / "trajectories").glob("pa720-*.jsonl")))
        for side in ("stock", "final")
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("directory", type=Path)
    args = parser.parse_args()
    sys.stdout.write(json.dumps(audit(args.directory), sort_keys=True, indent=2) + "\n")
