import argparse
import json
from collections import Counter
from pathlib import Path

from competition.personal_assistant.audit_holdout import prior_requests
from competition.personal_assistant.clean_grpo import normalize_prompt
from competition.personal_assistant.clean_sft import index_of, save_rows
from competition.personal_assistant.replay_audit import digest, verify_oracle
from competition.personal_assistant.world_gen import generate_episodes


def select(candidates, protected: set[str], limit: int) -> tuple[list[dict], dict]:
    if limit < 1:
        raise ValueError("Invalid quota")
    seen = {normalize_prompt(text) for text in protected}
    index = index_of(seen)
    counts = Counter()
    families = set()
    rows = []
    skipped = Counter()
    ids = set()
    for ep in candidates:
        family = ep["edge_case"]
        families.add(family)
        if ep["surface"] != "chat":
            raise ValueError("Expected chat tasks")
        if counts[family] >= limit:
            skipped["family_full"] += 1
            continue
        key = normalize_prompt(ep["prompt"])
        if key in seen or index.overlaps(key, threshold=0.35):
            skipped["duplicate_or_near"] += 1
            continue
        if ep["id"] in ids:
            raise ValueError("Duplicate episode ID")
        verify_oracle(ep)
        seen.add(key)
        index.add(key)
        ids.add(ep["id"])
        counts[family] += 1
        rows.append(ep)
    if not rows:
        raise ValueError("No qualified cases")
    return rows, {"counts": dict(counts), "absent": sorted(families - counts.keys()), "skipped": dict(skipped)}


def main() -> None:
    parser = argparse.ArgumentParser()
    for key in ("calendar", "holdout", "output"):
        parser.add_argument("--" + key, required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    protected = prior_requests()
    for folder in (args.calendar, args.holdout):
        meta = json.loads((folder / "manifest.json").read_text())
        paths = (
            {folder / "challenge.jsonl": meta["sha256"]}
            if folder == args.holdout
            else {folder / f"{key}-pairs.jsonl": spec["sha256"] for key, spec in meta["splits"].items()}
        )
        for path, sha in paths.items():
            if digest(path) != sha:
                raise ValueError(f"Changed dataset {path.name}")
            protected.update(json.loads(line)["prompt"] for line in path.read_text().splitlines())
    seed, count, cap = 7308191, 9000, 12
    rows, report = select(generate_episodes(seed, count, split="fresh", surface="chat"), protected, cap)
    args.output.mkdir(parents=True)
    sha = save_rows(args.output / "breadth.jsonl", rows)
    report.update(seed=seed, candidates=count, cap=cap, total=len(rows), sha256=sha)
    (args.output / "manifest.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
