import argparse
import json
import random
import sys
import tempfile
from collections import Counter
from pathlib import Path

from competition.personal_assistant.clean_sft import save_rows
from competition.personal_assistant.replay_audit import digest


def eligible(rows: list[dict], decisions: dict, split: str, *, assistant_only: bool) -> list[dict]:
    accepted = []
    for row in rows:
        audit = decisions[row["id"]]
        if audit["source"] != split or audit["quarantine"]:
            raise ValueError("Only retained examples from the requested split are eligible")
        if audit["review_only"] or (row["source_kind"] == "pa_trajectory" and not audit["reconstructed"]):
            continue
        if not assistant_only or (row["source_kind"] == "pa_trajectory" and audit["reconstructed"]):
            accepted.append(row)
    if not accepted:
        raise ValueError("No eligible data")
    return accepted


def sample(rows: list[dict], decisions: dict, seed: int) -> list[dict]:
    mail, other = [], []
    for row in eligible(rows, decisions, "train", assistant_only=False):
        (mail if row["surface"] == "mail-composer" else other).append(row)
    if not mail or len(mail) > len(other):
        raise ValueError("Insufficient eligible examples")
    rng = random.Random(seed)
    data = mail + rng.sample(other, len(mail))
    rng.shuffle(data)
    return data


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--sft", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--verified-assistant-only", action="store_true")
    opts = parser.parse_args()
    meta = json.loads((opts.sft / "manifest.json").read_text())
    dataset = {}
    for key in ("train", "decisions", "validation"):
        src = opts.sft / (key + ".jsonl")
        if digest(src) != (meta["decisions_sha256"] if key == "decisions" else meta[key]["sha256"]):
            raise ValueError("Source changed")
        dataset[key] = [json.loads(line) for line in src.read_text().splitlines()]
    decisions = {d["id"]: d for d in dataset["decisions"]}
    if opts.verified_assistant_only:
        for key in ("train", "validation"):
            dataset[key] = eligible(dataset[key], decisions, key, assistant_only=True)
        rows = dataset["train"]
    else:
        rows = sample(dataset["train"], decisions, opts.seed)
    if opts.output.exists():
        raise FileExistsError(opts.output)
    opts.output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=opts.output.parent) as tmp:
        dest = Path(tmp)
        manifest = {
            "seed": None if opts.verified_assistant_only else opts.seed,
            "train_size": len(rows),
            "validation_size": len(dataset["validation"]),
            "surfaces": dict(Counter(row["surface"] for row in rows)),
            "sources": dict(Counter(row["source_kind"] for row in rows)),
            "train_sha256": save_rows(dest / "train.jsonl", rows),
            "validation_sha256": save_rows(dest / "validation.jsonl", dataset["validation"]),
        }
        (dest / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
        dest.rename(opts.output)
        sys.stdout.write(json.dumps(manifest) + "\n")


if __name__ == "__main__":
    main()
