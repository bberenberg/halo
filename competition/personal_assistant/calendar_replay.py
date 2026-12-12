import argparse
import json
import random
import tempfile
from collections import Counter, defaultdict
from pathlib import Path

from competition.personal_assistant.audit_holdout import prior_requests
from competition.personal_assistant.calendar_pairs import generate_pairs, supervised_row
from competition.personal_assistant.clean_sft import recover_sources, save_rows
from competition.personal_assistant.replay_audit import digest

SPLITS = {
    "confirmation": (8135107, 144),
    "development": (3911377, 96),
    "validation": (439129, 32),
    "train": (172137, 128),
}


def load_checked(source: Path, split: str, key: str) -> list[dict]:
    path = source / f"{split}.jsonl"
    if digest(path) != json.loads((source / "manifest.json").read_text())[key]:
        raise ValueError(f"Changed input {path.name}")
    return [json.loads(line) for line in path.read_text().splitlines()]


def rebuild(rows: list[dict]) -> tuple[list[dict], Counter]:
    worlds = recover_sources([row for row in rows if row["surface"] == "mail-composer"])
    revised = []
    counts = Counter()
    for i, row in enumerate(rows):
        if row["surface"] == "mail-composer":
            ep = worlds[row["id"]]
            if any(c["name"] == "check_time" for c in ep["oracle_calls"]):
                counts[row["edge_case"]] += 1
                row = supervised_row({**ep, "id": row["id"]}, i)
        revised.append(row)
    if not counts:
        raise ValueError("No availability checks to rebuild")
    return revised, counts


def add_chat_examples(rows: list[dict], candidates: list[dict], seed: int) -> list[dict]:
    seen = {r["id"] for r in rows}
    if len(seen) != len(rows):
        raise ValueError("Duplicate source rows")
    mail = sum(r["surface"] == "mail-composer" for r in rows)
    needed = 3 * mail - len(rows)
    if needed < 1:
        raise ValueError("Expected fewer than two chats per mail request")
    pools = defaultdict(list)
    for row in candidates:
        if row["id"] not in seen and row["surface"] == "chat" and row["source_kind"] == "pa_trajectory":
            pools[row["edge_case"]].append(row)
            seen.add(row["id"])
    rng = random.Random(seed)
    for group in pools.values():
        rng.shuffle(group)
    added = []
    while len(added) < needed:
        active = [group for group in pools.values() if group]
        if not active:
            raise ValueError("Too few distinct verified chat examples")
        rng.shuffle(active)
        added.extend(group.pop() for group in active[: needed - len(added)])
    return rows + added


def build(
    replay: Path,
    verified: Path,
    holdout: Path,
    output: Path,
    *,
    labels_only: bool = False,
    clean_start: bool = False,
    more_chat: bool = False,
) -> dict:
    if sum((labels_only, clean_start, more_chat)) > 1:
        raise ValueError("Choose one training recipe")
    if output.exists():
        raise FileExistsError(output)
    prior = prior_requests()
    prior.update(ep["prompt"] for ep in load_checked(holdout, "challenge", "sha256"))
    source = verified if clean_start else replay
    train = load_checked(source, "train", "train_sha256")
    validation = load_checked(verified, "validation", "validation_sha256")
    train, rebuilt = rebuild(train)
    validation, _ = rebuild(validation)
    result = {
        "rebuilt_train": dict(rebuilt),
        "source": digest(source / "manifest.json"),
        "verified": digest(verified / "manifest.json"),
        "splits": {},
    }
    if more_chat:
        result["more_chat"] = True
    if clean_start:
        result["clean_start"] = True
    if labels_only:
        result["labels_only"] = True
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        dest = Path(tmp)
        for split, (seed, count) in SPLITS.items():
            episodes = generate_pairs(split, seed, count, prior)
            prior.update(ep["prompt"] for ep in episodes)
            spec = {"seed": seed, "pairs": count, "sha256": save_rows(dest / f"{split}-pairs.jsonl", episodes)}
            result["splits"][split] = spec
            if split in ("train", "validation"):
                rows = train if split == "train" else validation
                if split != "train" or not labels_only:
                    for i, ep in enumerate(episodes):
                        rows.append(supervised_row(ep, i))
                    if more_chat and split == "train":
                        rows = add_chat_examples(rows, load_checked(verified, "train", "train_sha256"), seed)
                    random.Random(seed).shuffle(rows)
                spec["sft_rows"] = len(rows)
                spec["sft_sha256"] = save_rows(dest / f"{split}.jsonl", rows)
        (dest / "manifest.json").write_text(json.dumps(result, indent=2, sort_keys=True) + "\n")
        dest.rename(output)
    return result


def main() -> None:
    parser = argparse.ArgumentParser()
    for name in ("replay", "verified", "holdout", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--labels-only", action="store_true")
    parser.add_argument("--clean-start", action="store_true")
    parser.add_argument("--more-chat", action="store_true")
    args = parser.parse_args()
    build(
        args.replay,
        args.verified,
        args.holdout,
        args.output,
        labels_only=args.labels_only,
        clean_start=args.clean_start,
        more_chat=args.more_chat,
    )


if __name__ == "__main__":
    main()
