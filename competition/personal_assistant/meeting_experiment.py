import argparse
import hashlib
import json
import random
from pathlib import Path

from competition.personal_assistant.eval_api_model import evaluate_episodes
from competition.personal_assistant.lora_merge import build_chat_request_overrides
from competition.personal_assistant.meeting_review import SETS, benchmark, review
from competition.personal_assistant.meeting_scope import meetings, training_row
from competition.personal_assistant.replay_audit import digest

INPUTS = {
    "train": ("clean", 112, 54432, 720, "d0251492df2b24518bdebf94857e6331badb604198df7714a3533a2a38a1570c"),
    "validation": ("facts", 12, 19504, 70, "3403d11a5bfa423eba1510a5aff901084d945c7ce9b0310ff53b4bb0e3e45460"),
}


def encode(rows):
    return "".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n" for r in rows).encode()


def prepare(source, destination):
    rng = random.Random(482002)
    batches = {}
    for split, (folder, count, seed, sample, checksum) in INPUTS.items():
        path = source / folder / f"{split}.jsonl"
        if digest(path) != checksum:
            raise ValueError(f"Unexpected source for {split}")
        prior = [json.loads(line) for line in path.read_text().splitlines()]
        rows = [training_row(e) for e in meetings(split, count, seed)]
        rows.extend(rng.sample(prior, sample))
        rng.shuffle(rows)
        batches[split] = rows
    for split, args in SETS.items():
        batches[split] = meetings(split, *args)
    destination.mkdir(parents=True, exist_ok=False)
    manifest = {}
    for split, rows in batches.items():
        data = encode(rows)
        (destination / f"{split}.jsonl").write_bytes(data)
        manifest[split] = {"total": len(rows), "sha256": hashlib.sha256(data).hexdigest()}
    (destination / "manifest.json").write_text(json.dumps(manifest, indent=2) + "\n")
    return manifest


def evaluate(model, profile, destination):
    episodes = benchmark()
    destination.mkdir(parents=True, exist_ok=False)
    path = destination / "meetings.jsonl"
    report = evaluate_episodes(
        episodes,
        model_id=model,
        run_label="meetings",
        base_url="http://127.0.0.1:8000/v1",
        api_key="EMPTY",
        episodes_jsonl=path,
        concurrency=24,
        request_overrides=build_chat_request_overrides(profile, False),
        wc_audit_count=0,
    )
    path.with_suffix(".json").write_text(json.dumps(report))
    result = review(episodes, [json.loads(line) for line in path.read_text().splitlines()], report)
    (destination / "review.json").write_text(json.dumps({"sha256": digest(path), "results": result}, sort_keys=True))
    return {k: v["summary"] for k, v in result.items()}


def main():
    parser = argparse.ArgumentParser()
    commands = parser.add_subparsers(dest="command", required=True)
    data = commands.add_parser("prepare")
    data.add_argument("--source", type=Path, required=True)
    score = commands.add_parser("evaluate")
    score.add_argument("--model", required=True)
    score.add_argument("--profile", required=True)
    for command in (data, score):
        command.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.source, args.output)
    else:
        evaluate(args.model, args.profile, args.output)


if __name__ == "__main__":
    main()
