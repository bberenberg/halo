#!/usr/bin/env python3
"""Generate deterministic personal-assistant JSONL datasets and optionally run decontamination checks."""

import argparse
import json
from pathlib import Path

from competition.personal_assistant.decontamination import check_decontamination
from competition.personal_assistant.world_gen import generate_episodes


def _read_jsonl(path: Path) -> list[dict]:
    with path.open("r", encoding="utf-8") as handle:
        return [json.loads(line) for line in handle if line.strip()]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="Generate synthetic personal-assistant evaluation or RL JSONL datasets.")
    p.add_argument("--seed", type=int, default=1337, help="Deterministic RNG seed.")
    p.add_argument("--count", type=int, default=200, help="Number of episodes to generate.")
    p.add_argument("--split", default="train", choices=["train", "eval", "fresh"], help="Disjoint entity pool split.")
    p.add_argument(
        "--surface",
        default="all",
        choices=["all", "chat", "mail-composer"],
        help="Target surface filter.",
    )
    p.add_argument("--out", required=True, help="Output JSONL path.")
    p.add_argument(
        "--check-decontam",
        default=None,
        help="Optional reference JSONL path (e.g. training split) to verify zero contamination against.",
    )
    return p.parse_args()


def main() -> None:
    args = parse_args()
    episodes = generate_episodes(args.seed, args.count, split=args.split, surface=args.surface)
    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    with out_path.open("w", encoding="utf-8") as handle:
        for ep in episodes:
            handle.write(json.dumps(ep, ensure_ascii=False) + "\n")

    bucket_counts: dict[str, int] = {}
    for ep in episodes:
        bucket_counts[ep["bucket"]] = bucket_counts.get(ep["bucket"], 0) + 1
    print(f"Wrote {len(episodes)} episodes to {out_path} (split={args.split}, surface={args.surface}, seed={args.seed})")
    print("Buckets:", json.dumps(bucket_counts, sort_keys=True))

    if args.check_decontam:
        ref = _read_jsonl(Path(args.check_decontam))
        report = check_decontamination(ref, episodes)
        print("Decontamination:", json.dumps(report, sort_keys=True))
        if not report["passed"]:
            raise SystemExit(f"Decontamination check failed against {args.check_decontam}")


if __name__ == "__main__":
    main()
