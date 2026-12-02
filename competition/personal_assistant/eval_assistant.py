#!/usr/bin/env python3
"""Evaluate a model on personal_assistant or personal_assistant_composer via Halo's eval_env driver."""

import argparse
import json
from pathlib import Path
import sys

from scripts.environments.inference.eval_env import main as halo_eval_main

from competition.personal_assistant.halo_env import register_personal_assistant_environment
from competition.personal_assistant.world_gen import generate_episodes


def _extract_generate_args(argv: list[str]) -> tuple[argparse.Namespace, list[str]]:
    pre = argparse.ArgumentParser(add_help=False)
    pre.add_argument("--generate_seed", type=int, default=None)
    pre.add_argument("--generate_count", type=int, default=100)
    pre.add_argument("--generate_split", default="fresh", choices=["train", "eval", "fresh"])
    pre.add_argument("--generate_surface", default="chat", choices=["all", "chat", "mail-composer"])
    pre.add_argument("--generate_out", default=None)
    return pre.parse_known_args(argv)


def main() -> None:
    register_personal_assistant_environment()
    gen_args, remaining = _extract_generate_args(sys.argv[1:])

    if gen_args.generate_seed is not None:
        out_path = Path(
            gen_args.generate_out
            or f"/tmp/personal-assistant-eval-{gen_args.generate_split}-{gen_args.generate_seed}.jsonl"
        )
        out_path.parent.mkdir(parents=True, exist_ok=True)
        episodes = generate_episodes(
            gen_args.generate_seed,
            gen_args.generate_count,
            split=gen_args.generate_split,
            surface=gen_args.generate_surface,
        )
        with out_path.open("w", encoding="utf-8") as handle:
            for ep in episodes:
                handle.write(json.dumps(ep, ensure_ascii=False) + "\n")
        if "--dataset" not in remaining:
            remaining.extend(["--dataset", str(out_path)])
        if "--context_fields" not in remaining:
            remaining.extend(["--context_fields", "world", "bucket", "edge_case", "surface"])

    sys.argv = [sys.argv[0], *remaining]
    halo_eval_main()


if __name__ == "__main__":
    main()
