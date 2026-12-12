import argparse
import json
import sys
from collections import Counter
from pathlib import Path

from huggingface_hub import hf_hub_download

from competition.personal_assistant.clean_grpo import COMPETITION, load_sources, normalize_prompt
from competition.personal_assistant.clean_sft import REVISION, SFT_REPO, index_of, requests, save_rows
from competition.personal_assistant.paired_device_audit import freeze
from competition.personal_assistant.replay_audit import suites, verify_oracle
from competition.personal_assistant.world_gen import generate_episodes

SEED = 96210813
QUOTAS = {"chat": 120, "mail-composer": 120}


def prior_requests() -> set[str]:
    pa, ood = suites()
    old = [*pa.values(), *ood.values()]
    prompts = {ep["prompt"] for ep in [*old, *freeze(old).values()]}
    for split in ("train", "validation"):
        path = Path(hf_hub_download(SFT_REPO, f"{split}.jsonl", repo_type="dataset", revision=REVISION))
        for line in path.read_text().splitlines():
            prompts.update(requests(json.loads(line)))
    stages, _ = load_sources(COMPETITION / "tracks")
    for stage in stages.values():
        for table in stage.values():
            for row in table.select(["prompt"]).to_pylist():
                prompts.update(requests({"messages": row["prompt"]}))
    return prompts


def select(candidates, prior: set[str], quotas: dict[str, int]) -> list[dict]:
    seen = {normalize_prompt(text) for text in prior}
    index = index_of(seen)
    counts = Counter()
    selected = []
    for ep in candidates:
        surface = ep["surface"]
        if counts[surface] >= quotas[surface]:
            continue
        key = normalize_prompt(ep["prompt"])
        if key in seen or index.overlaps(key, threshold=0.35):
            continue
        counts[surface] += 1
        seen.add(key)
        index.add(key)
        selected.append(ep)
        if counts == quotas:
            break
    if counts != quotas or len({ep["id"] for ep in selected}) != len(selected):
        raise ValueError(f"Insufficient unique cases: {counts}")
    return selected


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    options = parser.parse_args()
    if options.output.exists():
        raise FileExistsError(options.output)
    prior = prior_requests()
    candidates = generate_episodes(SEED, 6400, split="fresh")
    selected = select(candidates, prior, QUOTAS)
    for ep in selected:
        verify_oracle(ep)
    options.output.mkdir(parents=True)
    sha = save_rows(options.output / "challenge.jsonl", selected)
    manifest = {
        "seed": SEED,
        "prior_requests": len(prior),
        "surfaces": QUOTAS,
        "buckets": dict(Counter(r["bucket"] for r in selected)),
        "sha256": sha,
    }
    (options.output / "manifest.json").write_text(json.dumps(manifest, indent=2, sort_keys=True) + "\n")
    sys.stdout.write(json.dumps(manifest) + "\n")


if __name__ == "__main__":
    main()
