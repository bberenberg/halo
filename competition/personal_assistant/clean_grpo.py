import argparse
import hashlib
import io
import json
import math
import re
import sys
import tempfile
import unicodedata
from collections import defaultdict
from collections.abc import Iterable
from pathlib import Path
from statistics import fmean

import pyarrow as pa
import pyarrow.parquet as pq
import yaml
from huggingface_hub import HfFileSystem

from competition.personal_assistant.decontamination import check_decontamination

GROUP_SIZE = 8
MIN_REWARD_SPREAD = 1e-4
COMPETITION = Path(__file__).resolve().parents[1]


def normalize_prompt(text: str) -> str:
    folded = unicodedata.normalize("NFKC", text).casefold()
    return " ".join(re.findall(r"[^\W_]+", folded)) or " ".join(folded.split())


def _first_request(row: dict) -> str:
    first = next((m for m in row["prompt"] if m["role"] == "user"), None)
    if not first or not (first.get("content") or "").strip():
        raise ValueError("Missing first user prompt")
    return first["content"]


def prompt_family(row: dict) -> str:
    return normalize_prompt(_first_request(row))


def load_holdout_prompts(root: Path) -> set[str]:
    return set(json.loads((root / "holdout_prompts.json").read_text(encoding="utf-8")))


def overlapping_prompts(prompts: Iterable[str], held_out: set[str]) -> set[str]:
    candidates = {normalize_prompt(text) for text in prompts}
    protected = {normalize_prompt(text) for text in held_out}
    comparison = check_decontamination(
        [{"prompt": text} for text in protected],
        [{"id": text, "prompt": text} for text in candidates - protected],
    )
    return (
        (candidates & protected)
        | set(comparison["exact_prompt_hits"])
        | {hit["id"] for hit in comparison["ngram_hits"]}
    )


def _message_key(messages: list[dict]) -> str:
    normalized = []
    for m in messages:
        calls = []
        for tc in m.get("tool_calls") or ():
            fn = tc["function"]
            args = fn["arguments"]
            if isinstance(args, str):
                args = json.loads(args)
            if not isinstance(args, dict) or not fn["name"]:
                raise ValueError("Invalid tool call")
            calls.append((fn["name"], args))
        normalized.append((m["role"], m.get("name"), m.get("content"), calls))
    return json.dumps(normalized, sort_keys=True, allow_nan=False)


def _action_keys(row: dict) -> list[str]:
    if len(row["completions"]) != GROUP_SIZE or len(row["rewards"]) != GROUP_SIZE:
        raise ValueError(f"Expected {GROUP_SIZE} candidates and rewards")
    if not all(math.isfinite(x) for x in row["rewards"]):
        raise ValueError("Invalid reward")
    for c in row["completions"]:
        if (
            len(c) != 1
            or c[0]["role"] != "assistant"
            or not ((c[0].get("content") or "").strip() or c[0].get("tool_calls"))
        ):
            raise ValueError("Expected one nonempty assistant action")
    return [_message_key(c) for c in row["completions"]]


def clean_split(table: pa.Table, held_out: set[str]) -> tuple[pa.Table, dict]:
    stats = {
        "input_groups": len(table),
        "input_conflicting_groups": 0,
        "excluded_held_out": 0,
        "excluded_single_action": 0,
        "excluded_tied_rewards": 0,
        "output_groups": 0,
        "output_adjusted_groups": 0,
        "output_distinct_actions": 0,
    }
    returns = defaultdict(list)
    groups = []
    for i, row in enumerate(table.to_pylist()):
        family = prompt_family(row)
        actions = _action_keys(row)
        rewards = row["rewards"]
        distinct = len(set(actions))
        stats["input_conflicting_groups"] += len(set(zip(actions, rewards, strict=True))) > distinct
        if family in held_out:
            stats["excluded_held_out"] += 1
            continue
        if distinct < 2:
            stats["excluded_single_action"] += 1
            continue
        context = (_message_key(row["prompt"]), row["tools"])
        for action, reward in zip(actions, rewards, strict=True):
            returns[context, action].append(reward)
        groups.append((i, context, actions, rewards))

    means = {key: values[0] if len(set(values)) == 1 else fmean(values) for key, values in returns.items()}
    selected = []
    adjusted = []
    for i, context, actions, rewards in groups:
        targets = [means[context, action] for action in actions]
        if max(targets) - min(targets) <= MIN_REWARD_SPREAD:
            stats["excluded_tied_rewards"] += 1
            continue
        stats["output_adjusted_groups"] += any(not math.isclose(x, y) for x, y in zip(targets, rewards, strict=True))
        stats["output_distinct_actions"] += len(set(actions))
        selected.append(i)
        adjusted.append(targets)
    stats["output_groups"] = len(selected)
    filtered = table.take(pa.array(selected, type=pa.int64()))
    field = table.schema.field("rewards")
    filtered = filtered.set_column(table.schema.get_field_index("rewards"), field, pa.array(adjusted, type=field.type))
    return filtered, stats


def _write_json(path: Path, obj: object) -> None:
    path.write_text(json.dumps(obj, sort_keys=True, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def export_stages(sources: dict[str, dict[str, pa.Table]], revisions: dict[str, str], destination: Path) -> dict:
    if destination.exists():
        raise FileExistsError(destination)
    if not sources or set(sources) != set(revisions):
        raise ValueError("Missing GRPO sources or revisions")
    test_requests = {_first_request(row) for splits in sources.values() for row in splits["test"].to_pylist()}
    train_requests = {_first_request(row) for splits in sources.values() for row in splits["train"].to_pylist()}
    held_out = {normalize_prompt(text) for text in test_requests}
    excluded = overlapping_prompts(train_requests, held_out)
    retained = {"train": set(), "test": set()}
    report = {
        "schema": 1,
        "group_size": GROUP_SIZE,
        "reserved_prompt_families": len(held_out),
        "excluded_near_families": len(excluded - held_out),
        "stages": {},
    }
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        stage_root = Path(tmp) / "grpo"
        for name, splits in sorted(sources.items()):
            if not re.fullmatch(r"[\w-]+", name) or not re.fullmatch(r"[a-f0-9]{40}", revisions[name]):
                raise ValueError("Expected stage slug and pinned revision")
            folder = stage_root / name
            folder.mkdir(parents=True)
            counts = {"source_revision": revisions[name]}
            for split in ("train", "test"):
                source = splits[split]
                reserved = excluded if split == "train" else set()
                filtered, stats = clean_split(source, reserved)
                stats["excluded_near_groups"] = sum(
                    prompt_family(row) in (reserved - held_out) for row in source.select(["prompt"]).to_pylist()
                )
                if not len(filtered):
                    raise ValueError(f"{name}/{split}: no valid groups")
                output = folder / f"{split}.parquet"
                pq.write_table(filtered, output)
                check = pq.read_table(output)
                if not check.equals(filtered) or not clean_split(check, reserved)[0].equals(check):
                    raise ValueError(f"{name}/{split}: invalid Parquet round trip")
                retained[split].update(_first_request(row) for row in check.select(["prompt"]).to_pylist())
                stats["sha256"] = hashlib.sha256(output.read_bytes()).hexdigest()
                counts[split] = stats
            report["stages"][name] = counts
        audit = check_decontamination(
            [{"prompt": text} for text in retained["train"]],
            [{"prompt": text} for text in retained["test"]],
        )
        if audit["exact_prompt_hits"] or audit["ngram_hits"]:
            raise ValueError("Residual GRPO train/test prompt overlap")
        report["shared_synthetic_contact_count"] = len(audit["entity_overlap"])
        _write_json(stage_root / "holdout_prompts.json", sorted(held_out))
        _write_json(stage_root / "manifest.json", report)
        stage_root.rename(destination)
    return report


def load_sources(tracks: Path) -> tuple[dict, dict]:
    fs = HfFileSystem()
    sources = {}
    revisions = {}
    for manifest in sorted(tracks.glob("*/submission.yaml")):
        extra = yaml.safe_load(manifest.read_text(encoding="utf-8"))["extra"]
        for field, repo in sorted(extra.items()):
            if not field.startswith("grpo_") or not field.endswith("_dataset"):
                continue
            revision = extra[field + "_sha"]
            if not re.fullmatch(r"[a-f0-9]{40}", revision):
                raise ValueError(f"Unpinned revision in {manifest}")
            stage = repo.rsplit("/", 1)[-1].removeprefix("personal-assistant-offline-grpo-")
            if stage in sources:
                raise ValueError(f"Duplicate stage {stage}")
            revisions[stage] = revision
            sources[stage] = {}
            for split in ("train", "test"):
                data = fs.read_bytes(f"datasets/{repo}@{revision}/{split}.parquet")
                sources[stage][split] = pq.read_table(io.BytesIO(data))
    return sources, revisions


def main() -> None:
    parser = argparse.ArgumentParser(description="Clean eight-sample offline GRPO groups from pinned track manifests.")
    parser.add_argument("--tracks", type=Path, default=COMPETITION / "tracks")
    parser.add_argument("--output", type=Path, required=True, help="New local directory")
    args = parser.parse_args()
    if args.output.exists():
        parser.error(f"Output already exists: {args.output}")
    sources, revisions = load_sources(args.tracks)
    report = export_stages(sources, revisions, args.output)
    sys.stdout.write(json.dumps(report, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
