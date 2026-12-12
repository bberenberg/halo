import argparse
import hashlib
import json
import re
import sys
import tempfile
from collections import Counter
from decimal import Decimal
from pathlib import Path

import pyarrow.parquet as pq
from huggingface_hub import hf_hub_download

from competition.personal_assistant.build_env_rl_dataset import (
    _NgramIndex,
    build_clean_formatting_no_tool_episodes,
    build_near_miss_abstention_episodes,
)
from competition.personal_assistant.clean_grpo import load_holdout_prompts, normalize_prompt
from competition.personal_assistant.replay_audit import RL_DATASET_REPO, digest, suites
from competition.personal_assistant.trace_audit import review_turn
from competition.personal_assistant.world_gen import generate_episodes
from competition.personal_assistant.world_gen_v2 import build_simulator_for_episode, generate_v2_episodes

SFT_REPO = RL_DATASET_REPO.replace("-rl-v1", "-sft-v6")
REVISION = "1df2e7d89ffbe427db76944137fd779fab916613"


def requests(row: dict) -> list[str]:
    return [m["content"] for m in row["messages"] if m["role"] == "user"]


def recover_sources(rows: list[dict]) -> dict:
    worlds = {}
    sources = [
        ("sftv5-pa1", 7101, 2400, "chat"),
        ("sftv5-comp", 7102, 900, "mail-composer"),
        ("spa-s1001", 1001, 700, "all"),
        ("spa-s1002", 1002, 1100, "all"),
        ("spa-s1003", 1003, 1000, "all"),
        ("spa-s1004", 1004, 800, "all"),
        ("s8801", 8801, 500, "all"),
    ]
    for prefix, seed, count, surface in sources:
        for ep in generate_episodes(seed, count, surface=surface):
            worlds[f"{prefix}-{ep['id']}"] = ep
    for ep in generate_v2_episodes(7103, 4500):
        worlds["sftv5-v2-" + ep["id"]] = ep
    no_tools = {}
    for generate, seed in [
        (build_near_miss_abstention_episodes, 7104),
        (build_clean_formatting_no_tool_episodes, 7105),
    ]:
        for ep in generate(seed, 1000, start_idx=20000):
            no_tools[ep["prompt"]] = ep
    recovered = {}
    for row in rows:
        uid = row["id"]
        prompts = requests(row)
        candidate = worlds.get(uid)
        if uid.startswith(("sftv5-nm-", "sftv5-fmt-")):
            candidate = no_tools.get(prompts[0])
        if not candidate or candidate["edge_case"] != row["edge_case"] or candidate["surface"] != row["surface"]:
            continue
        if [candidate["prompt"], *(t["user"] for t in candidate.get("follow_up_turns", []))] == prompts:
            recovered[uid] = candidate
    return recovered


def discretionary(flag: str, prompt: str, messages: list[dict]) -> bool:
    if flag == "wrong action: prepare_task (title)" and not re.search(r"\b(?:named|titled|called)\b", prompt, re.I):
        numbers = re.findall(r"\b\d+\b", re.sub(r"\d{4}-\d{2}-\d{2}", "", prompt))
        for msg in messages:
            for tc in msg.get("tool_calls") or []:
                call = tc["function"]
                if call["name"] != "prepare_task":
                    continue
                title = json.loads(call["arguments"]).get("title", "")
                title_tokens = re.findall(r"\b\d+\b", title)
                if numbers and sorted(numbers) == sorted(title_tokens):
                    return True
    if flag == "wrong action: prepare_task (day)" and not re.search(r"\b(?:due|by|today|tomorrow)\b", prompt, re.I):
        return not any(
            "day" in json.loads(tc["function"]["arguments"])
            for msg in messages
            for tc in msg.get("tool_calls") or []
            if tc["function"]["name"] == "prepare_task"
        )
    if flag == "wrong action: prepare_event (calendar)" and not re.search(
        r"\b(?:work|personal) calendar\b", prompt, re.I
    ):
        return not any(
            "calendar" in json.loads(tc["function"]["arguments"])
            for msg in messages
            for tc in msg.get("tool_calls") or []
            if tc["function"]["name"] == "prepare_event"
        )
    return False


def arithmetic_error(answer: str) -> bool:
    cleaned = re.sub(r"(?<=\d),(?=\d{3}\b)", "", answer.replace("**", "").replace("$", ""))
    number = r"(\d+(?:\.\d+)?)"
    pattern = rf"(?:^|:\s*){number}\s*([+\-×])\s*{number}\s*=\s*{number}(?![\d%]|\.\d|\s*[-+×*/])"
    for left, op, right, total in re.findall(pattern, cleaned, re.MULTILINE):
        a, b, stated = map(Decimal, (left, right, total))
        expected = {"+": a + b, "-": a - b, "×": a * b}[op]
        if abs(stated - expected) > Decimal("0.005"):
            return True
    return False


def inspect_row(row: dict, episode: dict | None) -> tuple[set[str], set[str]]:
    flags, notes = set(), set()
    tools = json.loads(row["tools"])
    sim = build_simulator_for_episode(episode) if episode else None
    messages = row["messages"]
    if row.get("edge_case") == "math_logic" and arithmetic_error(messages[-1].get("content") or ""):
        flags.add("incorrect_numeric_equation")
    starts = [i for i, msg in enumerate(messages) if msg["role"] == "user"]
    if not starts or starts[0] != 1 or messages[0]["role"] != "system":
        return {"invalid_prefix"}, notes
    for i, (start, end) in enumerate(zip(starts, [*starts[1:], len(messages)], strict=True)):
        spec = episode
        if i and episode:
            follow = episode["follow_up_turns"][i - 1]
            spec = {**episode, **follow, "prompt": follow["user"]}
        turn = messages[start:end]
        try:
            result = review_turn(spec, turn, tools, sim)
        except ValueError as exc:
            if str(exc) != "Simulator observation drift":
                raise
            flags.add("simulator_observation_drift")
            break
        if not result.original_pass:
            flags.add("failed_reference_grade")
        for flag in result.flags:
            if discretionary(flag, turn[0]["content"], turn):
                notes.add(flag)
            else:
                flags.add(flag)
    return flags, notes


def index_of(texts) -> _NgramIndex:
    index = _NgramIndex()
    for text in texts:
        index.add(normalize_prompt(text))
    return index


def save_rows(path: Path, rows: list[dict]) -> str:
    with path.open("x") as dest:
        for row in rows:
            dest.write(json.dumps(row, ensure_ascii=False, separators=(",", ":")) + "\n")
    with path.open() as source:
        if not all(row == json.loads(line) for row, line in zip(rows, source, strict=True)):
            raise ValueError("JSONL round trip changed a row")
    return digest(path)


def split_keys(prompts: list[str], historical_first_request: bool) -> tuple[str, ...]:
    if not prompts or not all(isinstance(text, str) and text.strip() for text in prompts):
        raise ValueError("Expected nonempty user turns")
    turns = prompts[:1] if historical_first_request else prompts
    return tuple(normalize_prompt(text) for text in turns)


def run(grpo: Path, destination: Path, *, historical_first_request: bool = False) -> dict:
    if destination.exists():
        raise FileExistsError(destination)
    inputs = {}
    sources = {}
    for split in ("train", "validation"):
        path = Path(hf_hub_download(SFT_REPO, f"{split}.jsonl", repo_type="dataset", revision=REVISION))
        sources[split] = digest(path)
        inputs[split] = [json.loads(line) for line in path.read_text().splitlines()]
    rows = inputs["train"] + inputs["validation"]
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate source IDs")
    episodes = recover_sources(rows)
    pa, ood = suites()
    held_out = index_of(ep["prompt"] for ep in [*pa.values(), *ood.values()])
    grpo_reserved = load_holdout_prompts(grpo)
    validation_reserved = {normalize_prompt(requests(r)[0]) for r in inputs["validation"]}
    training_prompts = []
    grpo_test = {}
    manifest = json.loads((grpo / "manifest.json").read_text())
    for stage, group in manifest["stages"].items():
        for split in ("train", "test"):
            path = grpo / stage / f"{split}.parquet"
            if digest(path) != group[split]["sha256"]:
                raise ValueError(f"Unexpected GRPO digest for {stage}/{split}")
            prompts = [
                split_keys(requests({"messages": row["prompt"]}), historical_first_request)
                for row in pq.read_table(path, columns=["prompt"]).to_pylist()
            ]
            if split == "train":
                training_prompts.extend(text for group in prompts for text in group)
            else:
                grpo_test[stage] = prompts
    audit = {
        "source_revision": REVISION,
        "source_sha256": sources,
        "grpo_manifest_sha256": digest(grpo / "manifest.json"),
        "overlap_rule": "normalized first request, 8-word Jaccard >= 0.35 for validation eligibility",
        "reserved_grpo_families": len(grpo_reserved),
    }
    if not historical_first_request:
        audit["overlap_rule"] = "all normalized user turns, 8-word Jaccard >= 0.35 for validation eligibility"
    outcomes = []
    seen = set()
    validation_index = index_of(validation_reserved)
    reserved_index = index_of(grpo_reserved)
    training_index = index_of(training_prompts)
    destination.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=destination.parent) as tmp:
        folder = Path(tmp)
        for split, items in inputs.items():
            selected = []
            reasons, notes, diagnostics = Counter(), Counter(), Counter()
            for row in items:
                ep = episodes.get(row["id"])
                flags, warnings = inspect_row(row, ep)
                prompts = requests(row)
                key = normalize_prompt(prompts[0])
                if any(held_out.overlaps(normalize_prompt(p), 0.35) for p in prompts):
                    flags.add("benchmark_overlap")
                if split == "train":
                    if key in grpo_reserved:
                        flags.add("reserved_grpo_request")
                    if key in validation_reserved:
                        flags.add("reserved_sft_request")
                    diagnostics["near_or_exact_validation"] += validation_index.overlaps(key, 0.35)
                    diagnostics["near_or_exact_grpo_test"] += reserved_index.overlaps(key, 0.35)
                elif any(training_index.overlaps(p, 0.35) for p in split_keys(prompts, historical_first_request)):
                    flags.add("similar_training_request")
                fingerprint = hashlib.sha256(json.dumps(row["messages"], sort_keys=True).encode()).hexdigest()
                if fingerprint in seen:
                    flags.add("duplicate_transcript")
                if not flags:
                    seen.add(fingerprint)
                    selected.append(row)
                    if split == "train":
                        for prompt in split_keys(prompts, historical_first_request):
                            training_index.add(prompt)
                reasons.update(sorted(flags))
                notes.update(sorted(warnings))
                outcomes.append(
                    {
                        "id": row["id"],
                        "source": split,
                        "reconstructed": bool(ep),
                        "quarantine": sorted(flags),
                        "review_only": sorted(warnings),
                    }
                )
            if not selected:
                raise ValueError(f"No retained {split} rows")
            audit[split] = {
                "input": len(items),
                "worlds_matched": sum(r["id"] in episodes for r in items),
                "output": len(selected),
                "excluded": len(items) - len(selected),
                "reasons": dict(reasons),
                "review_only": dict(notes),
                "diagnostics": dict(diagnostics),
                "sources": dict(Counter(r["source_kind"] for r in selected)),
                "lost_edge_cases": sorted({r["edge_case"] for r in items} - {r["edge_case"] for r in selected}),
                "sha256": save_rows(folder / f"{split}.jsonl", selected),
            }
        audit["eligible_grpo_test_indices"] = {
            name: [i for i, group in enumerate(prompts) if not any(training_index.overlaps(p, 0.35) for p in group)]
            for name, prompts in grpo_test.items()
        }
        audit["decisions_sha256"] = save_rows(folder / "decisions.jsonl", outcomes)
        (folder / "manifest.json").write_text(json.dumps(audit, sort_keys=True, indent=2) + "\n")
        folder.rename(destination)
    return audit


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--grpo", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--historical-first-request", action="store_true")
    args = parser.parse_args()
    sys.stdout.write(
        json.dumps(run(args.grpo, args.output, historical_first_request=args.historical_first_request), indent=2)
        + "\n"
    )


if __name__ == "__main__":
    main()
