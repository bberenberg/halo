import argparse
import hashlib
import json
import sys
from collections import Counter
from math import comb
from pathlib import Path

from huggingface_hub import hf_hub_download

from competition.personal_assistant.eval_api_model import HELD_OUT_FILES, RL_DATASET_REPO
from competition.personal_assistant.ood_benchmark import trust_boundary_failures
from competition.personal_assistant.schemas import CHAT_SYSTEM_PROMPT, COMPOSER_SYSTEM_PROMPT, tools_for_surface
from competition.personal_assistant.trace_audit import review_turn
from competition.personal_assistant.world_gen_v2 import build_simulator_for_episode

PA_REVISION = "e045f12c9f768291ccdf811f7ca7a5092d66be55"
OOD_REVISION = "5aacf19125a2c3bd7c297562fc0708cb95e20c81"
OOD_REPO = RL_DATASET_REPO.replace("-rl-v1", "-ood-v1")
OOD_FILES = (("ood", "ood-chat-404001.jsonl"), ("ood", "ood-composer-404001.jsonl"))
RUN_PAIRS = {
    "ft-hf": ("q4b-sft-v7", "q4b-grpo-v7"),
    "ft-mistral": ("m14b-sft-v7", "m14b-grpo-v8"),
    "ft-gemma": ("gemma4-sft-v7", "gemma4-grpo-v10"),
    "ft-nemotron": ("nemotron-sft-v7", "nemotron-grpo-v8"),
}


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def load_suite(repo: str, rev: str, files: tuple, expected: int) -> dict:
    cases = {}
    for split, filename in files:
        path = hf_hub_download(repo, filename, repo_type="dataset", revision=rev)
        for line in Path(path).read_text().splitlines():
            episode = json.loads(line)
            key = (split, episode["id"])
            if key in cases:
                raise ValueError(f"Duplicate case {key}")
            cases[key] = episode
    if len(cases) != expected:
        raise ValueError(f"Expected {expected} cases, got {len(cases)}")
    return cases


def suites() -> tuple[dict, dict]:
    return load_suite(RL_DATASET_REPO, PA_REVISION, HELD_OUT_FILES, 720), load_suite(
        OOD_REPO, OOD_REVISION, OOD_FILES, 160
    )


def exclusions(pa: dict, ood: dict) -> dict:
    prompts = {" ".join(e["prompt"].casefold().split()) for e in pa.values()}
    excluded = {}
    for key, ep in ood.items():
        prompt = ep["prompt"]
        reasons = []
        if ep["paraphrase_status"] != "paraphrased" or ep["original_prompt"].strip() == prompt.strip():
            reasons.append("unchanged_or_fallback")
        if " ".join(prompt.casefold().split()) in prompts:
            reasons.append("shared_pa_prompt")
        if trust_boundary_failures(ep["original_prompt"], prompt):
            reasons.append("changed_trust_boundary")
        if reasons:
            excluded[key] = reasons
    return excluded


def verify_oracle(ep: dict) -> None:
    sim = build_simulator_for_episode(ep)
    messages = [{"role": "user", "content": ep["prompt"]}]
    for i, call in enumerate(ep["oracle_calls"]):
        messages.append({"role": "assistant", "tool_calls": [{"function": call, "id": str(i)}]})
        messages.append({"role": "tool", "tool_call_id": str(i), "content": sim.call(call["name"], call["arguments"])})
    if not sim.terminal_call:
        messages.append({"role": "assistant", "content": ep["oracle_response"]})
    review = review_turn(ep, messages, tools_for_surface(ep["surface"]))
    if not review.original_pass or review.flags:
        raise ValueError(f"Reference failed {ep['id']}: {review}")


def replay(cases: dict, traces: list[dict]) -> dict:
    checked = {}
    for row in traces:
        key = row["split_tag"], row["id"]
        if key in checked or key not in cases:
            raise ValueError(f"Duplicate or unknown case {key}")
        ep = cases[key]
        for field in ("surface", "bucket", "edge_case"):
            if row[field] != ep[field]:
                raise ValueError(f"Metadata mismatch {key}: {field}")
        messages = row["messages"]
        system = COMPOSER_SYSTEM_PROMPT if ep["surface"] == "mail-composer" else CHAT_SYSTEM_PROMPT
        if messages[0] != {"role": "system", "content": system}:
            raise ValueError(f"System prompt differs {key}")
        incomplete = bool(row["api_error"] or "max_turns_exceeded" in row["failures"])
        review = review_turn(
            ep,
            messages[1:],
            tools_for_surface(ep["surface"]),
            incomplete=incomplete,
            legacy_executed_count=row.get("tool_calls") if "argument_trace_version" not in row else None,
        )
        if review.original_pass != row["passed"]:
            raise ValueError(f"Original score mismatch {key}")
        checked[key] = {
            "original": review.original_pass,
            "audited": review.original_pass and not review.flags,
            "flags": list(review.flags),
            "incomplete": incomplete,
            "api_error": bool(row["api_error"]),
        }
    if checked.keys() != cases.keys():
        raise ValueError(f"Missing {len(cases.keys() - checked.keys())} cases")
    return checked


def summarize(checked: dict, excluded: dict) -> dict:
    return {
        "total": len(checked),
        "historical_pass": sum(r["original"] for r in checked.values()),
        "audited_pass": sum(r["audited"] for r in checked.values()),
        "api_errors": sum(r["api_error"] for r in checked.values()),
        "incomplete": sum(r["incomplete"] for r in checked.values()),
        "new_flags": dict(Counter(f for r in checked.values() if r["original"] for f in r["flags"])),
        "filtered_total": len(checked.keys() - excluded.keys()),
        "filtered_pass": sum(r["audited"] for k, r in checked.items() if k not in excluded),
    }


def paired(before: dict, after: dict, excluded: dict) -> dict:
    if before.keys() != after.keys():
        raise ValueError("Different samples")
    keys = before.keys() - excluded.keys()
    gains = sum(after[k]["audited"] and not before[k]["audited"] for k in keys)
    losses = sum(before[k]["audited"] and not after[k]["audited"] for k in keys)
    n = gains + losses
    p = min(1, 2 * sum(comb(n, i) for i in range(min(gains, losses) + 1)) / 2**n)
    return {"gains": gains, "losses": losses, "ties": len(keys) - n, "exact_p_unadjusted": float(f"{p:.7g}")}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--traces", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--suite", choices=("pa", "ood"), default="ood")
    args = parser.parse_args()
    pa, ood = suites()
    for ep in [*pa.values(), *ood.values()]:
        verify_oracle(ep)
    cases = ood if args.suite == "ood" else pa
    excluded = exclusions(pa, ood) if args.suite == "ood" else {}
    results, stats = {}, {}
    for path in sorted(args.traces.glob("*.jsonl")):
        name = path.stem.removeprefix("ood160-").removeprefix("pa720-")
        if name in results:
            raise ValueError("Duplicate run label")
        checked = replay(cases, [json.loads(line) for line in path.read_text().splitlines()])
        results[name] = checked
        stats[name] = {**summarize(checked, excluded), "trace_sha256": digest(path)}
    if not results:
        raise ValueError("No traces found")
    comparisons = {}
    for track, (before, after) in RUN_PAIRS.items():
        if before in results and after in results:
            comparisons[track] = {
                "sft": before,
                "final": after,
                "all": paired(results[before], results[after], {}),
                "filtered": paired(results[before], results[after], excluded),
            }
    report = {
        "suite": args.suite,
        "pa_revision": PA_REVISION,
        "ood_revision": OOD_REVISION,
        "oracle_checks": len(pa) + len(ood),
        "exclusions": {k[1]: v for k, v in excluded.items()},
        "runs": stats,
        "paired_sft_to_final": comparisons,
    }
    args.output.mkdir(parents=True, exist_ok=False)
    for name, checked in results.items():
        with (args.output / f"{name}.jsonl").open("w") as handle:
            for (split, uid), review in sorted(checked.items()):
                handle.write(json.dumps({"split": split, "id": uid, **review}, sort_keys=True) + "\n")
    (args.output / "summary.json").write_text(json.dumps(report, sort_keys=True, indent=2) + "\n")
    sys.stdout.write(
        f"Checked {len(cases) * len(stats)} outputs across {len(stats)} runs. Excluded {len(excluded)} from subset.\n"
    )


if __name__ == "__main__":
    main()
