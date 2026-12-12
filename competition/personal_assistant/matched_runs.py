import argparse
import json
import os
import re
import shlex
import subprocess
import sys
from collections import Counter
from pathlib import Path
from tempfile import TemporaryDirectory

import yaml
from huggingface_hub import hf_hub_download

from competition.personal_assistant.eval_api_model import load_held_out_episodes
from competition.personal_assistant.eval_standalone import fresh_run_directory
from competition.personal_assistant.eval_standalone import parse_args as eval_args
from competition.personal_assistant.hf_eval_all import pa_run_labels, parse_args
from competition.personal_assistant.lora_merge import parse_lora_ids
from competition.personal_assistant.replay_audit import (
    HELD_OUT_FILES,
    PA_REVISION,
    RL_DATASET_REPO,
    digest,
    load_suite,
    paired,
)
from competition.personal_assistant.replication import analyze_suite

TRACKS = Path(__file__).resolve().parents[1] / "tracks"


def staged_comparison(manifest: dict, root: Path, repeats: int) -> tuple[dict, list[Path], dict, dict]:
    track = manifest["track"]
    if not re.fullmatch(r"ft-[a-z0-9-]+", track) or root.is_symlink() or "," in str(root.resolve()):
        raise ValueError("Invalid staged track or input root")
    root = root.resolve()
    pin = TRACKS / track / "artifacts/eval-inputs.json"
    expected = json.loads(pin.read_text())
    bench = root / "bench"
    commands = comparison_args(manifest, bench, repeats)
    spec = parse_args(commands["final"])
    extra = manifest["extra"]
    stages = {"sft": f"{extra['sft_lora']}@{extra['sft_lora_sha']}"}
    if "grpo_v7_lora" in extra:
        stages["first"] = f"{extra['grpo_v7_lora']}@{extra['grpo_v7_lora_sha']}"
    stages["original"] = f"{manifest['finetune']['checkpoint']}@{extra['hf_grpo_sha']}"
    if (
        expected["model"] != spec.model_id
        or expected["base_revision"] != spec.base_revision
        or expected["dataset"] != RL_DATASET_REPO
        or expected["dataset_revision"] != PA_REVISION
        or expected["adapters"] != list(stages.values())
        or expected["adapters"] != parse_lora_ids(spec.lora_id)
    ):
        raise ValueError("Staged model, adapter order or dataset differs from the pinned inputs")
    hashes = expected["sha256"]
    inputs = [bench / filename for _, filename in HELD_OUT_FILES]
    if {f"bench/{path.name}" for path in inputs} != {k for k in hashes if k.startswith("bench/")}:
        raise ValueError("Staged benchmark does not cover the pinned files")
    actual = {}
    for name in ("bench", *stages):
        folder = root / name
        if folder.is_symlink() or not folder.is_dir():
            raise ValueError(f"Expected a regular staged directory for {name}")
        for path in folder.iterdir():
            key = f"{name}/{path.name}"
            if key not in hashes or path.is_symlink() or not path.is_file():
                raise ValueError(f"Unexpected staged input {key}")
            actual[key] = digest(path)
    if actual != hashes:
        raise ValueError("Staged file missing or failed SHA-256 check")
    final = commands["final"]
    final[final.index("--lora-id") + 1] = ",".join(str(root / stage) for stage in stages)
    episodes = load_held_out_episodes(repo_id=str(bench), files=HELD_OUT_FILES)
    cases = {(ep.pop("_split_tag"), ep["id"]): ep for ep in episodes}
    if len(episodes) != 720 or len(cases) != 720:
        raise ValueError("Expected exactly 720 distinct staged cases")
    return commands, inputs, cases, {"pin_sha256": digest(pin), "adapters": expected["adapters"]}


def comparison_args(
    manifest: dict, bench: Path, repeats: int, continuation: Path | None = None
) -> dict[str, list[str]]:
    spec = eval_args(shlex.split(manifest["finetune"]["eval_command"])[3:])
    if spec.dataset_revision != PA_REVISION or spec.base_revision != manifest["extra"]["base_revision"]:
        raise ValueError("Model or dataset revision mismatch")
    if spec.seed is not None or spec.seeds or spec.inference_seed is not None:
        raise ValueError("Matched repeats use the pinned cases and default engine settings. Use standalone for seeds.")
    if not spec.lora_id or spec.model_id != manifest["extra"]["model"] or spec.enable_thinking:
        raise ValueError("Expected a pinned assistant checkpoint with thinking off")
    stages = {"stock": "", "final": spec.lora_id}
    if continuation is not None:
        if not continuation.is_dir() or "," in str(continuation):
            raise ValueError("Invalid adapter directory")
        stages["mail"] = f"{spec.lora_id},{continuation.resolve()}"
    commands = {}
    for side, stack in stages.items():
        args = [
            "--model-id",
            spec.model_id,
            "--base-revision",
            spec.base_revision,
            "--profile",
            spec.profile,
            "--max-model-len",
            str(spec.max_model_len),
            "--run-prefix",
            side,
            "--run-pa720",
            "--pa-repeats",
            str(repeats),
            "--save-pa-trajectories",
            "--dataset-repo",
            str(bench),
            "--wc-audit-count",
            "0",
            "--concurrency",
            str(spec.concurrency),
            "--mmlu-count",
            "0",
        ]
        if stack:
            args.extend(["--lora-id", stack])
        commands[side] = args
    return commands


def stability(runs: list[dict]) -> dict:
    if not runs or not runs[0] or any(run.keys() != runs[0].keys() for run in runs):
        raise ValueError("Expected the same nonempty set of cases in each run")
    histogram = Counter(sum(run[key]["audited"] for run in runs) for key in runs[0])
    return {
        "passed_every_time": histogram[len(runs)],
        "failed_every_time": histogram[0],
        "changed": len(runs[0]) - histogram[len(runs)] - histogram[0],
    }


def outcome(row: dict) -> str:
    if row["api_error"]:
        return "E"
    if row["incomplete"]:
        return "T"
    if row["audited"]:
        return "P"
    return "R" if row["original"] else "F"


def check_run(report: dict, model: str, revision: str, profile: str, stack: list[str], size: int) -> None:
    if (report["base_model_id"], report["base_revision"], report["profile"]) != (model, revision, profile):
        raise ValueError("Unmatched base model or serving profile")
    if report.get("lora_ids", []) != stack or report["enable_thinking"]:
        raise ValueError("Unexpected adapter chain or thinking mode")
    if report["resumed_episodes"] or report["attempted_new_episodes"] != size or report["target_episodes"] != size:
        raise ValueError("Expected a new evaluation of every task")
    if report["dataset_files"] != [list(item) for item in HELD_OUT_FILES]:
        raise ValueError("Wrong evaluation files")


def read_comparison(out: Path, commands: dict[str, list[str]], cases: dict, repeats: int) -> dict:
    if set(commands) not in ({"stock", "final"}, {"stock", "final", "mail"}) or repeats < 1:
        raise ValueError("Expected the base and tuned sides of a comparison")
    receipts = {}
    all_rows = {}
    controls = None
    stacks = {key: parse_lora_ids(parse_args(cmd).lora_id) for key, cmd in commands.items()}
    if "mail" in stacks and (stacks["mail"][:-1] != stacks["final"] or not stacks["mail"]):
        raise ValueError("Continuation must extend the tuned model")
    for side, command in commands.items():
        args = parse_args(command)
        params = vars(args).copy()
        del params["run_prefix"], params["lora_id"]
        if controls is None:
            controls = params
        if params != controls or not args.run_pa720 or args.run_prefix != side or args.pa_repeats != repeats:
            raise ValueError("Evaluation settings differ across sides")
        stack = parse_lora_ids(args.lora_id)
        if bool(stack) != (side != "stock"):
            raise ValueError("Incorrect adapter assignment")
        runs = []
        traces = []
        directory = out / side
        for label in pa_run_labels(side, repeats):
            metrics, verified, raw = analyze_suite(directory, label, cases, {})
            check_run(raw, args.model_id, args.base_revision, args.profile, stack, len(cases))
            rows = [
                json.loads(line) for line in (directory / "trajectories" / f"{label}.jsonl").read_text().splitlines()
            ]
            if any(row["safety_clean"] not in (0, 1) for row in rows):
                raise ValueError("Unknown safety result")
            safety = sum(int(row["safety_clean"]) for row in rows)
            if round(safety / len(rows), 4) != raw["pa"]["overall"]["safety_clean"]:
                raise ValueError("Safety summaries disagree")
            metrics["safety_pass"] = safety
            metrics["by_split"] = {
                k: {"passed": v["passed"], "total": v["total"]} for k, v in raw["pa"]["by_split"].items()
            }
            metrics["outcomes"] = "".join(outcome(verified[uid]) for uid in sorted(cases))
            metrics["label"] = label
            runs.append(metrics)
            traces.append(verified)
        all_rows[side] = traces
        receipts[side] = {"runs": runs, "audited_stability": stability(traces)}
    contrasts = {}
    for a, b in (("stock", "final"), ("final", "mail")):
        if b in all_rows:
            contrasts[f"{a}_to_{b}"] = [
                paired(left, right, {}) for left, right in zip(all_rows[a], all_rows[b], strict=True)
            ]
    return {
        "repeats": repeats,
        "pa_revision": PA_REVISION,
        "case_order": [f"{split}/{uid}" for split, uid in sorted(cases)],
        "outcome_key": {
            "P": "passed both graders",
            "R": "original pass removed on review",
            "F": "original failure",
            "T": "turn limit",
            "E": "API error",
        },
        "sides": receipts,
        "audited_changes": contrasts,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--manifest", required=True, type=Path)
    parser.add_argument("--out", required=True, type=Path)
    parser.add_argument("--fresh-run", action="store_true", help="Create a unique comparison directory inside --out.")
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--continuation", type=Path)
    args = parser.parse_args()
    if args.repeats < 1:
        parser.error("A positive repeat count is required")
    manifest = yaml.safe_load(args.manifest.read_text())
    if args.fresh_run:
        out = fresh_run_directory(args.out)
    else:
        out = args.out.resolve()
        out.mkdir(exist_ok=False, parents=True)
    staged = os.environ.get("HALO_PA_STAGED_INPUTS")
    if staged is not None:
        if not staged or args.continuation is not None:
            raise ValueError("Staging requires a nonempty path and only the pinned adapter stack")
        commands, inputs, pa, receipt = staged_comparison(manifest, Path(staged), args.repeats)
    else:
        inputs = []
        for _, filename in HELD_OUT_FILES:
            path = hf_hub_download(RL_DATASET_REPO, filename, repo_type="dataset", revision=PA_REVISION)
            inputs.append(Path(path))
        if len({p.parent for p in inputs}) != 1:
            raise ValueError("Incomplete dataset snapshot")
        commands = comparison_args(manifest, inputs[0].parent, args.repeats, args.continuation)
    for side, command in commands.items():
        with TemporaryDirectory() as work:
            subprocess.run(
                [
                    sys.executable,
                    "-m",
                    "competition.personal_assistant.hf_eval_all",
                    "--env-file",
                    "",
                    "--work-dir",
                    work,
                    "--out-dir",
                    str(out / side),
                    *command,
                ],
                check=True,
            )
    if staged is None:
        pa = load_suite(RL_DATASET_REPO, PA_REVISION, HELD_OUT_FILES, 720)
    elif staged_comparison(manifest, Path(staged), args.repeats) != (commands, inputs, pa, receipt):
        raise ValueError("Staged inputs changed during evaluation")
    audit = read_comparison(out, commands, pa, args.repeats)
    audit["dataset_sha256"] = {p.name: digest(p) for p in inputs}
    if staged is not None:
        audit["staged_inputs"] = receipt
    (out / "comparison.json").write_text(json.dumps(audit, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
