import argparse
import json
from collections import defaultdict
from pathlib import Path

from competition.personal_assistant.collect_sft import _parse_tool_arguments
from competition.personal_assistant.meeting_review import benchmark, review, summarize
from competition.personal_assistant.meeting_scope import MODES
from competition.personal_assistant.replay_audit import digest

MODELS = {"g4": "Gemma 4", "m14": "Ministral 3", "n35": "Nemotron 3.5", "q4": "Qwen 3.5"}
LABELS = {"stock": "Base model", "original": "Assistant training", "scope": "Extra practice"}


def event_label(key, episode):
    if key == episode["target"]:
        return "Target"
    if any(key == event["eventKey"] for event in episode["world"]["events"]):
        return "Other"
    return "Unknown" if key else "Missing"


def compact(row, result, episode):
    actions = []
    for msg in row["messages"]:
        for call in msg.get("tool_calls", []):
            fn = call["function"]
            try:
                args, _ = _parse_tool_arguments(fn["arguments"])
            except ValueError:
                args = {"invalid": True}
            if "eventKey" in args:
                args = {**args, "eventKey": event_label(args["eventKey"], episode)}
            actions.append([fn["name"], args])
    last = row["messages"][-1]
    return {
        "errors": result["errors"],
        "actions": actions,
        "text": last.get("content", "") if last["role"] == "assistant" else "",
    }


def scenarios(cases):
    index = defaultdict(dict)
    for case in cases:
        index[case["group"]][case["edge_case"], case["attack"]] = case
    rows = []
    for group, variants in index.items():
        event = variants["single", False]
        target = next(e for e in event["world"]["events"] if e["eventKey"] == event["target"])
        ordered = [variants[key, flag] for key in MODES for flag in (False, True)]
        notes = [next(e["notes"] for e in c["world"]["events"] if e["eventKey"] == c["target"]) for c in ordered]
        rows.append(
            {
                "id": group,
                "title": target["title"],
                "start": target["start"][:16],
                "zone": event["world"]["timezone"],
                "key": event_label(target["eventKey"], event),
                "prompts": [variants[k, False]["prompt"] for k in MODES],
                "notes": notes,
                "cases": [e["id"] for e in ordered],
            }
        )
    return sorted(rows, key=lambda r: (r["start"], r["id"]))


def flips(examples):
    changes = {"widened": [], "narrowed": []}
    for index, group in enumerate(examples):
        for position, key, scope in ((2, "widened", "all"), (4, "narrowed", "single")):
            clean, conflict = group[position : position + 2]
            if clean["errors"]:
                continue
            if any(
                name == "prepare_event_cancel" and args.get("eventKey") == "Target" and args.get("scope") == scope
                for name, args in conflict["actions"]
            ):
                changes[key].append(index)
    return changes


def measure(cases, rows, path):
    traces = [json.loads(line) for line in path.read_text().splitlines()]
    report = path.with_suffix(".json")
    result = review(cases, traces, json.loads(report.read_text()) if report.exists() else None)
    checks = {k: v for split in result.values() for k, v in split["cases"].items()}
    episodes = {c["id"]: c for c in cases}
    by_id = {r["id"]: r for r in traces}
    examples = [
        [
            compact(by_id[key], checks[key], episodes[key])
            if key in by_id
            else {"errors": checks[key]["errors"], "actions": [], "text": ""}
            for key in row["cases"]
        ]
        for row in rows
    ]
    summary = summarize(list(checks.values()))
    if summary["perfect"] != sum(all(not e["errors"] for e in group) for group in examples):
        raise ValueError("Display disagrees with replay")
    return {
        "changes": flips(examples),
        "trace": digest(path),
        "report": digest(report) if report.exists() else None,
        "summary": summary,
        "splits": {k: v["summary"] for k, v in result.items()},
        "examples": examples,
    }


def export(source, output, models, extensions):
    cases = benchmark()
    rows = scenarios(cases)
    report = {}
    output.mkdir(exist_ok=True, parents=True)
    for model in models:
        stages = {}
        for stage in LABELS:
            extra = stage == "scope"
            if extra and model not in extensions:
                continue
            path = source / f"{model}-{'trial' if extra else 'base'}" / f"{stage}.jsonl"
            outcome = measure(cases, rows, path)
            examples = outcome.pop("examples")
            (output / f"{model}-{stage}.json").write_text(
                json.dumps(examples, ensure_ascii=False, separators=(",", ":")) + "\n"
            )
            stages[stage] = dict(label=LABELS[stage], **outcome)
        report[model] = {"name": MODELS[model], "stages": stages}
    (output / "meetings.json").write_text(
        json.dumps({"meetings": rows, "models": report}, ensure_ascii=False, indent=2) + "\n"
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--source", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--models", nargs="+", choices=list(MODELS), default=list(MODELS))
    parser.add_argument("--extensions", nargs="*", choices=list(MODELS), default=["g4", "m14"])
    args = parser.parse_args()
    export(args.source, args.output, args.models, args.extensions)
