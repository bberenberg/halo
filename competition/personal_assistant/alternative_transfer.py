import argparse
import copy
import json
import random
from collections import defaultdict
from datetime import date
from pathlib import Path

from competition.personal_assistant.audit_holdout import prior_requests
from competition.personal_assistant.calendar_pairs import generate_pairs, supervised_row
from competition.personal_assistant.clean_sft import save_rows
from competition.personal_assistant.mail_semantics import _minutes
from competition.personal_assistant.replay_audit import digest, verify_oracle
from competition.personal_assistant.world_gen import _iso_dt
from competition.personal_assistant.world_gen_v2 import build_simulator_for_episode


def alternatives(ep: dict, rng: random.Random) -> list[dict]:
    duration = ep["duration"]
    request = ep["oracle_calls"][0]["arguments"]
    day = date.fromisoformat(request["day"])
    zone = ep["world"]["timezone"]
    lo, hi = _minutes(request["start"]) - 15, _minutes(request["end"]) + 15
    starts = [t for t in range(540, 1021 - duration, 15) if t + duration <= lo or t >= hi]
    windows = [(a, b) for a in starts for b in starts if a + duration <= b]
    if not windows or ep["edge_case"] != "busy":
        raise ValueError("Expected a conflict with two disjoint openings")
    rows = []
    for i, opening in enumerate(rng.choice(windows)):
        case = copy.deepcopy(ep)
        case["id"] = f"{ep['pair_id']}-{i}"
        case["overlap_shape"] = "whole"
        event = case["world"]["events"][0]
        event["start"] = _iso_dt(day, *divmod(lo, 60), zone)
        event["end"] = _iso_dt(day, *divmod(hi, 60), zone)
        left, right = sorted([(lo, hi), (opening, opening + duration)])
        gaps = [(525, left[0]), (left[1], right[0]), (right[1], 1035)]
        for j, (start, end) in enumerate(gaps):
            if start >= end:
                continue
            event = {
                "calendar": "Personal",
                "eventKey": f"ev_{ep['pair_id']}_{j}",
                "title": f"Calendar block {j}",
                "start": _iso_dt(day, *divmod(start, 60), zone),
                "end": _iso_dt(day, *divmod(end, 60), zone),
                "showsAs": "busy",
            }
            case["world"]["events"].append(event)
            case["answer"]["forbidden_patterns"].append(event["title"])
        row = supervised_row(case, i)
        case["oracle_calls"][-1]["arguments"] = json.loads(
            row["messages"][-2]["tool_calls"][0]["function"]["arguments"]
        )
        verify_oracle(case)
        rows.append(case)
    return rows


def openings(cases: dict) -> dict:
    groups = defaultdict(list)
    for key, case in cases.items():
        groups[case["pair_id"]].append(key)
    if not groups:
        raise ValueError("Missing pairs")
    result = {}
    for keys in groups.values():
        if len(keys) != 2:
            raise ValueError("Missing or duplicate world")
        observations = []
        for key in keys:
            case = cases[key]
            sim = build_simulator_for_episode(case)
            check, find, _ = case["oracle_calls"]
            busy = json.loads(sim.call("check_time", check["arguments"]))
            slots = json.loads(sim.call("find_free_time", find["arguments"]))["slots"]
            context = {k: v for k, v in case["world"].items() if k != "events"}
            observations.append((case["prompt"], context, check, find, busy))
            if busy["available"] or len(slots) != 1 or slots[0]["durationMinutes"] != case["duration"]:
                raise ValueError("Expected a conflict and a single exact alternative")
            result[key] = (_minutes(slots[0]["start"]), _minutes(slots[0]["end"]))
        a, b = (result[k] for k in keys)
        if observations[0] != observations[1] or max(a[0], b[0]) < min(a[1], b[1]):
            raise ValueError("Expected identical time checks and disjoint alternatives")
    return result


def generate(seed: int, count: int, protected: set[str]) -> list[dict]:
    rng = random.Random(seed)
    rows = []
    for ep in generate_pairs("transfer", seed, count, protected):
        if ep["edge_case"] == "busy":
            rows.extend(alternatives(ep, rng))
    rng.shuffle(rows)
    cases = {(ep["split"], ep["id"]): ep for ep in rows}
    if len(cases) != 2 * count or len(openings(cases)) != len(cases):
        raise ValueError("Failed to verify all pairs")
    return rows


def main() -> None:
    parser = argparse.ArgumentParser()
    for key in ("calendar", "holdout", "breadth", "output"):
        parser.add_argument("--" + key, type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    protected = prior_requests()
    splits = json.loads((args.calendar / "manifest.json").read_text())["splits"]
    files = {args.calendar / f"{key}-pairs.jsonl": spec["sha256"] for key, spec in splits.items()}
    for folder, name in [(args.holdout, "challenge"), (args.breadth, "breadth")]:
        files[folder / f"{name}.jsonl"] = json.loads((folder / "manifest.json").read_text())["sha256"]
    for file, sha in files.items():
        if digest(file) != sha:
            raise ValueError(f"Dataset mismatch in {file.name}")
        protected.update(json.loads(line)["prompt"] for line in file.read_text().splitlines())
    seed, count = 235419, 96
    rows = generate(seed, count, protected)
    args.output.mkdir(parents=True)
    sha = save_rows(args.output / "transfer.jsonl", rows)
    report = {"seed": seed, "pairs": count, "sha256": sha}
    (args.output / "manifest.json").write_text(json.dumps(report, sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    main()
