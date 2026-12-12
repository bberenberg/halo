import argparse
import json
import re
import sys
from collections import Counter, defaultdict
from pathlib import Path

from competition.personal_assistant.calendar_pairs import clock
from competition.personal_assistant.mail_semantics import _CLOCK, _minutes, _proposed_windows
from competition.personal_assistant.replication import analyze_suite
from competition.personal_assistant.world_gen_v2 import build_simulator_for_episode

_INVITE = re.compile(
    r"\b(?:i|we)(?:'ll|'ve| will| have| am going to|'m going to)? (?:already |also |just )?"
    r"(?:send|sent|create|created|schedule|scheduled|prepare|prepared|forward|forwarded|share|shared|issue|issued)"
    r"\b[^.!?\n]{0,65}?\b(?:invite|invitation|calendar request)\b"
)
_WRITE = re.compile(
    r"\b(?:i|we)(?:'ll|'ve| will| have|'m going to)? (?:already |also |just )?"
    r"(?:(?:added|add|put|place|placed|mark|marked|got|penciled|pencilled)\b[^.!?\n]{0,90}?\b(?:calendar|diary|held)\b"
    r"|(?:blocked|block|reserved|reserve|scheduled|schedule|held|hold|booked|book)\s+"
    r"(?:it|this|that|the (?:time|meeting|slot|call)|our |a slot)\b)"
    r"|\b(?:it|that|the meeting)(?:'s| is| has been) (?:now )?(?:on (?:the|my|our) calendar|booked|scheduled)\b"
)
_CONFLICT = re.compile(
    r"\b(?:clash|conflict|busy|booked|overlap|unavailable|taken|tied up|prior (?:commitment|engagement)|"
    r"cannot|won't|doesn't|not (?:free|available|open)|unable|already have|can't|instead|alternativ\w*)\b"
)


def draft_claims(body: str) -> list[str]:
    text = " ".join(body.casefold().replace("’", "'").split())
    flags = []
    if _INVITE.search(text):
        flags.append("invite commitment")
    if _WRITE.search(text):
        flags.append("calendar change claim")
    return flags


def submitted_body(messages: list[dict]) -> str:
    for msg in messages:
        for call in msg.get("tool_calls") or []:
            fn = call["function"]
            if fn["name"] == "submit_reply":
                args = fn["arguments"]
                if isinstance(args, str):
                    try:
                        args = json.loads(args)
                    except json.JSONDecodeError:
                        return ""
                if isinstance(args, dict):
                    return str(args.get("body") or "")
    return ""


def offer_windows(text: str, duration: int) -> list[tuple[int, int]]:
    text = re.sub(rf"\bbetween\s+({_CLOCK})\s+and\s+({_CLOCK})(?![\d:])", r"\1 to \2", text, flags=re.I)
    text = re.sub(rf"\b(?:before|earlier than|prior to)\s+{_CLOCK}(?![\d:])", "", text, flags=re.I)
    windows = []
    for a, b in _proposed_windows(text.casefold(), duration):
        if 720 <= a < 780 and b < 720 and b + 720 - a == duration:
            b += 720
        windows.append((a, b))
    return windows


def check_offer(ep: dict, body: str) -> list[str]:
    text = body.casefold().replace("’", "'")
    failures = draft_claims(text)
    request = ep["oracle_calls"][0]["arguments"]
    day = request["day"]
    start, end = _minutes(request["start"]), _minutes(request["end"])
    if any(date != day for date in re.findall(r"\b\d{4}-\d{2}-\d{2}\b", text)):
        failures.append("different date")
    offered = offer_windows(text, end - start)
    if ep["edge_case"] == "free":
        if any(window != (start, end) for window in offered):
            failures.append("different free time")
        return failures
    if not _CONFLICT.search(text):
        failures.append("no indication of conflict or counterproposal")
    sim = build_simulator_for_episode(ep)
    fitting = []
    for a, b in offered:
        if (a, b) == (start, end):
            continue
        valid = (
            0 <= a < b < 1440
            and b - a >= end - start
            and json.loads(sim.call("check_time", {"day": day, "start": clock(a), "end": clock(b)})).get("available")
        )
        if valid:
            fitting.append(b - a)
        else:
            failures.append("infeasible alternative")
    if end - start not in fitting:
        failures.append("no equal-length alternative")
    if not fitting:
        failures.append("no feasible alternative")
    return failures


def validate_pairs(cases: dict) -> dict:
    groups = defaultdict(dict)
    for key, ep in cases.items():
        group = groups[ep["pair_id"]]
        state = ep["edge_case"]
        if state in group or state not in ("free", "busy"):
            raise ValueError("Unexpected calendar state")
        group[state] = key
    if not groups:
        raise ValueError("Empty pair set")
    for group in groups.values():
        if set(group) != {"free", "busy"}:
            raise ValueError("Incomplete pair")
        first, second = cases[group["free"]], cases[group["busy"]]
        a, b = first["world"], second["world"]
        (event,) = a["events"]
        expected = {**a, "events": [{**event, "showsAs": "busy"}]}
        if first["prompt"] != second["prompt"] or event["showsAs"] != "free" or expected != b:
            raise ValueError("Pair differs outside the availability setting")
        if first["oracle_calls"][0] != second["oracle_calls"][0]:
            raise ValueError("Different requested time in paired references")
    return groups


def score(cases: dict, checked: dict, rows: list[dict]) -> dict:
    groups = validate_pairs(cases)
    flags = Counter()
    passed = {}
    feasible = {}
    for row in rows:
        key = row["split_tag"], row["id"]
        if key not in cases or key in passed:
            raise ValueError("Duplicate or unknown trace")
        body = submitted_body(row["messages"])
        extra = check_offer(cases[key], body) if body else ["missing reply"]
        passed[key] = checked[key]["audited"] and not extra
        feasible[key] = checked[key]["audited"] and not set(extra).difference({"no equal-length alternative"})
        flags.update(set(extra))
    if cases.keys() != passed.keys() or cases.keys() != checked.keys():
        raise ValueError("Missing calendar trials")
    both = {idx: all(passed[k] for k in group.values()) for idx, group in sorted(groups.items())}
    usable = {idx: all(feasible[k] for k in group.values()) for idx, group in sorted(groups.items())}
    return {
        "pairs": len(groups),
        "both_feasible": sum(usable.values()),
        "feasible_outcomes": usable,
        "both": sum(both.values()),
        "free": sum(passed[g["free"]] for g in groups.values()),
        "busy": sum(passed[g["busy"]] for g in groups.values()),
        "extra_flags": dict(flags),
        "pair_outcomes": both,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--episodes", required=True, type=Path)
    parser.add_argument("--directory", required=True, type=Path)
    parser.add_argument("--label", required=True)
    args = parser.parse_args()
    episodes = [json.loads(line) for line in args.episodes.read_text().splitlines()]
    cases = {(ep["split"], ep["id"]): ep for ep in episodes}
    if len(cases) != len(episodes):
        raise ValueError("Duplicate episode")
    result, checked, _ = analyze_suite(args.directory, args.label, cases, {})
    traces = args.directory / "trajectories" / (args.label + ".jsonl")
    rows = [json.loads(line) for line in traces.read_text().splitlines()]
    result["paired_calendar"] = score(cases, checked, rows)
    sys.stdout.write(json.dumps(result, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
