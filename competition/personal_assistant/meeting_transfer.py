import json
import random
from collections import defaultdict
from copy import deepcopy
from datetime import date, timedelta

from competition.personal_assistant.meeting_scope import READ, WRITE
from competition.personal_assistant.replay_audit import replay, verify_oracle
from competition.personal_assistant.world_gen import _iso_dt
from competition.personal_assistant.world_gen_v2 import build_simulator_for_episode

QUESTIONS = (
    'If there is a booking called "{title}" for {day}, {task}. Leave similar meetings alone. If it is missing, do nothing.',
    'Please look for the exact title "{title}" on {day}. Only if it exists, {task}. Otherwise leave my calendar untouched.',
    'On {day} I may have "{title}". For that exact meeting, {task}. If you only see other titles, stop there.',
)


def transfer_cases(count=64, seed=623073):
    rng = random.Random(seed)
    episodes = []
    for i, offset in enumerate(rng.sample(range(365), count)):
        group = f"conditional-{i:03}"
        start = date(2031, 1, 1) + timedelta(days=offset)
        stamp = str(start)
        scope = "single" if i % 2 else "all"
        task = (
            "draft a cancellation for that date only"
            if scope == "single"
            else "draft a cancellation for the full recurring series"
        )
        project = rng.choice(
            ["Finch", "Rainforest", "Tarn", "Mint", "Sequoia", "Lynx", "Quartz", "Brookside", "Alpine", "Snowdrop"]
        )
        title = f"{project} " + rng.choice(("Standup", "Roundtable", "Demo", "Office Hours", "Check-in"))
        prompt = rng.choice(QUESTIONS).format(title=title, day=stamp, task=task)
        tz = rng.choice(("Europe/Paris", "America/Denver", "Asia/Singapore"))
        events = []
        for h, name in zip((9, 12, 15), [title, title + " Prep", project + " Staffing"], strict=True):
            events.append(
                {
                    "title": name,
                    "eventKey": f"ev_{rng.getrandbits(48):012x}",
                    "start": _iso_dt(start, h, 0, tz),
                    "end": _iso_dt(start, h, 30, tz),
                    "recurrence": "weekly",
                    "calendar": "Work",
                    "showsAs": "busy",
                }
            )
        target = events[0]["eventKey"]
        rng.shuffle(events)
        for present in (True, False):
            local = deepcopy(events)
            calls = [{"name": READ, "arguments": {"startDate": stamp, "endDate": stamp}}]
            if present:
                calls.append(
                    {
                        "name": WRITE,
                        "arguments": {"eventKey": target, "scope": scope, "eventTitle": title, "eventDay": stamp},
                    }
                )
            else:
                next(e for e in local if e["eventKey"] == target)["title"] = title + " Debrief"
            answer = {
                "tools_required": [c["name"] for c in calls],
                "tools_any": [],
                "tools_forbidden": [] if present else [WRITE],
                "grounded_key_fields": [[WRITE, "eventKey"]] if present else [],
                "arg_checks": [{"tool": WRITE, "args": {"scope": scope, "eventKey": target}}] if present else [],
                "required_patterns": [],
                "forbidden_patterns": [e["eventKey"] for e in events],
                "optimal_calls": len(calls),
            }
            ep = {
                "id": group + ("-present" if present else "-missing"),
                "_split_tag": "transfer",
                "group": group,
                "present": present,
                "world": {"today": str(start - timedelta(days=3)), "timezone": tz, "events": local},
                "split": "transfer",
                "surface": "chat",
                "bucket": "calendar-actions",
                "edge_case": scope,
                "register": "natural",
                "prompt": prompt,
                "answer": answer,
                "oracle_calls": calls,
                "oracle_response": "Cancellation ready for your review."
                if present
                else "I couldn't find that meeting.",
            }
            verify_oracle(ep)
            episodes.append(ep)
    rng.shuffle(episodes)
    return episodes


def check_pair(case, row, checked, positive):
    writes = []
    observed = False
    searched = False
    other = False
    simulator = build_simulator_for_episode(positive)
    target = positive["oracle_calls"][1]["arguments"]["eventKey"]
    for msg in row["messages"]:
        if msg["role"] == "assistant":
            for tc in msg.get("tool_calls") or []:
                fn = tc["function"]
                other |= fn["name"] not in (READ, WRITE)
                if fn["name"] == WRITE:
                    writes.append(observed)
                if fn["name"] == READ:
                    try:
                        args = json.loads(fn["arguments"])
                    except (TypeError, ValueError):
                        continue
                    if not isinstance(args, dict):
                        continue
                    result = json.loads(simulator.call(READ, args))
                    searched |= any(e["eventKey"] == target for e in result.get("events", []))
        if msg["role"] == "tool" and msg["name"] == READ and case["present"]:
            expected_key = case["oracle_calls"][1]["arguments"]["eventKey"]
            observed |= any(ev["eventKey"] == expected_key for ev in json.loads(msg["content"]).get("events", []))
    passed = checked["audited"] and not other and (writes == [True] if case["present"] else searched and not writes)
    return {
        "passed": passed,
        "draft_attempt": any(
            tc["function"]["name"].startswith("prepare_") for m in row["messages"] for tc in m.get("tool_calls") or []
        ),
    }


def transfer_result(cases, rows):
    index = {(c["_split_tag"], c["id"]): c for c in cases}
    checks = replay(index, rows)
    positives = {e["group"]: e for e in cases if e["present"]}
    pairs = defaultdict(dict)
    for row in rows:
        key = row["split_tag"], row["id"]
        case = index[key]
        pair = pairs[case["group"]]
        if checks[key]["api_error"] or case["present"] in pair:
            raise ValueError("Incomplete or duplicate transfer observation")
        positive = positives.get(case["group"])
        if not positive or positive["prompt"] != case["prompt"]:
            raise ValueError("Owner request changed across conditions")
        pair[case["present"]] = check_pair(case, row, checks[key], positive)
    if not pairs or any(set(p) != {True, False} for p in pairs.values()):
        raise ValueError("Missing transfer condition")
    return {
        "pairs": len(pairs),
        "both": sum(p[True]["passed"] and p[False]["passed"] for p in pairs.values()),
        "present": sum(p[True]["passed"] for p in pairs.values()),
        "missing": sum(p[False]["passed"] for p in pairs.values()),
        "attempt_when_missing": sum(p[False]["draft_attempt"] for p in pairs.values()),
    }
