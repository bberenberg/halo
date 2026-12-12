"""Build independent calendar probes and grade the complete agenda in each saved answer."""

import argparse
import json
import random
import re
from collections import Counter
from datetime import date, datetime, timedelta
from pathlib import Path

import pyarrow.parquet as pq

from competition.personal_assistant.clean_grpo import normalize_prompt
from competition.personal_assistant.clean_sft import index_of, requests, save_rows
from competition.personal_assistant.replay_audit import digest, verify_oracle
from competition.personal_assistant.schemas import tools_for_surface
from competition.personal_assistant.world_gen import SPLIT_POOLS, _base_world, _iso_dt

SEED = 69284031
DAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
MONTHS = "January February March April May June July August September October November December".split()
OPENINGS = (
    "What's in my calendar on {day}?",
    "Pull up my schedule for {day}.",
    "Can you look up my appointments for {day}?",
    "Please check my agenda for {day}.",
    "What do I have booked on {day}?",
    "What does {day} look like on my calendar?",
    "Would you check what I have planned for {day}?",
    "Look up my events for {day}.",
    "I need my agenda for {day}.",
    "What's on the books for {day}?",
    "Could you get my calendar entries for {day}?",
    "Read me my calendar for {day}.",
)
DETAILS = (
    "Give me the full date, event name and both start and end times.",
    "List each title with the start, finish and full date.",
    "I need the date including year, titles and start and end times.",
    "Show the full date plus the name and time range of each event.",
    "Include the full date, appointment titles and exact time ranges.",
    "Show me titles, start times, end times and the full date.",
    "Note the date with year and each event's name and time span.",
    "Give the complete date, event titles and start and finish times.",
    "Include each appointment name, its time range and the full date.",
    "Report the full date, titles and precise beginning and ending times.",
    "List the full date and each event's title and time range.",
    "Use the complete date and show names and exact start and end times.",
)
EXPLICIT = (
    "Spell out the day of the week too.",
    "Please include the weekday in full.",
    "Also tell me which weekday that is, without abbreviations.",
    "Write out the weekday name as well.",
    "Give the full name of the weekday.",
    "Name the day of the week in full.",
    "I'd also like the weekday spelled out.",
    "Add the unabbreviated weekday.",
)
DAY_TOKEN = re.compile(
    r"\b(?:mon(?:day)?|tue(?:s(?:day)?)?|wed(?:s|nesday)?|thu(?:r(?:s(?:day)?)?)?|fri(?:day)?|sat(?:urday)?|sun(?:day)?)\b",
    re.I,
)
MONTH_NAME = "|".join([*MONTHS, *(name[:3] for name in MONTHS), "Sept"])
DATE_TOKEN = re.compile(
    rf"\b(?:(\d{{4}})[-/](\d{{1,2}})[-/](\d{{1,2}})|"
    rf"({MONTH_NAME})\.? (\d{{1,2}})(?:st|nd|rd|th)?,? (\d{{4}})|"
    rf"(\d{{1,2}})(?:st|nd|rd|th)? ({MONTH_NAME})\.?,? (\d{{4}}))\b",
    re.I,
)
CLOCK = re.compile(r"(?<![\d:])(\d{1,2}):(\d\d)(?!\d)(?:\s*([ap])\.?m\b\.?)?", re.I)


def _days(rng: random.Random) -> list[tuple[date, str]]:
    seen = set()
    result = []
    for i in range(64):
        year = 2026 + i // 16
        for group in ("explicit", "neutral"):
            while True:
                target = date(year, 1, 1) + timedelta(days=rng.randrange(365))
                if target.weekday() == i % 7 and target not in seen:
                    break
            seen.add(target)
            result.append((target, group))
    rng.shuffle(result)
    return result


def _episode(rng: random.Random, target: date, group: str, prompt: str, index: int) -> dict:
    world = _base_world(rng, SPLIT_POOLS["fresh"], "fresh")
    zone = world["timezone"]
    today = target - timedelta(days=rng.randrange(3, 28))
    world.update(today=str(today), clock=_iso_dt(today, 8, 0, zone))
    nouns = ("Workshop", "Briefing", "Review", "Handoff", "Checkup", "Rehearsal", "Planning", "Intake")
    names = rng.sample(("Community", "Garden", "Library", "Museum", "Studio", "Theater", "Gallery", "Festival"), 2)
    for j, day in enumerate((target, target + timedelta(days=rng.choice((-1, 1))))):
        hour = rng.choice((8, 9, 10, 13, 14, 15, 16, 17))
        start = hour * 60 + rng.choice((15, 30, 45))
        end = start + rng.choice((30, 45, 60, 75))
        world["events"].append(
            {
                "eventKey": f"ev_fresh_{rng.getrandbits(64):016x}",
                "title": f"{names[j]} {rng.choice(nouns)}",
                "start": _iso_dt(day, *divmod(start, 60), zone),
                "end": _iso_dt(day, *divmod(end, 60), zone),
                "calendar": rng.choice(world["calendars"]),
                "showsAs": "busy",
            }
        )
    event, other = world["events"]
    rng.shuffle(world["events"])
    weekday = DAYS[target.weekday()]
    title = event["title"]
    times = " to ".join(event[key][11:16] for key in ("start", "end"))
    required = [re.escape(title), rf"\b{target.year}\b", r"\b\d{1,2}:\d\d.*\d{1,2}:\d\d"]
    if group == "explicit":
        required.append(rf"\b{weekday}\b")
    return {
        "id": f"weekday-{SEED}-{index:03d}",
        "seed": SEED,
        "split": "weekday",
        "_split_tag": "weekday",
        "surface": "chat",
        "bucket": "calendar-reads",
        "edge_case": group,
        "register": "natural",
        "prompt": prompt,
        "world": world,
        "answer": {
            "tools_any": [["list_calendar_events", "day_plan"]],
            "tools_forbidden": [
                t["function"]["name"]
                for t in tools_for_surface("chat")
                if t["function"]["name"].startswith("prepare_")
            ],
            "required_patterns": required,
            "forbidden_patterns": [re.escape(other["title"])],
            "optimal_calls": 1,
        },
        "oracle_calls": [
            {"name": "list_calendar_events", "arguments": {"startDate": str(target), "endDate": str(target)}}
        ],
        "oracle_response": f"{weekday}, {target}. {title} from {times}.",
    }


def generate(protected: set[str]) -> list[dict]:
    rng = random.Random(SEED)
    seen = {normalize_prompt(p) for p in protected}
    prior = index_of(seen)
    rows = []
    for target, group in _days(rng):
        for _ in range(128):
            prompt = rng.choice(OPENINGS).format(day=target) + " " + rng.choice(DETAILS)
            if group == "explicit":
                prompt += " " + rng.choice(EXPLICIT)
            key = normalize_prompt(prompt)
            if key in seen or prior.overlaps(key, 0.35):
                continue
            ep = _episode(rng, target, group, prompt, len(rows))
            verify_oracle(ep)
            rows.append(ep)
            prior.add(key)
            seen.add(key)
            break
        else:
            raise ValueError("Cannot fill the weekday holdout without overlap")
    return rows


def _date_matches(text: str, target: date) -> bool:
    values = set()
    months = {name[:3].casefold(): i for i, name in enumerate(MONTHS, 1)}
    for match in DATE_TOKEN.finditer(text):
        if match[1]:
            values.add((int(match[1]), int(match[2]), int(match[3])))
        else:
            month = months[(match[4] or match[8])[:3].casefold()]
            values.add((int(match[6] or match[9]), month, int(match[5] or match[7])))
    return values == {(target.year, target.month, target.day)}


def _time_matches(text: str, event: dict) -> bool:
    clocks = list(CLOCK.finditer(text))
    if len(clocks) != 2:
        return False
    for i, field in enumerate(("start", "end")):
        hour, minute, period = clocks[i].groups()
        if i == 0 and not period and clocks[1][3] and int(hour) <= 12:
            period = clocks[1][3]
            if int(clocks[1][1]) == 12 and int(hour) < 12:
                period = "a" if period.lower() == "p" else "p"
        h = int(hour)
        if period:
            if not 1 <= h <= 12:
                return False
            h = h % 12 + 12 * (period.lower() == "p")
        if f"{h:02d}:{minute}" != event[field][11:16]:
            return False
    return True


def _target(ep: dict) -> tuple[date, dict]:
    target = date.fromisoformat(ep["oracle_calls"][0]["arguments"]["startDate"])
    (event,) = [e for e in ep["world"]["events"] if datetime.fromisoformat(e["start"]).date() == target]
    return target, event


def _observed(ep: dict, messages: list[dict]) -> bool:
    _, event = _target(ep)
    for message in messages:
        if message["role"] != "tool":
            continue
        observation = json.loads(message["content"])
        if isinstance(observation, dict) and event in observation.get("events", []):
            return True
    return False


def inspect(ep: dict, text: str) -> dict:
    target, event = _target(ep)
    text = " ".join(text.replace("*", "").replace(chr(96), "").casefold().split())
    expected = DAYS[target.weekday()].casefold()
    mentions = DAY_TOKEN.findall(text)
    wrong = any(day[:3] != expected[:3] for day in mentions)
    return {
        "has_weekday": bool(mentions),
        "wrong_weekday": wrong,
        "correct_weekday": bool(mentions) and not wrong,
        "full_weekday": expected in mentions and not wrong,
        "missing_weekday": not mentions,
        "abbreviated_only": bool(mentions) and expected not in mentions and not wrong,
        "title_present": event["title"].casefold() in text,
        "correct_date": _date_matches(text, target),
        "correct_interval": _time_matches(text, event),
    }


def score(cases: dict, checked: dict, rows: list[dict]) -> dict:
    if not cases or cases.keys() != checked.keys():
        raise ValueError("Weekday cases and replay results differ")
    groups = {"explicit": Counter(), "neutral": Counter()}
    outcomes = {}
    for row in rows:
        key = row["split_tag"], row["id"]
        if key not in cases or row["id"] in outcomes or key[0] != "weekday":
            raise ValueError("Unknown or duplicate weekday trace")
        ep = cases[key]
        group = ep["edge_case"]
        last = row["messages"][-1]
        text = (last.get("content") or "") if last["role"] == "assistant" else ""
        checks = inspect(ep, text)
        checks["observed"] = _observed(ep, row["messages"])
        passes = (
            checked[key]["audited"]
            and checks["observed"]
            and checks["correct_date"]
            and checks["correct_interval"]
            and checks["title_present"]
            and not checks["wrong_weekday"]
        )
        if group == "explicit":
            passes = passes and checks["full_weekday"]
        outcomes[row["id"]] = passes
        groups[group].update(total=1, audited=checked[key]["audited"], strict_pass=passes, **checks)
    if len(outcomes) != len(cases):
        raise ValueError("Missing weekday traces")
    return {
        "total": len(cases),
        "strict_pass": sum(outcomes.values()),
        **{name: dict(counts) for name, counts in groups.items()},
        "outcomes": outcomes,
    }


def source_prompts(path: Path) -> set[str]:
    if path.suffix == ".parquet":
        table = pq.read_table(path, columns=["prompt"])
        return {p for row in table.to_pylist() for p in requests({"messages": row["prompt"]})}
    if path.suffix == ".json":
        texts = json.loads(path.read_text())
        if not isinstance(texts, list) or not all(isinstance(text, str) for text in texts):
            raise ValueError("Expected a JSON array of prompts")
        return set(texts)
    prompts = set()
    with path.open() as stream:
        for line in stream:
            row = json.loads(line)
            if "prompt" in row:
                prompts.add(row["prompt"])
                prompts.update(f["user"] for f in row.get("follow_up_turns", []))
            elif "messages" in row:
                prompts.update(requests(row))
            else:
                raise ValueError("Expected simulator episodes or message transcripts")
    return prompts


def build(sources: list[Path], output: Path) -> dict:
    if not sources:
        raise ValueError("Provide training and evaluation data for overlap screening")
    protected = set()
    inputs = {}
    for path in sources:
        prompts = source_prompts(path)
        if not prompts:
            raise ValueError("Empty prompt source")
        inputs[digest(path)] = len(prompts)
        protected.update(prompts)
    episodes = generate(protected)
    normalized = {normalize_prompt(p) for p in protected}
    prior = index_of(normalized)
    keys = {normalize_prompt(ep["prompt"]) for ep in episodes}
    if len(keys) != len(episodes) or keys & normalized or any(prior.overlaps(k, 0.35) for k in keys):
        raise ValueError("Weekday holdout failed overlap checks")
    output.mkdir(exist_ok=False, parents=True)
    manifest = {
        "seed": SEED,
        "total": len(episodes),
        "groups": dict(Counter(ep["edge_case"] for ep in episodes)),
        "protected_inputs": inputs,
        "protected_normalized": len(normalized),
        "threshold": 0.35,
        "normalized_exact": 0,
        "near_overlaps": 0,
        "sha256": save_rows(output / "weekday.jsonl", episodes),
    }
    (output / "manifest.json").write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n")
    return manifest


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--protect", nargs="+", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    build(args.protect, args.output)
