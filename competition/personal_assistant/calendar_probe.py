"""Generate a separate, frozen agenda test for runtime calendar features."""

import argparse
import json
import random
from collections import Counter, defaultdict
from datetime import date, timedelta
from pathlib import Path

from competition.personal_assistant import weekday_holdout
from competition.personal_assistant.clean_grpo import normalize_prompt
from competition.personal_assistant.clean_sft import index_of, save_rows
from competition.personal_assistant.replay_audit import digest, verify_oracle

SEED = 84926157
THRESHOLD = 0.35
REQUESTS = (
    "I'm planning around {day}. What’s already on my calendar?",
    "Which events should I expect on {day} according to my calendar?",
    "I need to double-check my diary for {day}. What have I got?",
    "Can you give me a rundown of my bookings on {day}?",
    "Before I make plans for {day}, check my calendar for commitments.",
    "Walk me through my calendar entries dated {day}.",
    "I'd like a recap of what I'm scheduled to attend on {day}.",
    "For {day}, could you tell me which appointments are in my calendar?",
    "Take a look at {day} in my calendar and summarize the day.",
    "I'm checking my plans. Which events do you see for {day}?",
    "What time is spoken for on my calendar on {day}?",
    "Help me check my commitments for {day} against my calendar.",
)
DETAILS = (
    "Repeat the date with its year and tell me what each entry is called and when it starts and ends.",
    "For each booking, give its title and both clock times along with the complete date.",
    "I want the full calendar date, the exact event names and when each one begins and ends.",
    "Include the year, month and day, then the title and start and end time of each entry.",
    "Tell me the full date and what each appointment is called, including its starting and finishing times.",
    "Use the date with the year, and list the scheduled titles with their precise time ranges.",
    "Please repeat the whole date and give each event name with the times it begins and finishes.",
    "I need the exact title and start and end time for each item plus the date with year.",
    "Show when each booking begins and ends, its name and the complete calendar date.",
    "Mention the full date with year, the event names and both ends of each time slot.",
    "Say what each event is called, its start and finish times and the date including the year.",
    "For my notes I need the date in full, every event title and the clock times for start and finish.",
)
WEEKDAY_REQUESTS = (
    "Include the day of the week written out in full.",
    "Can you spell out which weekday it falls on?",
    "Use the weekday's full name in your answer.",
    "Write the name of the day of the week without shortening it.",
    "I also need the day of the week spelled out.",
    "Tell me the weekday using its complete name.",
    "Please give the day of the week without an abbreviation.",
    "Mention the weekday by its full name.",
)


def _schedule(rng: random.Random, previous: list[dict]) -> list[tuple[date, str]]:
    blocked = {
        date.fromisoformat(event["start"][:10]) + timedelta(days=offset)
        for ep in previous
        for event in ep["world"]["events"]
        for offset in (-1, 0, 1)
    }
    choices = defaultdict(list)
    for year in range(2026, 2030):
        day = date(year, 1, 1)
        while day.year == year:
            if day not in blocked:
                choices[year, day.weekday()].append(day)
            day += timedelta(days=1)
    for pool in choices.values():
        rng.shuffle(pool)
    schedule = [
        (choices[2026 + i // 16, (i + offset) % 7].pop(), group)
        for i in range(64)
        for group, offset in (("explicit", 0), ("neutral", 3))
    ]
    rng.shuffle(schedule)
    return schedule


def generate(protected: set[str]) -> list[dict]:
    rng = random.Random(SEED)
    previous = weekday_holdout.generate(set())
    seen = {normalize_prompt(text) for text in protected}
    seen.update(normalize_prompt(ep["prompt"]) for ep in previous)
    index = index_of(seen)
    episodes = []
    for i, (target, group) in enumerate(_schedule(rng, previous)):
        for _ in range(128):
            prompt = rng.choice(REQUESTS).format(day=target) + " " + rng.choice(DETAILS)
            if group == "explicit":
                prompt += " " + rng.choice(WEEKDAY_REQUESTS)
            key = normalize_prompt(prompt)
            if key not in seen and not index.overlaps(key, THRESHOLD):
                break
        else:
            raise ValueError("Cannot generate a disjoint agenda probe")
        episode = weekday_holdout._episode(rng, target, group, prompt, i)
        episode.update(seed=SEED, id=f"calendar-probe-{SEED}-{i:03d}")
        verify_oracle(episode)
        episodes.append(episode)
        seen.add(key)
        index.add(key)
    return episodes


def build(sources: list[Path], output: Path) -> dict:
    if not sources:
        raise ValueError("Provide the previous holdout and training and evaluation sources")
    protected = set()
    inputs = {}
    for path in sources:
        prompts = weekday_holdout.source_prompts(path)
        if not prompts:
            raise ValueError("Empty prompt source")
        protected.update(normalize_prompt(text) for text in prompts)
        inputs[digest(path)] = len(prompts)
    episodes = generate(protected)
    index = index_of(protected)
    for episode in episodes:
        key = normalize_prompt(episode["prompt"])
        if key in protected or index.overlaps(key, THRESHOLD):
            raise ValueError("Calendar probe failed overlap checks")
    output.mkdir(parents=True, exist_ok=False)
    manifest = {
        "seed": SEED,
        "total": len(episodes),
        "groups": dict(Counter(ep["edge_case"] for ep in episodes)),
        "protected_inputs": inputs,
        "protected_normalized": len(protected),
        "threshold": THRESHOLD,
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
