"""Train concise calendar answers from verified observations while preserving explicit format requests."""

import argparse
import copy
import json
import random
import re
import sys
import tempfile
from collections import Counter
from datetime import date
from pathlib import Path

from competition.personal_assistant.calendar_consistency import training_checks
from competition.personal_assistant.clean_grpo import normalize_prompt
from competition.personal_assistant.clean_sft import inspect_row, recover_sources, requests, save_rows
from competition.personal_assistant.replay_audit import digest

_MONTHS = {m: i for i, m in enumerate("jan feb mar apr may jun jul aug sep oct nov dec".split(), 1)}
_WEEKDAYS = "mon tue wed thu fri sat sun".split()
_DATE = re.compile(
    r"\b(?P<weekday>mon(?:day)?|tue(?:sday)?|wed(?:nesday)?|thu(?:rsday)?|fri(?:day)?|sat(?:urday)?|sun(?:day)?)"
    r"\.?,?[ \t]+(?:(?P<month>jan(?:uary)?|feb(?:ruary)?|mar(?:ch)?|apr(?:il)?|may|jun(?:e)?|jul(?:y)?|"
    r"aug(?:ust)?|sep(?:tember)?|oct(?:ober)?|nov(?:ember)?|dec(?:ember)?)\.?[ \t]+"
    r"(?P<day>\d{1,2}),?[ \t]+(?P<year>\d{4})|(?P<iso>\d{4}-\d\d-\d\d))\b",
    re.IGNORECASE | re.ASCII,
)
_CUSTOM = re.compile(
    r"\b(?:weekdays?|day of (?:the )?week|what day|which day|name the day|format|verbatim|quote|"
    r"exact(?:ly)?|12[- ]?(?:hr|hour)|am/pm|military time|iso|json|markdown|translate|conversion|"
    r"include the day|name of the day|day name)\b",
    re.IGNORECASE,
)
_CLOCK = re.compile(r"(?<![\d:])(?P<h>0?[1-9]|1[0-2]):(?P<m>[0-5]\d)[ \t]*(?P<p>[ap])\.?m\b\.?", re.I)
_RANGE = re.compile(r"\d{1,2}(?::\d\d)?[ \t]*(?:-|–|—|to|until|through)[ \t]*$", re.I)


def concise(text: str, observations: str) -> str:
    def replace_day(match: re.Match) -> str:
        try:
            if match["iso"]:
                d = date.fromisoformat(match["iso"])
            else:
                d = date(int(match["year"]), _MONTHS[match["month"][:3].lower()], int(match["day"]))
        except ValueError:
            return match[0]
        if d.isoformat() in observations and _WEEKDAYS[d.weekday()] == match["weekday"][:3].lower():
            return d.isoformat()
        return match[0]

    def replace_clock(match: re.Match) -> str:
        if _RANGE.search(text[: match.start()]):
            return match[0]
        h = int(match["h"]) % 12 + 12 * (match["p"].lower() == "p")
        token = f"{h:02d}:{match['m']}"
        if not re.search(rf"(?<!\d){token}(?!\d)", observations):
            return match[0]
        return token + ("." if match[0].endswith(".") else "")

    return _DATE.sub(replace_day, _CLOCK.sub(replace_clock, text))


def candidate(row: dict) -> dict | None:
    if row["surface"] != "chat" or row["source_kind"] != "pa_trajectory":
        return None
    if len(requests(row)) != 1 or _CUSTOM.search(requests(row)[0]):
        return None
    messages = row["messages"]
    answer = messages[-1]
    if answer["role"] != "assistant" or answer.get("tool_calls") or not answer.get("content"):
        return None
    if False in training_checks(row, abbreviations=True):
        return None
    observations = "\n".join(m["content"] for m in messages if m["role"] == "tool")
    revised = concise(answer["content"], observations)
    if revised == answer["content"]:
        return None
    result = copy.deepcopy(row)
    result["messages"][-1]["content"] = revised
    return result


def load(folder: Path, split: str, key: str) -> list[dict]:
    path = folder / f"{split}.jsonl"
    spec = json.loads((folder / "manifest.json").read_text())
    expected = spec["splits"][split]["sft_sha256"] if key == "sft" else spec[key]
    if digest(path) != expected:
        raise ValueError("Training source does not match its receipt")
    return [json.loads(line) for line in path.read_text().splitlines()]


def build(source: Path, verified: Path, output: Path) -> dict:
    if output.exists():
        raise FileExistsError(output)
    train = load(source, "train", "sft")
    validation = load(source, "validation", "sft")
    pool = load(verified, "train", "train_sha256")
    base = {row["id"]: row for row in train}
    if len(base) != len(train):
        raise ValueError("Duplicate training IDs")
    seen = {normalize_prompt(p) for row in train + validation for p in requests(row)}
    edits = [new for row in train + [r for r in pool if r["id"] not in base] if (new := candidate(row))]
    worlds = recover_sources(edits)
    counts = Counter()
    added = []
    for row in edits:
        uid = row["id"]
        if uid not in worlds or any(inspect_row(row, worlds[uid])):
            counts["rejected"] += 1
            continue
        if uid in base:
            base[uid] = row
            counts["revised"] += 1
        else:
            key = normalize_prompt(requests(row)[0])
            if key not in seen:
                added.append(row)
                seen.add(key)
    counts["added"] = len(added)
    if not added:
        raise ValueError("No additional verified examples")
    rows = list(base.values()) + added
    random.Random(640129).shuffle(rows)
    if len({r["id"] for r in rows}) != len(rows):
        raise ValueError("Duplicate training examples")
    if any(False in training_checks(row, abbreviations=True) for row in rows):
        raise ValueError("Contradictory weekday in training")
    report = {
        "changes": dict(counts),
        "source": digest(source / "manifest.json"),
        "verified": digest(verified / "manifest.json"),
        "splits": {},
    }
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(dir=output.parent) as tmp:
        folder = Path(tmp)
        for split, examples in (("train", rows), ("validation", validation)):
            sha = save_rows(folder / f"{split}.jsonl", examples)
            report["splits"][split] = {"sft_rows": len(examples), "sft_sha256": sha}
        (folder / "manifest.json").write_text(json.dumps(report, sort_keys=True, indent=2) + "\n")
        folder.rename(output)
    return report


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for arg in ("source", "verified", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    sys.stdout.write(json.dumps(build(**vars(parser.parse_args())), sort_keys=True) + "\n")
