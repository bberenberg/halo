"""Post hoc calendar diagnostics on saved responses, independent of the frozen grader."""

import argparse
import hashlib
import json
import re
import sys
from datetime import date
from pathlib import Path

from competition.personal_assistant.calendar_review import submitted_body

_WEEKDAYS = {name: n for n, name in enumerate("monday tuesday wednesday thursday friday saturday sunday".split())}
_MONTHS = {
    name: n
    for n, name in enumerate(
        "january february march april may june july august september october november december".split(), 1
    )
}
_DAY_NUMBER = {name[:3]: n for name, n in _WEEKDAYS.items()}
_MONTH_NUMBER = {name[:3]: n for name, n in _MONTHS.items()}


def _date_pattern(abbreviations: bool) -> re.Pattern:
    day_names = list(_WEEKDAYS)
    month_names = list(_MONTHS)
    if abbreviations:
        day_names.extend(_DAY_NUMBER)
        month_names.extend(_MONTH_NUMBER)
    suffix = r"\b\.?" if abbreviations else r"\b"
    return re.compile(
        rf"\b(?P<weekday>{'|'.join(day_names)}){suffix},?[ \t]+"
        rf"(?:(?P<month>{'|'.join(month_names)}){suffix}[ \t]+(?P<day>\d{{1,2}})(?:st|nd|rd|th)?,?[ \t]+(?P<year>\d{{4}})"
        r"|(?P<iso>\d{4}-\d{2}-\d{2}))\b",
        re.IGNORECASE | re.ASCII,
    )


_EXPLICIT_DATE = _date_pattern(False)
_WITH_ABBREVIATIONS = _date_pattern(True)
_REQUIRED_CLOCK = re.compile(r"missing required pattern: '([01]\d|2[0-3]):([0-5]\d)'")
_CLOCK = re.compile(r"(?<![\d:])(0?[1-9]|1[0-2]):([0-5]\d)[ \t]*([ap])\.?m\b", re.IGNORECASE)


def weekday_checks(text: str, *, abbreviations: bool = False) -> list[bool]:
    checks = []
    pattern = _WITH_ABBREVIATIONS if abbreviations else _EXPLICIT_DATE
    for match in pattern.finditer(text.replace("*", "").replace("`", "")):
        try:
            if match["iso"]:
                given = date.fromisoformat(match["iso"])
            else:
                month = _MONTH_NUMBER[match["month"][:3].casefold()]
                given = date(int(match["year"]), month, int(match["day"]))
        except ValueError:
            continue
        checks.append(given.weekday() == _DAY_NUMBER[match["weekday"][:3].casefold()])
    return checks


def alternate_clock_present(text: str, failures: list[str]) -> bool:
    required = {m.groups() for reason in failures if (m := _REQUIRED_CLOCK.fullmatch(reason))}
    observed = {
        (str(int(hour) % 12 + 12 * (suffix.lower() == "p")).zfill(2), minute)
        for hour, minute, suffix in _CLOCK.findall(text)
    }
    return bool(required & observed)


def diagnose(row: dict, *, abbreviations: bool = False) -> dict[str, bool]:
    messages = row["messages"]
    if row["surface"] == "mail-composer":
        text = submitted_body(messages)
    else:
        last = messages[-1]
        text = str(last.get("content") or "") if last["role"] == "assistant" else ""
    checks = weekday_checks(text, abbreviations=abbreviations)
    return {
        "has_explicit_weekday_date": bool(checks),
        "weekday_conflict": False in checks,
        "equivalent_clock_present": alternate_clock_present(text, row["failures"]),
    }


def training_checks(row: dict, *, abbreviations: bool = False) -> list[bool]:
    outcomes = []
    for message in row["messages"]:
        if message["role"] != "assistant":
            continue
        outcomes.extend(weekday_checks(message.get("content") or "", abbreviations=abbreviations))
        for call in message.get("tool_calls") or []:
            args = call["function"]["arguments"]
            outcomes.extend(
                weekday_checks(
                    args if isinstance(args, str) else json.dumps(args, ensure_ascii=False),
                    abbreviations=abbreviations,
                )
            )
    return outcomes


def screen(path: Path, output: Path | None = None, *, abbreviations: bool = False) -> dict:
    original = hashlib.sha256()
    filtered = hashlib.sha256()
    n = explicit = 0
    excluded = []
    with path.open("rb") as source:
        for i, data in enumerate(source):
            original.update(data)
            checks = training_checks(json.loads(data), abbreviations=abbreviations)
            n += 1
            explicit += bool(checks)
            if False in checks:
                excluded.append(i)
            else:
                filtered.update(data)
    if n == 0 or len(excluded) == n:
        raise ValueError("No training examples would remain")
    if output is not None:
        omitted = set(excluded)
        with path.open("rb") as source, output.open("xb") as dest:
            for i, data in enumerate(source):
                if i not in omitted:
                    dest.write(data)
        with output.open("rb") as copied:
            if hashlib.file_digest(copied, "sha256").digest() != filtered.digest():
                raise ValueError("Filtered output does not match the screened input")
    return {
        "total": n,
        "explicit_weekday_date": explicit,
        "exclude_zero_based": excluded,
        "remaining": n - len(excluded),
        "source_sha256": original.hexdigest(),
        "filtered_sha256": filtered.hexdigest(),
    }


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("input", type=Path)
    parser.add_argument("--output", type=Path)
    parser.add_argument("--abbreviations", action="store_true")
    args = parser.parse_args()
    sys.stdout.write(
        json.dumps(screen(args.input, args.output, abbreviations=args.abbreviations), sort_keys=True) + "\n"
    )
