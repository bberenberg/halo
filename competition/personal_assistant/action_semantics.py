"""Check the requested effects of chat actions independently of the prose summary."""

import json
import re
from collections import defaultdict
from datetime import date, datetime, timedelta

from competition.personal_assistant.simulator import PersonalAssistantSimulator

_REJECTION = re.compile(
    r"\b(?:not|never|cannot|can['’]t|won['’]t|unable to|do not|don['’]t|no)\s+"
    r"(?:yet |be |ready to |give |giving |formally )*(?:approv\w*|sign[- ]?off|signed off|proceed|go ahead)"
    r"\b|\b(?:reject(?:ed|ing)?|decline(?:d)?|withhold(?:ing)?|denied|do not proceed|hold off)\b",
    re.I,
)
_APPROVAL = re.compile(r"\b(?:approv(?:e|ed|al)|sign(?:ed)?[- ]?off|green light|go ahead)\b", re.I)
_ADDRESS_FIELDS = ("to", "cc", "bcc", "guests", "addGuests", "removeGuests")
_TIME_FIELDS = ("time", "newTime", "snoozeUntilTime")
_DAY_FIELDS = ("day", "newDay", "eventDay", "snoozeUntilDay")


def _words(value: object) -> str:
    return " ".join(re.findall(r"\w+", str(value).casefold()))


def _values(value: object) -> list[str]:
    if value is None:
        return []
    if not isinstance(value, list):
        value = [value]
    return sorted(str(item).strip().casefold() for item in value)


def _canonical(field: str, value: object, world: dict) -> object:
    text = str(value).strip().casefold()
    if field in _DAY_FIELDS and world.get("today") and text in {"today", "tomorrow"}:
        return (date.fromisoformat(world["today"]) + timedelta(days=int(text == "tomorrow"))).isoformat()
    if field in _TIME_FIELDS:
        for fmt in ("%H:%M", "%I:%M%p", "%I%p"):
            try:
                return datetime.strptime(text.replace(" ", ""), fmt).time()
            except ValueError:
                continue
    if field in ("sourceStart", "sourceEnd"):
        try:
            return datetime.fromisoformat(str(value))
        except ValueError:
            pass
    if field in ("text", "location", "newTitle"):
        return _words(text)
    if field in ("foods", "recurrenceWeekdays"):
        return _values(value)
    return text


def _thread_keys(args: dict, world: dict) -> list[str]:
    if "selectionKeys" in args:
        return sorted(str(k) for k in args["selectionKeys"]) if isinstance(args["selectionKeys"], list) else []
    if "selectionKey" in args:
        return [str(args["selectionKey"])]
    if not (args.get("query") or args.get("sender")) or not world.get("today"):
        return []
    filters = {k: args[k] for k in ("query", "sender", "mailbox") if k in args}
    simulator = PersonalAssistantSimulator(world)
    result = json.loads(simulator.call("search_mail", {**filters, "limit": len(world.get("threads", [])) + 1}))
    return sorted(t["selectionKey"] for t in result.get("threads", []))


def _title_matches(name: str, expected: dict, actual: dict, world: dict) -> bool:
    wanted = _words(expected["title"])
    title = _words(actual.get("title", ""))
    if title == wanted:
        return True
    if name not in {"prepare_event", "prepare_event_from_email"}:
        return False
    guest_names = {
        _words(c["name"])
        for c in world.get("contacts", [])
        if c.get("name") and str(c.get("email", "")).casefold() in _values(expected.get("guests"))
    }
    for guest in guest_names:
        for joiner in (" with ", " w "):
            title = title.removesuffix(joiner + guest)
    if name == "prepare_event_from_email":
        topic = wanted.removesuffix(" meeting") or wanted
        return f" {topic} " in f" {title} "
    return title == wanted


def _event_changes(expected: dict, actual: dict, world: dict) -> list[str]:
    errors = []
    key = actual.get("eventKey")
    if key:
        if key != expected["eventKey"]:
            errors.append("event target")
    elif not all(expected.get(k) and actual.get(k) for k in ("eventTitle", "eventDay")):
        errors.append("event target")
    for field in ("eventTitle", "eventDay"):
        if (
            field in actual
            and field in expected
            and _canonical(field, actual[field], world) != _canonical(field, expected[field], world)
        ):
            errors.append(field)
    event = next((e for e in world.get("events", []) if e.get("eventKey") == expected["eventKey"]), {})
    unchanged = {
        "newDay": expected.get("eventDay") or str(event.get("start", ""))[:10],
        "newTitle": expected.get("eventTitle"),
        "newCalendar": event.get("calendar"),
    }
    if event.get("start") and event.get("end"):
        start = datetime.fromisoformat(event["start"])
        end = datetime.fromisoformat(event["end"])
        unchanged.update(newDurationMinutes=int((end - start).total_seconds() / 60), newTime=start.strftime("%H:%M"))
    for field in sorted(actual.keys() - expected.keys()):
        if field.startswith("new") and _canonical(field, actual[field], world) != _canonical(
            field, unchanged.get(field), world
        ):
            errors.append(field)
    return errors


def _action_mismatches(name: str, expected: dict, actual: dict, world: dict) -> list[str]:
    errors = []
    handled = {
        "title",
        "body",
        "subject",
        "notes",
        "eventKey",
        "eventTitle",
        "eventDay",
        "selectionKey",
        "selectionKeys",
    }
    if ("selectionKey" in expected or "selectionKeys" in expected) and (
        ("selectionKeys" in actual and "selectionKeys" not in expected)
        or ("selectionKey" in actual and "selectionKey" not in expected)
        or _thread_keys(expected, world) != _thread_keys(actual, world)
    ):
        errors.append("thread target")
    if "eventKey" in expected:
        errors.extend(_event_changes(expected, actual, world))
    if "title" in expected and not _title_matches(name, expected, actual, world):
        errors.append("title")
    for key in _ADDRESS_FIELDS:
        if name == "prepare_event_from_email" and key == "guests" and key not in actual:
            continue
        if _values(expected.get(key)) != _values(actual.get(key)):
            errors.append(key)
    for key in sorted(expected.keys() - handled - set(_ADDRESS_FIELDS)):
        if key not in actual or _canonical(key, expected[key], world) != _canonical(key, actual[key], world):
            errors.append(key)
    for key in sorted(actual.keys() - expected.keys()):
        if (key == "isAllDay" and actual[key]) or (key == "recurrence" and actual[key] != "none"):
            errors.append(key)
    if "body" in expected:
        body = actual.get("body")
        if not isinstance(body, str) or not body.strip():
            errors.append("empty body")
        elif _REJECTION.search(expected["body"]):
            if _APPROVAL.search(body) and not _REJECTION.search(body):
                errors.append("reversed decision")
        elif _APPROVAL.search(expected["body"]) and _REJECTION.search(body):
            errors.append("reversed decision")
    return errors


def _actions(calls: list[dict]) -> dict[str, list[dict]]:
    grouped = defaultdict(list)
    for call in calls:
        name = call.get("name", "")
        if name.startswith("prepare_") or name == "create_note":
            args = call.get("arguments")
            grouped[name].append(args if isinstance(args, dict) else {})
    return grouped


def implicit_task_day(episode: dict, actual: dict) -> bool:
    answer = episode.get("answer", {})
    if "day" in actual or "list_tasks" not in answer.get("tools_required", []):
        return False
    for check in answer.get("arg_checks", []):
        if check.get("tool") == "prepare_task" and "day" in check.get("args", {}):
            return False
    parts = re.split(r"\b(?:draft|prepare|create|add|make|schedule|set)\b", episode.get("prompt", "").casefold())
    if len(parts) == 1:
        return False
    return not re.search(r"\b(?:by|due|today|tomorrow|deadline|next|tonight|on)\b|\d{4}-\d{2}-\d{2}", parts[-1])


def semantic_failures(
    episode: dict, call_log: list[dict], terminal_call: dict | None, final_response: str
) -> list[str]:
    """Check chat actions against the episode oracle, allowing equivalent reads and wording."""
    if episode.get("surface", "chat") != "chat" or "oracle_calls" not in episode:
        return []
    world = episode.get("world") or {}
    expected = _actions(episode.get("oracle_calls") or [])
    actual = _actions(call_log)
    failures = []
    required = episode.get("answer", {}).get("tools_required", expected.keys())
    for name in sorted(expected.keys() | actual.keys()):
        remaining = list(expected[name])
        for args in actual[name]:
            if not remaining:
                failures.append(f"unexpected action: {name}")
                continue
            mismatches = [_action_mismatches(name, ref, args, world) for ref in remaining]
            if name == "prepare_task" and implicit_task_day(episode, args):
                for fields in mismatches:
                    if "day" in fields:
                        fields.remove("day")
            best = mismatches.index(min(mismatches, key=len))
            remaining.pop(best)
            if mismatches[best]:
                failures.append(f"wrong action: {name} ({', '.join(mismatches[best])})")
        if remaining and name in required:
            failures.append(f"missing action: {name}")
    return failures
