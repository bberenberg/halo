"""Add local weekday names to observed calendar events in a model request."""

import json
import re
from datetime import datetime

_CALENDAR_TOOLS = {"list_calendar_events", "day_plan"}
_WEEKDAYS = ("Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday")
_LOCAL_TIME = re.compile(
    r"\d{4}-\d{2}-\d{2}T\d{2}:\d{2}(?::\d{2}(?:\.\d{1,6})?)?(?:Z|[+-](?:[01]\d|2[0-3]):[0-5]\d)",
    re.ASCII,
)


def _unique(pairs: list) -> dict:
    result = dict(pairs)
    if len(result) != len(pairs):
        raise ValueError("Duplicate JSON field")
    return result


def _invalid_number(token: str) -> None:
    raise ValueError("Nonfinite number")


def _object(content: str) -> dict:
    if not isinstance(content, str):
        raise ValueError("Expected JSON text")
    value = json.loads(content, object_pairs_hook=_unique, parse_constant=_invalid_number)
    if not isinstance(value, dict):
        raise ValueError("Expected a JSON object")
    return value


def _timestamp(value: str) -> datetime:
    if not isinstance(value, str) or not _LOCAL_TIME.fullmatch(value) or value.endswith("-00:00"):
        raise ValueError("Expected a local calendar timestamp with a known offset")
    return datetime.fromisoformat(value.replace("Z", "+00:00"))


def _add_weekdays(event: dict) -> bool:
    if not isinstance(event, dict) or not isinstance(event.get("isAllDay", False), bool):
        raise ValueError("Invalid calendar event")
    if event.get("isAllDay") or any(field in event for field in ("weekday", "startWeekday", "endWeekday")):
        return False
    start = _timestamp(event.get("start"))
    if "end" in event:
        end = _timestamp(event["end"])
        if end <= start:
            raise ValueError("Nonpositive calendar interval")
        if end.date() != start.date():
            event["endWeekday"] = _WEEKDAYS[end.weekday()]
    event["startWeekday"] = _WEEKDAYS[start.weekday()]
    return True


def _with_context(message: dict) -> dict:
    observation = _object(message.get("content"))
    events = observation.get("events")
    if "error" in observation or not isinstance(events, list):
        return message
    changed = False
    for event in events:
        changed |= _add_weekdays(event)
    return {**message, "content": json.dumps(observation, allow_nan=False)} if changed else message


def _calendar_replies(messages: list) -> list[int]:
    seen = set()
    pending = {}
    indices = []
    for index, message in enumerate(messages):
        if not isinstance(message, dict):
            raise ValueError("Invalid chat message")
        role = message.get("role")
        if role == "tool":
            key = message.get("tool_call_id")
            if not isinstance(key, str) or key not in pending:
                raise ValueError("Unmatched tool reply")
            name = pending.pop(key)
            if message.get("name", name) != name or "tool_calls" in message:
                raise ValueError("Inconsistent tool reply")
            if name in _CALENDAR_TOOLS:
                indices.append(index)
            continue
        if pending or role not in ("system", "developer", "user", "assistant"):
            raise ValueError("Interrupted tool exchange or unknown role")
        if role != "assistant" or message.get("tool_calls") is None:
            continue
        calls = message["tool_calls"]
        if not isinstance(calls, list):
            raise ValueError("Expected a list of tool calls")
        for call in calls:
            if (
                not isinstance(call, dict)
                or call.get("type") != "function"
                or not isinstance(call.get("function"), dict)
            ):
                raise ValueError("Invalid function call")
            key, fn = call.get("id"), call["function"]
            name = fn.get("name")
            if not isinstance(key, str) or not key.strip() or key in seen:
                raise ValueError("Missing or ambiguous tool call ID")
            if not isinstance(name, str) or not name.strip():
                raise ValueError("Missing function name")
            _object(fn.get("arguments"))
            seen.add(key)
            pending[key] = name
    if pending:
        raise ValueError("Incomplete tool exchange")
    return indices


def enrich(payload: dict) -> dict:
    """Return the original payload unless a complete, unambiguous calendar exchange adds evidence."""
    messages = payload.get("messages") if isinstance(payload, dict) else None
    if not isinstance(messages, list):
        return payload
    try:
        indices = _calendar_replies(messages)
        updated = messages.copy()
        changed = False
        for index in indices:
            updated[index] = _with_context(messages[index])
            changed |= updated[index] is not messages[index]
        return {**payload, "messages": updated} if changed else payload
    except (ValueError, RecursionError, OverflowError):
        return payload
