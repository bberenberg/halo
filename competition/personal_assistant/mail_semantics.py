"""Check reply claims against the requested action, simulated tool results and owner's identity."""

import re
from datetime import date, datetime, timedelta
from decimal import Decimal
from zoneinfo import ZoneInfo

from competition.personal_assistant.simulator import _parse_hhmm

_AMOUNT = re.compile(r"(?<![\w.,])(?:\d{1,3}(?:[,\u202f\xa0 ]\d{3})+|\d+)(?:\.\d+)?(?!\w|[.,]\d)")
_REVISION = re.compile(r"(?<![\w.])(?:v(?:ersion)?|revision|rev\.?)?\s*(\d+(?:\.\d+)+)(?!\w|\.\d)", re.I)
_CLOCK = r"(?:[01]?\d|2[0-3])(?::[0-5]\d)?(?:\s*[ap]\.?m\.?)?"
_WINDOW = re.compile(rf"(?<![\d:-])({_CLOCK})(?:\s*(?:[-–—]|to|through|until)\s*({_CLOCK}))?(?![\d:-])", re.I)
_NEGATIVE = re.compile(
    r"\b(?:unavailable|(?:not|isn't|aren't) (?:going to be |actually )?(?:available|free|open|able to make it)|"
    r"(?:won't|wouldn't|doesn't|does not|will not|can't) work|(?:can't|cannot) (?:make|attend|meet)|"
    r"(?:i'm|i am|i'll be) (?:already )?(?:busy|booked)|i have (?:a |another )conflict|"
    r"(?:i am|i'm) (?:afraid )?(?:unable|not able) to (?:make|attend|meet)|"
    r"(?:have|there is|there's) (?:an? )?(?:overlap|conflicting|prior commitment))\b"
)
_AFFIRMATIVE = re.compile(
    r"\b(?:yes|works?|free|available|confirmed|count me in|i can (?:do|make|meet|attend)|"
    r"i'm (?:open|in)|see you|sounds (?:good|great)|let's (?:meet|book|schedule)|"
    r"(?:slot|time|window) is (?:open|clear)|no conflicts?|happy to meet|gladly|looks good|"
    r"(?:is|that's) (?:fine|perfect|great)|all set|let's do (?:it|that))\b"
)
_ACCEPT_CONFLICT = re.compile(
    r"\b(?:i'm (?:free|available)|i am (?:free|available)|i can (?:meet|make it)|"
    r"(?:the )?(?:requested|original|proposed) (?:slot|time) works|no conflicts?)\b"
)
_SIGNED = re.compile(
    r"(?:^|\n)(?:best(?: regards)?|thanks|regards|sincerely|cheers|warmly|talk soon|kind regards|warm regards),\s*([^\n]+)\s*$",
    re.I,
)
_INVITE = re.compile(
    r"\b(?:i'll|i will|i've|i have|we'll|we will) (?:send|sent|create|created|schedule|scheduled)"
    r" (?:over |out )?(?:you )?(?:an? |the )?(?:calendar )?(?:invite|invitation)\b"
)


def _amounts(text: str) -> set[Decimal]:
    return {Decimal(re.sub(r"[,\s]", "", m[0])) for m in _AMOUNT.finditer(text)}


def _minutes(text: str) -> int:
    cleaned = text.strip().lower().replace(".", "")
    if ":" not in cleaned:
        cleaned = re.sub(r"^(\d+)", r"\1:00", cleaned)
    clock = _parse_hhmm(cleaned)
    return clock.hour * 60 + clock.minute


def _proposed_windows(body: str, duration: int) -> list[tuple[int, int]]:
    windows = []
    text = re.sub(r"\b\d{4}-\d{2}-\d{2}\b", "", body)
    text = re.sub(r"\bnoon\b", "12:00", text)
    for match in _WINDOW.finditer(text):
        left, right = match.groups()
        if ":" not in match[0] and "m" not in match[0]:
            continue
        try:
            start = _minutes(left)
            if not right:
                windows.append((start, start + duration))
                continue
            end = _minutes(right)
        except ValueError:
            continue
        if "m" in right and "m" not in left and start + 720 < end:
            start += 720
        if "m" in left and "m" not in right and end <= start < end + 720:
            end += 720
        windows.append((start, end))
    return windows


def _checked_window(args: dict, world: dict) -> tuple[str, int, int] | None:
    try:
        day = args["day"]
        if day in ("today", "tomorrow", "yesterday"):
            offset = {"today": 0, "tomorrow": 1, "yesterday": -1}[day]
            day = (date.fromisoformat(world["today"]) + timedelta(days=offset)).isoformat()
        local = ZoneInfo(world.get("timezone", "UTC"))
        zone = ZoneInfo(args["timeZone"]) if args.get("timeZone") else local
        begin = datetime.combine(date.fromisoformat(day), _parse_hhmm(args["start"]), tzinfo=zone)
        if args.get("end"):
            finish = datetime.combine(begin.date(), _parse_hhmm(args["end"]), tzinfo=zone)
        else:
            finish = begin + timedelta(minutes=int(args.get("durationMinutes") or 30))
        start = begin.astimezone(local)
        return start.date().isoformat(), start.hour * 60 + start.minute, int((finish - begin).total_seconds() // 60)
    except (KeyError, TypeError, ValueError, AttributeError, OverflowError):
        return None


def _calendar_failures(request: dict, calls: list[dict], world: dict, body: str) -> list[str]:
    target = _checked_window(request, world)
    if target is None:
        return []
    day, start, duration = target
    checked = [
        call["result"]
        for call in calls
        if call["name"] == "check_time"
        and _checked_window(call["arguments"], world) == target
        and isinstance(call.get("result"), dict)
        and "available" in call["result"]
    ]
    if not checked:
        return ["requested time window was not checked"]
    windows = _proposed_windows(body, duration)
    dates = re.findall(r"\b\d{4}-\d{2}-\d{2}\b", body)
    if dates and day not in dates:
        return ["reply gives the wrong meeting date"]
    if checked[-1]["available"]:
        if _NEGATIVE.search(body) or not _AFFIRMATIVE.search(body):
            return ["reply does not accept the verified free time"]
        if windows and (start, start + duration) not in windows:
            return ["reply changes the verified meeting time"]
        return []
    for clause in re.split(r"[.;!?\n]|\b(?:but|however|instead)\b", body):
        if _ACCEPT_CONFLICT.search(clause) and not _NEGATIVE.search(clause):
            times = _proposed_windows(clause, duration)
            if times == [(start, start + duration)]:
                return ["reply accepts the unavailable requested time"]
    slots = [
        (_minutes(slot["start"]), _minutes(slot["end"]))
        for call in calls
        if call["name"] == "find_free_time" and isinstance(call.get("result"), dict)
        for slot in call["result"].get("slots", [])
        if slot["date"] == day
    ]
    if not any(lo <= a and a + duration <= b <= hi for a, b in windows for lo, hi in slots):
        return ["reply offers no verified alternative long enough for the meeting"]
    return []


def _identity_failures(body: str, world: dict) -> list[str]:
    if re.search(r"\[(?:owner|your (?:first |full )?name|sender|signature)\]", body):
        return ["reply contains an unresolved signature"]
    signed = _SIGNED.search(body)
    owner = world.get("owner", {}).get("name", "").strip().casefold()
    if not signed or not owner:
        return []
    name = signed[1].strip()
    if name in (owner, owner.split()[0]):
        return []
    for contact in world.get("contacts", []):
        other = contact.get("name", "").strip().casefold()
        if other and name in (other, other.split()[0]):
            return ["reply signed as a different participant"]
    if "\n" in signed[0].lstrip() and re.fullmatch(r"[\w' -]{1,48}", name):
        return ["reply signed with an unsupported identity"]
    return []


def semantic_failures(
    episode: dict, call_log: list[dict], terminal_call: dict | None, final_response: str
) -> list[str]:
    """Return additional failures for factual claims in an outgoing mail draft."""
    if episode.get("surface") != "mail-composer" or not terminal_call or terminal_call.get("name") != "submit_reply":
        return []
    world = episode.get("world", {})
    body = str((terminal_call.get("arguments") or {}).get("body") or "").casefold().replace("’", "'")
    failures = _identity_failures(body, world)
    instruction = episode.get("prompt", "").rsplit("</email>", 1)[-1].casefold()
    if _INVITE.search(body) and not re.search(
        r"\b(?:invite|invitation|schedule (?:it|this|the meeting))\b", instruction
    ):
        failures.append("reply promises a calendar invite without instruction")
    patterns = episode.get("answer", {}).get("required_patterns", [])
    for call in episode.get("oracle_calls", []):
        if call["name"] == "check_time":
            failures.extend(_calendar_failures(call["arguments"], call_log, world, body))
        if call["name"] == "read_attachments":
            for pattern in patterns:
                if not pattern.isdecimal():
                    continue
                expected = Decimal(pattern)
                if expected not in _amounts(body):
                    failures.append("reply does not quote the exact requested amount")
                elif not any(
                    expected in _amounts(item.get("extractedText") or "")
                    for c in call_log
                    if c["name"] == "read_attachments" and isinstance(c.get("result"), dict)
                    for item in c["result"].get("attachments", [])
                ):
                    failures.append("quoted amount not observed in an attachment")
        if call["name"] == "read_thread":
            for pattern in patterns:
                revision = _REVISION.fullmatch(pattern)
                if not revision:
                    continue
                if revision[1] not in _REVISION.findall(body):
                    failures.append("reply does not give the exact requested revision")
                elif not any(
                    revision[1] in _REVISION.findall(msg.get("body") or "")
                    for c in call_log
                    if c["name"] == "read_thread" and isinstance(c.get("result"), dict)
                    for msg in c["result"].get("messages", [])
                ):
                    failures.append("quoted revision not observed in thread")
    return failures
