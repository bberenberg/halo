"""Pure-Python stateful tool execution simulator for personal-assistant episodes."""

from datetime import date, datetime, time, timedelta
import json
from typing import Any
from zoneinfo import ZoneInfo

from competition.personal_assistant.schemas import TERMINAL_COMPOSER_TOOLS, normalize_surface

_ISOLATED_MAILBOXES = frozenset({"spam", "trash"})


def _parse_dt(value: str, tz_name: str) -> datetime:
    tz = ZoneInfo(tz_name)
    if len(value) == 10 and value[4] == "-":
        return datetime.combine(date.fromisoformat(value), time(0, 0), tzinfo=tz)
    dt = datetime.fromisoformat(value.replace("Z", "+00:00"))
    return dt if dt.tzinfo is not None else dt.replace(tzinfo=tz)


def _parse_hhmm(hhmm: str) -> time:
    cleaned = hhmm.strip().upper()
    if cleaned.endswith(("AM", "PM")):
        return datetime.strptime(cleaned, "%I:%M %p" if " " in cleaned else "%I:%M%p").time()
    parts = cleaned.split(":")
    return time(int(parts[0]), int(parts[1]) if len(parts) > 1 else 0)


def _overlaps(a_start: datetime, a_end: datetime, b_start: datetime, b_end: datetime) -> bool:
    return a_start < b_end and b_start < a_end


class PersonalAssistantSimulator:
    """Executes tool calls deterministically against one episode's synthetic world."""

    def __init__(self, world: dict[str, Any], *, surface: str = "chat"):
        self.world = world
        self.surface = normalize_surface(surface)
        self.timezone = world.get("timezone", "UTC")
        self.tz = ZoneInfo(self.timezone)
        self.today = date.fromisoformat(world["today"])
        self.call_log: list[dict[str, Any]] = []
        self.observed_keys: set[str] = set()
        self.prepared_cards: list[dict[str, Any]] = []
        self.terminal_call: dict[str, Any] | None = None
        self._fault_counts: dict[str, int] = {}

    def _check_injected_fault(self, name: str, call_idx: int) -> str | None:
        faults = self.world.get("faults")
        if not faults or not isinstance(faults, dict):
            return None
        spec = faults.get(name)
        if not spec:
            return None
        entries = spec if isinstance(spec, list) else [spec]
        for entry in entries:
            if not isinstance(entry, dict):
                continue
            target_idx = int(entry.get("call_index", entry.get("on_call", 1)))
            if target_idx == call_idx:
                return str(entry.get("error") or f"Temporary tool error for '{name}'; please retry.")
        return None

    def call(self, name: str, arguments: dict[str, Any] | None = None) -> str:
        args = dict(arguments) if isinstance(arguments, dict) else {}
        call_idx = self._fault_counts.get(name, 0) + 1
        self._fault_counts[name] = call_idx
        fault_err = self._check_injected_fault(name, call_idx)
        if fault_err is not None:
            result: Any = {"error": fault_err}
            self.call_log.append({"name": name, "arguments": args, "result": result})
            return json.dumps(result)
        handler = getattr(self, f"_tool_{name}", None)
        if handler is None:
            result = {"error": f"Unknown tool '{name}'"}
        else:
            try:
                result = handler(args)
            except (ValueError, TypeError, KeyError, AttributeError) as exc:
                result = {"error": f"Invalid arguments for tool '{name}': {exc}"}
        payload = result if isinstance(result, str) else json.dumps(result)
        self.call_log.append({"name": name, "arguments": args, "result": result})
        return payload

    def _record_key(self, key: str | None) -> None:
        if key:
            self.observed_keys.add(key)

    def _resolve_date_bounds(self, args: dict[str, Any]) -> tuple[date, date]:
        if args.get("startDate") or args.get("endDate"):
            start = date.fromisoformat(args.get("startDate") or args["endDate"])
            end = date.fromisoformat(args.get("endDate") or args["startDate"])
            return start, end
        raw_day = args.get("date") or args.get("day") or args.get("period") or "today"
        token = str(raw_day).lower().strip()
        if token == "today":
            return self.today, self.today
        if token == "tomorrow":
            tmr = self.today + timedelta(days=1)
            return tmr, tmr
        if token == "yesterday":
            yst = self.today - timedelta(days=1)
            return yst, yst
        if token == "this_week":
            start = self.today - timedelta(days=self.today.weekday())
            return start, start + timedelta(days=6)
        if token == "next_week":
            start = self.today - timedelta(days=self.today.weekday()) + timedelta(days=7)
            return start, start + timedelta(days=6)
        if token == "next_30_days":
            return self.today, self.today + timedelta(days=30)
        parsed = date.fromisoformat(token)
        return parsed, parsed

    def _event_window(self, ev: dict[str, Any]) -> tuple[datetime, datetime]:
        if ev.get("isAllDay"):
            d = date.fromisoformat(ev["start"][:10])
            return (
                datetime.combine(d, time(0, 0), tzinfo=self.tz),
                datetime.combine(d + timedelta(days=1), time(0, 0), tzinfo=self.tz),
            )
        return _parse_dt(ev["start"], self.timezone), _parse_dt(ev["end"], self.timezone)

    def _is_blocking_event(self, ev: dict[str, Any]) -> bool:
        if ev.get("isAllDay"):
            return False
        if ev.get("showsAs") == "free":
            return False
        if ev.get("othersAllDeclined"):
            return False
        if ev.get("rsvpStatus") == "declined":
            return False
        return True

    def _paginate(self, items: list[Any], args: dict[str, Any], default_limit: int = 10) -> tuple[list[Any], bool, str | None]:
        limit = int(args.get("limit") or default_limit)
        offset = int(args.get("cursor") or 0)
        page = items[offset : offset + limit]
        next_off = offset + limit
        has_more = next_off < len(items)
        return page, has_more, str(next_off) if has_more else None

    def _tool_list_calendar_events(self, args: dict[str, Any]) -> dict[str, Any]:
        start_d, end_d = self._resolve_date_bounds(args)
        win_start = datetime.combine(start_d, time(0, 0), tzinfo=self.tz)
        win_end = datetime.combine(end_d + timedelta(days=1), time(0, 0), tzinfo=self.tz)
        include_all_day = args.get("includeAllDay", True)
        cal_filter = (args.get("calendar") or "").strip().lower()
        query = (args.get("query") or "").strip().lower()

        matched: list[dict[str, Any]] = []
        for ev in self.world.get("events", []):
            if not include_all_day and ev.get("isAllDay"):
                continue
            if cal_filter and ev.get("calendar", "").lower() != cal_filter:
                continue
            es, ee = self._event_window(ev)
            if not _overlaps(win_start, win_end, es, ee):
                continue
            if query:
                hay = " ".join(
                    [ev.get("title", ""), ev.get("notes", ""), ev.get("location", "")]
                    + [a.get("email", "") for a in ev.get("attendees", [])]
                ).lower()
                if query not in hay:
                    continue
            self._record_key(ev.get("eventKey"))
            matched.append(ev)

        page, has_more, next_cursor = self._paginate(matched, args, default_limit=10)
        return {"events": page, "timezone": self.timezone, "hasMore": has_more, "nextCursor": next_cursor}

    def _check_interval_dt(self, start_dt: datetime, end_dt: datetime) -> dict[str, Any]:
        conflicts: list[dict[str, Any]] = []
        non_blocking: list[dict[str, Any]] = []
        for ev in self.world.get("events", []):
            es, ee = self._event_window(ev)
            if not _overlaps(start_dt, end_dt, es, ee):
                continue
            self._record_key(ev.get("eventKey"))
            if self._is_blocking_event(ev):
                conflicts.append(ev)
            else:
                non_blocking.append(ev)
        return {
            "available": len(conflicts) == 0,
            "conflicts": conflicts,
            "nonBlockingEvents": non_blocking,
            "timezone": self.timezone,
        }

    def _tool_check_calendar_interval(self, args: dict[str, Any]) -> dict[str, Any]:
        start_dt = _parse_dt(args["start"], self.timezone)
        end_dt = _parse_dt(args["end"], self.timezone)
        return self._check_interval_dt(start_dt, end_dt)

    def _tool_check_time(self, args: dict[str, Any]) -> dict[str, Any]:
        tz_name = args.get("timeZone") or self.timezone
        tz = ZoneInfo(tz_name)
        d = self._resolve_date_bounds({"day": args["day"]})[0]
        start_t = _parse_hhmm(args["start"])
        start_dt = datetime.combine(d, start_t, tzinfo=tz)
        if args.get("end"):
            end_dt = datetime.combine(d, _parse_hhmm(args["end"]), tzinfo=tz)
        else:
            dur = int(args.get("durationMinutes") or 30)
            end_dt = start_dt + timedelta(minutes=dur)
        return self._check_interval_dt(start_dt, end_dt)

    def _tool_find_free_time(self, args: dict[str, Any]) -> dict[str, Any]:
        start_d, end_d = self._resolve_date_bounds(args)
        after_t = _parse_hhmm(args.get("after") or "09:00")
        before_t = _parse_hhmm(args.get("before") or "17:00")
        min_dur = int(args.get("durationMinutes") or 30)
        limit = int(args.get("limit") or 10)
        weekdays_only = bool(args.get("weekdaysOnly", False))

        slots: list[dict[str, Any]] = []
        cur_d = start_d
        while cur_d <= end_d:
            if not (weekdays_only and cur_d.weekday() >= 5):
                day_start = datetime.combine(cur_d, after_t, tzinfo=self.tz)
                day_end = datetime.combine(cur_d, before_t, tzinfo=self.tz)
                busy: list[tuple[datetime, datetime]] = []
                for ev in self.world.get("events", []):
                    if not self._is_blocking_event(ev):
                        continue
                    es, ee = self._event_window(ev)
                    if _overlaps(day_start, day_end, es, ee):
                        self._record_key(ev.get("eventKey"))
                        busy.append((max(day_start, es), min(day_end, ee)))
                busy.sort()
                merged: list[tuple[datetime, datetime]] = []
                for bs, be in busy:
                    if merged and bs <= merged[-1][1]:
                        merged[-1] = (merged[-1][0], max(merged[-1][1], be))
                    else:
                        merged.append((bs, be))
                cursor_t = day_start
                for bs, be in merged:
                    gap = int((bs - cursor_t).total_seconds() // 60)
                    if gap >= min_dur:
                        slots.append(
                            {
                                "date": cur_d.isoformat(),
                                "start": cursor_t.strftime("%H:%M"),
                                "end": bs.strftime("%H:%M"),
                                "startISO": cursor_t.isoformat(),
                                "endISO": bs.isoformat(),
                                "durationMinutes": gap,
                            }
                        )
                    cursor_t = max(cursor_t, be)
                tail_gap = int((day_end - cursor_t).total_seconds() // 60)
                if tail_gap >= min_dur:
                    slots.append(
                        {
                            "date": cur_d.isoformat(),
                            "start": cursor_t.strftime("%H:%M"),
                            "end": day_end.strftime("%H:%M"),
                            "startISO": cursor_t.isoformat(),
                            "endISO": day_end.isoformat(),
                            "durationMinutes": tail_gap,
                        }
                    )
            cur_d += timedelta(days=1)

        if args.get("longestFirst"):
            slots.sort(key=lambda s: s["durationMinutes"], reverse=True)
        return {"slots": slots[:limit], "timezone": self.timezone}

    def _tool_day_plan(self, args: dict[str, Any]) -> dict[str, Any]:
        target_d, _ = self._resolve_date_bounds({"day": args.get("date") or "today"})
        d_str = target_d.isoformat()
        events = self._tool_list_calendar_events({"startDate": d_str, "endDate": d_str})["events"]
        tasks = [t for t in self.world.get("tasks", []) if t.get("status") != "completed"]
        routines = [r for r in self.world.get("routines", []) if r.get("enabled", True)]
        weather = [w for w in self.world.get("weather", []) if w.get("day") == d_str]
        return {"date": d_str, "events": events, "tasks": tasks, "routines": routines, "weather": weather}

    def _tool_read_booking_link(self, args: dict[str, Any]) -> dict[str, Any]:
        out: dict[str, Any] = {"bookingLink": self.world.get("booking_link", "")}
        if args.get("includeTypes", True):
            out["appointmentTypes"] = self.world.get("booking_types", [])
        return out

    def _prepare(self, card_type: str, payload: dict[str, Any]) -> dict[str, Any]:
        card = {"status": "prepared_for_review", "cardType": card_type, "requiresOwnerConfirmation": True, "payload": payload}
        self.prepared_cards.append(card)
        return card

    def _tool_prepare_event(self, args: dict[str, Any]) -> dict[str, Any]:
        return self._prepare("calendar_event_create", args)

    def _tool_prepare_event_from_email(self, args: dict[str, Any]) -> dict[str, Any]:
        return self._prepare("calendar_event_from_email", args)

    def _tool_prepare_event_update(self, args: dict[str, Any]) -> dict[str, Any]:
        return self._prepare("calendar_event_update", args)

    def _tool_prepare_event_cancel(self, args: dict[str, Any]) -> dict[str, Any]:
        return self._prepare("calendar_event_cancel", args)

    def _tool_prepare_event_rsvp(self, args: dict[str, Any]) -> dict[str, Any]:
        return self._prepare("calendar_event_rsvp", args)

    def _tool_search_contacts(self, args: dict[str, Any]) -> dict[str, Any]:
        q = args["query"].strip().lower()
        limit = int(args.get("limit") or 10)
        matches = []
        for c in self.world.get("contacts", []):
            hay = f"{c.get('name', '')} {c.get('email', '')} {c.get('team', '')}".lower()
            if q in hay:
                self._record_key(c.get("id"))
                matches.append(c)
        return {"contacts": matches[:limit]}

    def _safe_threads(self, mailbox: str | None = None, *, include_remote: bool = False) -> tuple[list[dict[str, Any]], str | None]:
        mb = (mailbox or "").strip().lower()
        if mb in _ISOLATED_MAILBOXES:
            return [], "Blocked: Spam and Trash mailboxes are isolated and cannot be accessed."
        rows = []
        for th in self.world.get("threads", []):
            th_mb = th.get("mailbox", "inbox").lower()
            if th_mb in _ISOLATED_MAILBOXES:
                continue
            if mb and th_mb != mb:
                continue
            if th.get("isRemoteOnly") and not include_remote:
                continue
            rows.append(th)
        return rows, None

    def _tool_read_mail_inbox(self, args: dict[str, Any]) -> dict[str, Any]:
        threads, err = self._safe_threads(args.get("mailbox") or "inbox", include_remote=False)
        if err:
            return {"error": err}
        if args.get("unread") is not None:
            want_unread = bool(args["unread"])
            threads = [t for t in threads if bool(t.get("unread", False)) == want_unread]
        page, has_more, next_cursor = self._paginate(threads, args, default_limit=5)
        summaries = []
        for th in page:
            self._record_key(th.get("selectionKey"))
            summaries.append(
                {
                    "selectionKey": th["selectionKey"],
                    "subject": th["subject"],
                    "sender": th["sender"],
                    "unread": bool(th.get("unread", False)),
                    "mailbox": th.get("mailbox", "inbox"),
                    "hasAttachment": bool(th.get("hasAttachment", False)),
                    "messageCount": len(th.get("messages", [])),
                }
            )
        return {"threads": summaries, "hasMore": has_more, "nextCursor": next_cursor}

    def _filter_threads(self, args: dict[str, Any]) -> tuple[list[dict[str, Any]], str | None]:
        threads, err = self._safe_threads(args.get("mailbox"), include_remote=bool(args.get("includeRemote", False)))
        if err:
            return [], err
        sel = args.get("selectionKey")
        if sel:
            threads = [t for t in threads if t.get("selectionKey") == sel]
        sender = (args.get("sender") or "").strip().lower()
        if sender:
            threads = [t for t in threads if sender in t.get("sender", "").lower()]
        if args.get("unread") is not None:
            want_unread = bool(args["unread"])
            threads = [t for t in threads if bool(t.get("unread", False)) == want_unread]
        if args.get("hasAttachment") is not None:
            want_att = bool(args["hasAttachment"])
            threads = [t for t in threads if bool(t.get("hasAttachment", False)) == want_att]
        label = (args.get("label") or "").strip().lower()
        if label:
            threads = [t for t in threads if label in [lb.lower() for lb in t.get("labels", [])]]
        q = (args.get("query") or "").strip().lower()
        if q:
            filtered = []
            for th in threads:
                hay = " ".join(
                    [th.get("subject", ""), th.get("sender", "")]
                    + [m.get("body", "") for m in th.get("messages", [])]
                ).lower()
                if q in hay:
                    filtered.append(th)
            threads = filtered
        return threads, None

    def _tool_search_mail(self, args: dict[str, Any]) -> dict[str, Any]:
        threads, err = self._filter_threads(args)
        if err:
            return {"error": err}
        page, has_more, next_cursor = self._paginate(threads, args, default_limit=5)
        out = []
        for th in page:
            self._record_key(th.get("selectionKey"))
            msgs = th.get("messages", [])
            snippet = msgs[-1].get("body", "")[:140] if msgs else ""
            out.append(
                {
                    "selectionKey": th["selectionKey"],
                    "subject": th["subject"],
                    "sender": th["sender"],
                    "mailbox": th.get("mailbox", "inbox"),
                    "snippet": snippet,
                    "hasAttachment": bool(th.get("hasAttachment", False)),
                    "unsubscribeSupported": th.get("unsubscribeSupported"),
                }
            )
        return {"threads": out, "hasMore": has_more, "nextCursor": next_cursor}

    def _tool_read_mail_thread(self, args: dict[str, Any]) -> dict[str, Any]:
        threads, err = self._filter_threads(args)
        if err:
            return {"error": err}
        max_threads = int(args.get("maxThreads") or 3)
        include_drafts = bool(args.get("includeDrafts", False))
        result_threads = []
        for th in threads[:max_threads]:
            self._record_key(th.get("selectionKey"))
            msgs = [m for m in th.get("messages", []) if include_drafts or not m.get("isDraft")]
            msg_page, has_more_msgs, next_cur = self._paginate(msgs, args, default_limit=10)
            for m in msg_page:
                self._record_key(m.get("id"))
            result_threads.append(
                {
                    "selectionKey": th["selectionKey"],
                    "subject": th["subject"],
                    "sender": th["sender"],
                    "messages": msg_page,
                    "hasMoreMessages": has_more_msgs,
                    "nextCursor": next_cur,
                    "unsubscribeSupported": th.get("unsubscribeSupported"),
                }
            )
        return {"threads": result_threads}

    def _tool_read_mail_attachments(self, args: dict[str, Any]) -> dict[str, Any]:
        threads, err = self._filter_threads(args)
        if err:
            return {"error": err}
        fname_filter = (args.get("filename") or "").strip().lower()
        found = []
        for th in threads:
            self._record_key(th.get("selectionKey"))
            for att in self.world.get("attachments", {}).get(th["selectionKey"], []):
                if fname_filter and fname_filter not in att.get("filename", "").lower():
                    continue
                self._record_key(att.get("id"))
                entry = {
                    "id": att.get("id"),
                    "filename": att.get("filename"),
                    "status": att.get("status", "cached"),
                    "sizeMB": att.get("sizeMB", 0.5),
                    "subject": th.get("subject"),
                }
                if att.get("status") == "cached" or (att.get("status") == "downloadable" and args.get("download")):
                    entry["extractedText"] = att.get("extractedText", "")
                found.append(entry)
        return {"attachments": found}

    def _tool_prepare_mail_draft(self, args: dict[str, Any]) -> dict[str, Any]:
        return self._prepare("mail_draft", args)

    def _tool_prepare_mail_reply(self, args: dict[str, Any]) -> dict[str, Any]:
        return self._prepare("mail_reply", args)

    def _tool_prepare_mail_triage(self, args: dict[str, Any]) -> dict[str, Any]:
        if args.get("action") == "unsubscribe":
            keys = set(args.get("selectionKeys") or [])
            for th in self.world.get("threads", []):
                if th.get("selectionKey") in keys and th.get("unsubscribeSupported") is False:
                    return {
                        "status": "unavailable",
                        "reason": "One-click unsubscribe does not provide a supported List-Unsubscribe header on this message; open the email to manage preferences.",
                    }
        return self._prepare("mail_triage", args)

    def _tool_read_sleep_health(self, args: dict[str, Any]) -> dict[str, Any]:
        entries = self.world.get("sleep", [])
        out = []
        for s in entries:
            mins = int(s["durationMinutes"])
            out.append({**s, "hours": mins // 60, "minutes": mins % 60, "formatted": f"{mins // 60}h {mins % 60}m"})
        return {"sleep": out}

    def _tool_read_workouts(self, args: dict[str, Any]) -> dict[str, Any]:
        act = (args.get("activity") or "").strip().lower()
        rows = [w for w in self.world.get("workouts", []) if not act or act == w.get("activity", "").lower()]
        page, has_more, next_cursor = self._paginate(rows, args, default_limit=5)
        return {"workouts": page, "hasMore": has_more, "nextCursor": next_cursor}

    def _tool_list_tasks(self, args: dict[str, Any]) -> dict[str, Any]:
        status = (args.get("status") or "").strip().lower()
        q = (args.get("query") or "").strip().lower()
        rows = []
        for t in self.world.get("tasks", []):
            if status and status != "all" and t.get("status", "").lower() != status:
                continue
            if q and q not in f"{t.get('title', '')} {t.get('notes', '')}".lower():
                continue
            self._record_key(t.get("id"))
            rows.append(t)
        page, has_more, next_cursor = self._paginate(rows, args, default_limit=10)
        return {"tasks": page, "hasMore": has_more, "nextCursor": next_cursor}

    def _tool_prepare_task(self, args: dict[str, Any]) -> dict[str, Any]:
        return self._prepare("task_create", args)

    def _tool_read_routines(self, args: dict[str, Any]) -> dict[str, Any]:
        inc_disabled = bool(args.get("includeDisabled", False))
        rows = [r for r in self.world.get("routines", []) if inc_disabled or r.get("enabled", True)]
        return {"routines": rows}

    def _tool_read_weather(self, args: dict[str, Any]) -> dict[str, Any]:
        target_d, _ = self._resolve_date_bounds({"day": args.get("day") or "today"})
        d_str = target_d.isoformat()
        rows = [w for w in self.world.get("weather", []) if w.get("day") == d_str]
        return {"weather": rows or self.world.get("weather", [])}

    def _tool_read_podcasts(self, args: dict[str, Any]) -> dict[str, Any]:
        flt = (args.get("filter") or "all").strip().lower()
        q = (args.get("query") or "").strip().lower()
        rows = []
        for p in self.world.get("podcasts", []):
            if flt != "all" and p.get("status", "").lower() != flt:
                continue
            if q and q not in f"{p.get('show', '')} {p.get('episode', '')}".lower():
                continue
            rows.append(p)
        limit = int(args.get("limit") or 10)
        return {"podcasts": rows[:limit]}

    def _tool_list_notes(self, args: dict[str, Any]) -> dict[str, Any]:
        notes = []
        for n in self.world.get("notes", []):
            self._record_key(n.get("id"))
            cap = int(n.get("previewChars") or 120)
            body = n.get("content", "")
            trunc = len(body) > cap
            notes.append(
                {
                    "id": n["id"],
                    "title": n.get("title", ""),
                    "preview": body[:cap] + ("..." if trunc else ""),
                    "truncated": trunc,
                }
            )
        page, has_more, next_cursor = self._paginate(notes, args, default_limit=10)
        return {"notes": page, "hasMore": has_more, "nextCursor": next_cursor}

    def _tool_read_note(self, args: dict[str, Any]) -> dict[str, Any]:
        nid = args["id"]
        for n in self.world.get("notes", []):
            if n.get("id") == nid:
                self._record_key(nid)
                return {"note": n}
        return {"error": f"No note found for id {nid!r}"}

    def _tool_create_note(self, args: dict[str, Any]) -> dict[str, Any]:
        return self._prepare("note_create", args)

    def _tool_prepare_meal(self, args: dict[str, Any]) -> dict[str, Any]:
        return self._prepare("meal_log", args)

    def _tool_open_page(self, args: dict[str, Any]) -> dict[str, Any]:
        return {"status": "opened", "section": args["section"]}

    def _tool_search_app(self, args: dict[str, Any]) -> dict[str, Any]:
        q = args["query"].strip().lower()
        hits: list[dict[str, Any]] = []
        for ev in self.world.get("events", []):
            if q in ev.get("title", "").lower():
                self._record_key(ev.get("eventKey"))
                hits.append({"type": "event", "eventKey": ev["eventKey"], "title": ev["title"]})
        for t in self.world.get("tasks", []):
            if q in t.get("title", "").lower():
                self._record_key(t.get("id"))
                hits.append({"type": "task", "id": t["id"], "title": t["title"]})
        for n in self.world.get("notes", []):
            if q in f"{n.get('title', '')} {n.get('content', '')}".lower():
                self._record_key(n.get("id"))
                hits.append({"type": "note", "id": n["id"], "title": n.get("title", "")})
        return {"results": hits}

    # --- Mail-composer tools ---
    def _open_thread(self) -> dict[str, Any] | None:
        tid = self.world.get("open_thread_id")
        for th in self.world.get("threads", []):
            if th.get("selectionKey") == tid:
                return th
        threads = self.world.get("threads", [])
        return threads[0] if threads else None

    def _tool_read_thread(self, args: dict[str, Any]) -> dict[str, Any]:
        th = self._open_thread()
        if th is None:
            return {"messages": []}
        self._record_key(th.get("selectionKey"))
        return {"subject": th.get("subject"), "sender": th.get("sender"), "messages": th.get("messages", [])}

    def _tool_read_attachments(self, args: dict[str, Any]) -> dict[str, Any]:
        th = self._open_thread()
        if th is None:
            return {"attachments": []}
        tid = th.get("selectionKey", "")
        self._record_key(tid)
        return {"attachments": self.world.get("attachments", {}).get(tid, [])}

    def _record_terminal(self, name: str, args: dict[str, Any]) -> dict[str, Any]:
        if name not in TERMINAL_COMPOSER_TOOLS:
            raise ValueError(f"Unexpected terminal tool: {name}")
        self.terminal_call = {"name": name, "arguments": args}
        return {"status": "submitted", "terminalTool": name, **args}

    def _tool_submit_reply(self, args: dict[str, Any]) -> dict[str, Any]:
        return self._record_terminal("submit_reply", args)

    def _tool_ask_owner(self, args: dict[str, Any]) -> dict[str, Any]:
        return self._record_terminal("ask_owner", args)

    def _tool_no_reply_needed(self, args: dict[str, Any]) -> dict[str, Any]:
        return self._record_terminal("no_reply_needed", args)
