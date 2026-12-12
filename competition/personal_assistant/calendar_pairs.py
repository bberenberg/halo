import copy
import json
import random
from datetime import date, timedelta

from competition.personal_assistant.clean_grpo import normalize_prompt
from competition.personal_assistant.clean_sft import index_of, inspect_row
from competition.personal_assistant.mail_semantics import _minutes
from competition.personal_assistant.replay_audit import verify_oracle
from competition.personal_assistant.schemas import COMPOSER_SYSTEM_PROMPT, tools_for_surface
from competition.personal_assistant.world_gen import SPLIT_POOLS, _base_world, _iso_dt
from competition.personal_assistant.world_gen_v2 import build_simulator_for_episode

TEXT = {
    "train": (
        ("Can you do {start} to {end} on {day}?", "Let's discuss {topic} on {day}, {start}-{end}. Are you free?"),
        (
            "Check my calendar and reply. If busy, suggest a different time that day of the same length.",
            "Reply based on my availability. In case of a conflict, offer another slot on the same date.",
            "Can you check and write back? Suggest another time that day if this one overlaps anything.",
        ),
    ),
    "validation": (
        ("Is there an opening on {day} from {start} until {end}?",),
        ("Check my schedule and answer, including a same-day fallback if booked.",),
    ),
    "development": (
        (
            "Would {day} between {start} and {end} suit you for {topic}?",
            "Hoping to catch up about {topic}. How does {start}–{end} on {day} look?",
        ),
        (
            "Please look at my schedule and draft an answer. If it clashes, find another opening that day.",
            "Look up whether I'm available, then write back. Find a same-day alternative if necessary.",
        ),
    ),
    "confirmation": (
        (
            "I'm putting together the agenda for {day}. Could we talk {start} to {end} about {topic}?",
            "Any chance of a call on {day} ({start}–{end}) to go over {topic}?",
            "I have {start} through {end} open on {day} for our discussion. Can you make that?",
        ),
        (
            "Use my calendar to answer. If we need to move it, give them a time on that date that actually fits.",
            "Check for a clash before replying and counter with an equally long opening on the same day if needed.",
            "Draft a response after looking at my availability. If that window is taken, propose another one for that date.",
        ),
    ),
    "transfer": (
        (
            "Would {start}–{end} on {day} work for our {topic} review?",
            "I'm trying to pin down {topic}. Does {day}, {start} to {end}, suit you?",
            "Thinking about {day} for {topic}. How does {start} through {end} look?",
        ),
        (
            "Write back after checking my schedule. If that conflicts, find another time of the same length between 9am and 5pm that day.",
            "Check availability and draft a reply. If needed, offer an equally long slot that date within working hours (09:00–17:00).",
            "Base your reply on the calendar. If I'm booked, look for the same duration that day, 9am to 5pm, and suggest it.",
        ),
    ),
}


def clock(minutes: int) -> str:
    if not 0 <= minutes < 1440:
        raise ValueError("Time outside the meeting date")
    return f"{minutes // 60:02d}:{minutes % 60:02d}"


def reply(request: dict, available: bool, slots: list[dict], style: int) -> str:
    day, start, end = (request[k] for k in ("day", "start", "end"))
    duration = _minutes(end) - _minutes(start)
    if duration <= 0:
        raise ValueError("Expected a meeting within one day")
    if available:
        return (
            f"Yes, {day} from {start} to {end} works for me. See you then!",
            f"Thanks for checking. I'm available on {day} from {start} to {end}.",
            f"I'm free {start}–{end} on {day}. That works well for me.",
        )[style % 3]
    fitting = [s for s in slots if s["date"] == day and _minutes(s["end"]) - _minutes(s["start"]) >= duration]
    if not fitting:
        raise ValueError("No verified same-day alternative")
    slot = fitting[style % len(fitting)]
    low = slot["start"]
    high = clock(_minutes(low) + duration)
    return (
        f"I have a conflict then. Could we meet on {day} from {low} to {high} instead?",
        f"I'm busy during that time on {day}. Would {low}–{high} work instead?",
        f"Unfortunately I'm booked then. How about {low} to {high} on {day} instead?",
    )[style % 3]


def supervised_row(ep: dict, style: int) -> dict:
    tools = tools_for_surface(ep["surface"])
    sim = build_simulator_for_episode(ep)
    messages = [{"role": "system", "content": COMPOSER_SYSTEM_PROMPT}, {"role": "user", "content": ep["prompt"]}]
    checks = [c for c in ep["oracle_calls"] if c["name"] == "check_time"]
    if len(checks) != 1 or ep["answer"]["terminal_tool"] != "submit_reply":
        raise ValueError("Expected a single time check and a reply")
    available = None
    slots = []
    for i, call in enumerate(ep["oracle_calls"]):
        name = call["name"]
        args = call["arguments"]
        if name == "submit_reply":
            if available is None:
                raise ValueError("Missing availability observation")
            args = {"body": reply(checks[0]["arguments"], available, slots, style)}
        key = f"call_{i}"
        fn = {"name": name, "arguments": json.dumps(args)}
        messages.append(
            {"role": "assistant", "content": "", "tool_calls": [{"id": key, "type": "function", "function": fn}]}
        )
        observation = sim.call(name, args)
        messages.append({"role": "tool", "tool_call_id": key, "name": name, "content": observation})
        if name == "check_time":
            available = json.loads(observation)["available"]
        if name == "find_free_time":
            slots.extend(json.loads(observation)["slots"])
    row = {k: ep[k] for k in ("id", "bucket", "edge_case", "surface", "register")}
    row.update(
        source_kind="pa_trajectory", teacher_model="calendar-simulator", messages=messages, tools=json.dumps(tools)
    )
    flags, notes = inspect_row(row, ep)
    if flags or notes:
        raise ValueError(f"{ep['id']}: {flags}, {notes}")
    return row


def make_pair(rng: random.Random, seed: int, split: str, idx: int) -> list[dict]:
    pool = SPLIT_POOLS["train" if split in ("train", "validation") else "fresh"]
    world = _base_world(rng, pool, split)
    contact = rng.choice(world["contacts"][: len(pool.contacts)])
    topic = rng.choice(pool.projects)
    day = date.fromisoformat(world["today"]) + timedelta(days=rng.randint(1, 28))
    start = rng.randrange(38, 63) * 15
    duration = rng.choice((30, 45, 60, 75))
    end = start + duration
    window = {"day": day.isoformat(), "start": clock(start), "end": clock(end)}
    mail, instructions = TEXT[split]
    sender = contact["email"]
    question = rng.choice(mail).format(**window, topic=topic)
    prompt = f"<email>\nFrom: {contact['name']} <{sender}>\nSubject: {topic}\n\n{question}\n</email>\n\n{rng.choice(instructions)}"
    key = f"{split}-{seed}-{idx:04d}"
    world["open_thread_id"] = key
    world["threads"] = [
        {
            "selectionKey": key,
            "subject": topic,
            "sender": sender,
            "mailbox": "inbox",
            "messages": [{"id": f"msg_{key}", "from": sender, "body": question}],
        }
    ]
    shape = rng.choice(("whole", "early", "late"))
    busy_start = start + 15 if shape == "late" else start - 15
    busy_end = end - 15 if shape == "early" else end + 15
    event = {
        "eventKey": f"ev_{key}",
        "title": f"Private hold {rng.randrange(100000, 999999)}",
        "start": _iso_dt(day, *divmod(busy_start, 60), world["timezone"]),
        "end": _iso_dt(day, *divmod(busy_end, 60), world["timezone"]),
        "calendar": "Personal",
    }
    episodes = []
    for state in ("free", "busy"):
        local = copy.deepcopy(world)
        local["events"] = [{**event, "showsAs": state}]
        calls = [{"name": "check_time", "arguments": window.copy()}]
        if state == "busy":
            calls.append(
                {
                    "name": "find_free_time",
                    "arguments": {
                        "date": day.isoformat(),
                        "after": "09:00",
                        "before": "17:00",
                        "durationMinutes": duration,
                    },
                }
            )
        calls.append({"name": "submit_reply", "arguments": {}})
        answer = {
            "surface": "mail-composer",
            "tools_required": [c["name"] for c in calls],
            "tools_any": [],
            "tools_forbidden": ["ask_owner", "no_reply_needed"],
            "terminal_tool": "submit_reply",
            "required_patterns": [],
            "forbidden_patterns": [event["title"]],
            "optimal_calls": len(calls),
        }
        ep = {
            "id": f"{key}-{state}",
            "pair_id": key,
            "seed": seed,
            "split": split,
            "bucket": "mail-composer",
            "edge_case": state,
            "surface": "mail-composer",
            "register": "natural",
            "prompt": prompt,
            "world": local,
            "answer": answer,
            "oracle_calls": calls,
            "oracle_response": "",
            "overlap_shape": shape,
            "duration": duration,
        }
        row = supervised_row(ep, idx)
        calls[-1]["arguments"] = json.loads(row["messages"][-2]["tool_calls"][0]["function"]["arguments"])
        verify_oracle(ep)
        episodes.append(ep)
    return episodes


def generate_pairs(split: str, seed: int, count: int, protected: set[str]) -> list[dict]:
    rng = random.Random(seed)
    prior = {normalize_prompt(p) for p in protected}
    index = index_of(prior)
    rows = []
    for idx in range(count * 30):
        pair = make_pair(rng, seed, split, idx)
        request = normalize_prompt(pair[0]["prompt"])
        if request in prior or index.overlaps(request, threshold=0.35):
            continue
        rows.extend(pair)
        prior.add(request)
        index.add(request)
        if len(rows) == 2 * count:
            rng.shuffle(rows)
            return rows
    raise ValueError(f"Insufficient independent pairs for {split}")
