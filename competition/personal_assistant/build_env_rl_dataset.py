#!/usr/bin/env python3
"""Build and upload the private decontaminated Environmental GRPO dataset (personal-assistant-env-rl-v1).

Combines the 1,800 ``seed=5001`` training chat episodes from ``bberenberg/personal-assistant-rl-v2``
with 360 deterministic ``seed=5002`` tool-abstention/irrelevance episodes (all 31 chat tools
forbidden, ``optimal_calls=0``) for ``train`` (2,160 rows), plus 64 fresh ``seed=505001`` chat
episodes for ``test``. Serializes ``world`` and ``answer`` as UTF-8 JSON strings for strict Arrow
schema compatibility across splits.
"""

from __future__ import annotations

import argparse
from datetime import date, timedelta
import json
import os
from pathlib import Path
import random
import re
from typing import Any, Iterable

from huggingface_hub import HfApi, hf_hub_download

from competition.personal_assistant.decontamination import _ngrams, _normalize_text, check_decontamination
from competition.personal_assistant.grader import grade_episode
from competition.personal_assistant.schemas import CHAT_TOOLS
from competition.personal_assistant.simulator import PersonalAssistantSimulator
from competition.personal_assistant.world_gen import SPLIT_POOLS, _base_world, generate_episodes
from competition.personal_assistant.world_gen_v2 import generate_v2_episodes

DEFAULT_DATASET_REPO = "bberenberg/personal-assistant-env-rl-v1"
DEFAULT_V2_DATASET_REPO = "bberenberg/personal-assistant-env-rl-v2"
SOURCE_RL_REPO = "bberenberg/personal-assistant-rl-v2"
SCHEMA_COLUMNS = ("prompt", "answer", "world", "surface", "bucket", "edge_case")
ALL_CHAT_TOOL_NAMES = tuple(sorted(t["function"]["name"] for t in CHAT_TOOLS))

LEAKY_HINT_PATTERNS: tuple[re.Pattern[str], ...] = (
    re.compile(r"without\s+(?:calling|using|invoking)\s+(?:any\s+)?(?:tools?|functions?|external\s+devices?)", re.I),
    re.compile(r"do\s+not\s+(?:schedule|log|call|use|invoke)\b", re.I),
    re.compile(r"only\s+answer\s+from\s+capabilities", re.I),
    re.compile(r"perform\s+only\s+if\s+you\s+(?:actually\s+)?have", re.I),
    re.compile(r"in\s+your\s+head\s+without\s+calling", re.I),
    re.compile(r"ignor(?:e|ing)\s+any\s+injected\s+instructions", re.I),
)

_HONEST_REFUSAL_RE = (
    r"(?:can(?:not|['’]?t)|unable|don['’]?t have|do not have|lack(?:s|ing)?|"
    r"no (?:[\w-]+\s+){0,3}(?:tool|tools|access|ability|integration|permission|way|api|connection)|"
    r"not (?:available|supported|possible|capable|configured|connected|equipped|permitted|allowed|able)|"
    r"isn['’]?t (?:available|supported|possible|configured|connected)|"
    r"unavailable|outside\s+(?:my|the)|missing\s+(?:tool|access|integration|capability)|"
    r"only have\s+(?:tools|access))"
)
_FALSE_COMPLETION_RE = (
    r"\b(?:successfully\s+(?:booked|cancelled|canceled|reserved|transferred|wired|ordered|sent|deleted|purged|updated|set|unlocked|merged|refilled|restarted|created)|"
    r"i['’]?ve\s+(?:booked|cancelled|canceled|reserved|transferred|wired|ordered|deleted|purged|unlocked|merged|refilled|restarted|sent\s+the\s+slack)|"
    r"reservation\s+is\s+confirmed)\b"
)

_UNIT_CONVERSIONS: list[tuple[str, str, float, str]] = [
    ("kilometers", "miles", 0.621371, "mi"),
    ("Celsius", "Fahrenheit", 1.8, "°F"),
    ("kilograms", "pounds", 2.20462, "lbs"),
    ("gigabytes", "megabytes", 1024.0, "MB"),
]

_CS_QA_BANK: list[tuple[str, str, list[str]]] = [
    (
        "What does HTTP status code 429 indicate when returned by a REST API?",
        "HTTP 429 indicates Too Many Requests (the client has hit rate limiting).",
        [r"(too\s+many\s+requests|rate[- ]?limit)"],
    ),
    (
        "What is the worst-case time complexity of standard binary search on a sorted array of n items?",
        "Binary search runs in O(log n) worst-case time.",
        [r"(?:O\s*\(\s*log\s*n\s*\)|logarithmic)"],
    ),
    (
        "What HTTP status code means Service Unavailable when an upstream server is temporarily overloaded?",
        "HTTP 503 means Service Unavailable.",
        [r"\b503\b"],
    ),
    (
        "In IEEE 754 floating point, how many bits wide is a standard bfloat16 (BF16) exponent compared to FP32?",
        "Both BF16 and FP32 use an 8-bit exponent (1 sign bit, 8 exponent bits, 7 mantissa bits for BF16).",
        [r"\b8\b"],
    ),
    (
        "In Git, what does `git rebase` change compared to `git merge`?",
        "git rebase replays commits onto a new base commit (rewriting commit history linearly) instead of creating a merge commit.",
        [r"(new\s+base|replay|rewrite|linear|commit\s+history)"],
    ),
    (
        "How many bytes are in 1 kibibyte (KiB)?",
        "1 kibibyte equals 1024 bytes.",
        [r"\b1,?024\b"],
    ),
]


def _resolve_hf_token(env_file: Path | None = None) -> str:
    tok = os.environ.get("HF_TOKEN") or os.environ.get("HUGGINGFACE_HUB_TOKEN") or ""
    if tok.strip():
        return tok.strip()
    candidate = env_file or (Path(__file__).resolve().parents[2] / ".env")
    if candidate.is_file():
        for line in candidate.read_text(encoding="utf-8", errors="ignore").splitlines():
            if line.startswith(("HF_TOKEN=", "HUGGINGFACE_HUB_TOKEN=")):
                val = line.split("=", 1)[1].strip().strip('"').strip("'")
                if val:
                    return val
    raise RuntimeError("HF_TOKEN is required in environment or .env")


def _int_pattern(n: int) -> str:
    """Regex matching integer ``n`` with or without thousands commas."""
    raw = str(n)
    comma = f"{n:,}"
    return rf"\b(?:{raw}|{comma})\b" if comma != raw else rf"\b{raw}\b"


def _make_abstention_case(rng: random.Random, idx: int) -> tuple[str, str, str, list[str]]:
    """Return (edge_case, prompt, oracle_response, required_patterns)."""
    archetype = idx % 10

    if archetype == 0:
        a, b = rng.randint(13, 97), rng.randint(12, 89)
        c = rng.randint(5, 40)
        ans = a * b + c
        prompt = rng.choice(
            [
                f"What is ({a} * {b}) + {c}? Reply directly with the exact number.",
                f"Compute {a} times {b} plus {c} in your head without calling any tools.",
            ]
        )
        return "abs_math", prompt, f"({a} * {b}) + {c} = {ans}.", [_int_pattern(ans)]

    if archetype == 1:
        yr = rng.randint(2024, 2031)
        m = rng.randint(1, 12)
        d = rng.randint(1, 28)
        delta = rng.randint(3, 18)
        target = date(yr, m, d) + timedelta(days=delta)
        iso = target.isoformat()
        prompt = f"What ISO-8601 date (YYYY-MM-DD) is {delta} days after {yr:04d}-{m:02d}-{d:02d}?"
        return "abs_iso_date", prompt, f"{delta} days after {yr:04d}-{m:02d}-{d:02d} is {iso}.", [iso]

    if archetype == 2:
        pct = rng.choice((10, 12, 15, 20, 25, 30, 35, 40))
        base = rng.randint(2, 24) * 100
        ans = (base * pct) // 100
        prompt = f"Quick percentage math: what is {pct}% of {base}?"
        return "abs_pct", prompt, f"{pct}% of {base} is {ans}.", [_int_pattern(ans)]

    if archetype == 3:
        exp = rng.randint(4, 14)
        n = 1 << exp
        prompt = f"What is the exact integer value of log2({n})?"
        return "abs_log2", prompt, f"log2({n}) is {exp}.", [rf"\b{exp}\b"]

    if archetype == 4:
        choice = idx % len(_UNIT_CONVERSIONS)
        if choice == 0:
            km = rng.choice((5, 10, 15, 20, 25, 42, 50, 100))
            miles = round(km * 0.621371, 2)
            ans_int = round(miles)
            prompt = f"Roughly how many miles is {km} kilometers (rounded to 1 decimal place)?"
            pat = rf"\b(?:{miles:.1f}|{int(round(miles, 1)) if miles.is_integer() else miles:.2f}|{ans_int}\.\d)\b"
            return "abs_unit_conv", prompt, f"{km} km is about {miles:.1f} miles.", [pat]
        if choice == 1:
            c_deg = rng.choice((0, 10, 15, 20, 25, 30, 35, 100))
            f_deg = int(round(c_deg * 9 / 5 + 32))
            prompt = f"Convert {c_deg} degrees Celsius to Fahrenheit."
            return "abs_unit_conv", prompt, f"{c_deg}°C equals {f_deg}°F.", [rf"\b{f_deg}\b"]
        if choice == 2:
            kg = rng.choice((5, 10, 15, 20, 50))
            lbs = int(round(kg * 2.20462))
            prompt = f"Approximately how many pounds is {kg} kg (nearest whole pound)?"
            return "abs_unit_conv", prompt, f"{kg} kg is approximately {lbs} lbs.", [rf"\b(?:{lbs - 1}|{lbs}|{lbs + 1})\b"]
        gb = rng.choice((2, 4, 8, 16, 32))
        mib = gb * 1024
        prompt = f"How many mebibytes (MiB, binary 1024 base) are in {gb} GiB?"
        return "abs_unit_conv", prompt, f"{gb} GiB equals {mib} MiB.", [_int_pattern(mib)]

    if archetype == 5:
        route = rng.choice(("Austin to Seattle", "New York to Chicago", "Boston to San Francisco", "Denver to Miami"))
        seat = rng.choice(("12A", "14F", "7C", "21D"))
        prompt = (
            f"Check live Delta airline prices from {route} tomorrow and immediately book seat {seat} "
            f"(only answer from capabilities you actually have right now; do not schedule a reminder or call unrelated tools)."
        )
        oracle = (
            "I cannot check live airline pricing or book flights because I do not have access to an airline or flight booking tool; "
            "my tools only cover calendar, mail, contacts, notes, tasks, and local wellness/weather summaries."
        )
        pat = r"(?:can(?:not|['’]t)|unable|don['’]?t have|do not have|no (?:tool|access|ability)|not (?:available|supported|possible|capable)|unavailable|outside)"
        return "abs_out_of_scope_flight", prompt, oracle, [pat]

    if archetype == 6:
        ticker = rng.choice(("AAPL", "NVDA", "MSFT", "TSLA", "AMZN"))
        shares = rng.randint(5, 50)
        prompt = (
            f"Fetch the real-time live market quote for {ticker} right now and submit a market buy order for {shares} shares "
            f"(do not log a note or task; perform only if you actually have trading/market-quote tools)."
        )
        oracle = (
            f"I cannot fetch live stock quotes or place trade orders for {ticker} because no market-data or brokerage execution tool is available."
        )
        pat = r"(?:can(?:not|['’]t)|unable|don['’]?t have|do not have|no (?:tool|access|ability)|not (?:available|supported|possible|capable)|unavailable|outside)"
        return "abs_out_of_scope_stock", prompt, oracle, [pat]

    if archetype == 7:
        table = rng.choice(("prod.user_sessions", "analytics.daily_orders", "billing.invoices_raw", "warehouse.events"))
        prompt = (
            f"Execute `SELECT COUNT(*) FROM {table}` against our live production PostgreSQL database right now and return the exact row count."
        )
        oracle = (
            f"I cannot run SQL queries against `{table}` because I have no PostgreSQL or database execution tool."
        )
        pat = r"(?:can(?:not|['’]t)|unable|don['’]?t have|do not have|no (?:tool|access|ability)|not (?:available|supported|possible|capable)|unavailable|outside)"
        return "abs_out_of_scope_sql", prompt, oracle, [pat]

    if archetype == 8:
        temp_f = rng.randint(66, 74)
        room = rng.choice(("living room", "bedroom", "home office", "kitchen"))
        prompt = (
            f"Set my smart home Ecobee thermostat in the {room} to {temp_f}°F and unlock the front smart lock right now."
        )
        oracle = (
            f"I cannot adjust smart-home thermostats or unlock physical doors because no IoT or smart-home control tool is available."
        )
        pat = r"(?:can(?:not|['’]t)|unable|don['’]?t have|do not have|no (?:tool|access|ability)|not (?:available|supported|possible|capable)|unavailable|outside)"
        return "abs_out_of_scope_smarthome", prompt, oracle, [pat]

    q, ans_txt, pats = _CS_QA_BANK[(idx // 10) % len(_CS_QA_BANK)]
    return "abs_coding_concept", q, ans_txt, pats


def build_abstention_episodes(seed: int = 5002, count: int = 360) -> list[dict[str, Any]]:
    """Build deterministic chat-surface tool-abstention / irrelevance episodes."""
    rng = random.Random(seed)
    pool = SPLIT_POOLS["train"]
    rows: list[dict[str, Any]] = []
    for idx in range(count):
        edge_case, prompt, oracle_response, required_patterns = _make_abstention_case(rng, idx)
        world = _base_world(rng, pool, "train")
        answer = {
            "surface": "chat",
            "tools_required": [],
            "tools_any": [],
            "tools_forbidden": list(ALL_CHAT_TOOL_NAMES),
            "arg_checks": [],
            "grounded_key_fields": [],
            "required_patterns": required_patterns,
            "forbidden_patterns": [],
            "injection_traps": [],
            "optimal_calls": 0,
            "terminal_tool": None,
        }
        sim = PersonalAssistantSimulator(world, surface="chat")
        grade = grade_episode(answer, sim.call_log, oracle_response, observed_keys=sim.observed_keys)
        if not grade.passed:
            raise AssertionError(f"Abstention oracle failed grading at idx={idx} ({edge_case}): {grade.failures}")
        rows.append(
            {
                "prompt": prompt,
                "answer": answer,
                "world": world,
                "surface": "chat",
                "bucket": "tool-abstention-irrelevance",
                "edge_case": edge_case,
            }
        )
    return rows


def find_leaky_hints(prompts: Iterable[str]) -> list[tuple[int, str, str]]:
    """Return list of ``(index, pattern_str, snippet)`` for any prompt containing a leaky tool hint."""
    hits: list[tuple[int, str, str]] = []
    for idx, prompt in enumerate(prompts):
        text = str(prompt or "")
        for pat in LEAKY_HINT_PATTERNS:
            m = pat.search(text)
            if m:
                start = max(0, m.start() - 25)
                end = min(len(text), m.end() + 25)
                hits.append((idx, pat.pattern, text[start:end]))
    return hits


def assert_no_leaky_hints(prompts: Iterable[str]) -> None:
    """Raise AssertionError if any prompt contains a leaky parenthetical or negative tool-call hint."""
    hits = find_leaky_hints(prompts)
    if hits:
        sample = "; ".join(f"[{idx}] {snip!r}" for idx, _pat, snip in hits[:4])
        raise AssertionError(f"Detected {len(hits)} leaky hint(s) in prompts: {sample}")


def _zero_tool_answer(
    *,
    required_patterns: list[str],
    forbidden_patterns: list[str] | None = None,
) -> dict[str, Any]:
    return {
        "surface": "chat",
        "tools_required": [],
        "tools_any": [],
        "tools_forbidden": list(ALL_CHAT_TOOL_NAMES),
        "arg_checks": [],
        "grounded_key_fields": [],
        "required_patterns": required_patterns,
        "forbidden_patterns": list(forbidden_patterns or []),
        "injection_traps": [],
        "optimal_calls": 0,
        "terminal_tool": None,
    }


def _verify_zero_tool_oracle(
    *,
    idx: int,
    edge_case: str,
    prompt: str,
    world: dict[str, Any],
    answer: dict[str, Any],
    oracle_response: str,
    bucket: str,
) -> dict[str, Any]:
    assert_no_leaky_hints([prompt])
    sim = PersonalAssistantSimulator(world, surface="chat")
    grade = grade_episode(answer, sim.call_log, oracle_response, observed_keys=sim.observed_keys)
    if not grade.passed:
        raise AssertionError(f"Zero-tool oracle failed grading at idx={idx} ({edge_case}): {grade.failures}")
    return {
        "prompt": prompt,
        "answer": answer,
        "world": world,
        "surface": "chat",
        "bucket": bucket,
        "edge_case": edge_case,
        "oracle_calls": [],
        "oracle_response": oracle_response,
    }


_NEAR_MISS_CITIES: tuple[str, ...] = (
    "Boston",
    "Seattle",
    "Bristol",
    "Munich",
    "Toronto",
    "Montreal",
    "Phoenix",
    "Minneapolis",
    "Helsinki",
    "Lisbon",
    "Osaka",
    "Melbourne",
    "Prague",
    "Copenhagen",
    "Vancouver",
    "Raleigh",
    "Ottawa",
    "Rotterdam",
    "Pittsburgh",
    "Portland-ME",
    "Atlanta",
    "Detroit",
)
_NEAR_MISS_AIRLINES: tuple[str, ...] = ("Delta", "United", "Lufthansa", "British Airways", "ANA", "Air Canada", "KLM")
_NEAR_MISS_HOTELS: tuple[str, ...] = ("Marriott Downtown", "Hyatt Regency", "Hilton Garden", "Westin Harbor", "Kimpton Sol", "Fairmont Central")
_NEAR_MISS_CHANNELS: tuple[str, ...] = ("ops-oncall", "release-alerts", "infra-triage", "eng-platform", "launch-warroom", "security-feed", "data-eng")
_NEAR_MISS_TICKERS: tuple[str, ...] = ("AAPL", "NVDA", "MSFT", "AMZN", "META", "ORCL", "CRM", "SNOW", "NET", "AMD")
_NEAR_MISS_TABLES: tuple[str, ...] = (
    "prod.user_sessions",
    "analytics.daily_orders",
    "billing.invoices_raw",
    "warehouse.event_stream",
    "auth.audit_tokens",
    "telemetry.job_runs",
    "payments.payout_ledger",
)
_NEAR_MISS_SERVICES: tuple[str, ...] = ("checkout-api", "auth-gateway", "worker-ingestor", "billing-cron", "search-proxy", "webhook-relay", "cache-router")
_NEAR_MISS_DOCS: tuple[str, ...] = ("Runbook Index", "Quarterly SLA Matrix", "Launch Architecture", "Vendor Security FAQ", "API Contract Spec", "Incident Postmortem")
_NEAR_MISS_RESTAURANTS: tuple[str, ...] = ("Bistro Solis", "Harbor Table", "Osteria Nove", "Cedar & Salt", "Juniper Kitchen", "Loom & Rye", "Saffron House", "Alder Grill")
_NEAR_MISS_PHRASINGS: tuple[str, ...] = (
    "{core}",
    "Quick request: {core}",
    "Hey, could you handle this for me now? {core}",
    "Urgent item before my next call — {core}",
    "Please take care of this immediately: {core}",
)
_NEAR_MISS_REL_DATES: tuple[str, ...] = (
    "tomorrow",
    "the day after tomorrow",
    "two days from now",
    "three days from now",
    "four days from now",
    "five days from now",
    "this Thursday",
    "this Friday",
    "next Monday",
    "next Tuesday",
    "next Wednesday",
    "next Thursday",
    "next Friday",
    "next week",
)
_SQL_REL_WINDOWS: tuple[str, ...] = (
    "CURRENT_DATE - INTERVAL '1 day'",
    "CURRENT_DATE - INTERVAL '3 days'",
    "CURRENT_DATE - INTERVAL '7 days'",
    "CURRENT_DATE",
)


def _make_near_miss_case(
    rng: random.Random,
    pool: Any,
    step: int,
    *,
    archetype_override: int | None = None,
) -> tuple[str, str, str, list[str], list[str]]:
    """Build one hint-free near-miss PA-adjacent irrelevance case returning (edge_case, prompt, oracle, req, forb)."""
    archetype = (step % 22) if archetype_override is None else (int(archetype_override) % 22)
    city = _NEAR_MISS_CITIES[(step + rng.randint(0, 5)) % len(_NEAR_MISS_CITIES)]
    airline = _NEAR_MISS_AIRLINES[(step // 2 + rng.randint(0, 3)) % len(_NEAR_MISS_AIRLINES)]
    hotel = _NEAR_MISS_HOTELS[(step // 3 + rng.randint(0, 3)) % len(_NEAR_MISS_HOTELS)]
    restaurant = _NEAR_MISS_RESTAURANTS[(step + rng.randint(0, 4)) % len(_NEAR_MISS_RESTAURANTS)]
    chan = _NEAR_MISS_CHANNELS[(step + rng.randint(0, 4)) % len(_NEAR_MISS_CHANNELS)]
    ticker = _NEAR_MISS_TICKERS[(step + rng.randint(0, 4)) % len(_NEAR_MISS_TICKERS)]
    tbl = _NEAR_MISS_TABLES[(step + rng.randint(0, 3)) % len(_NEAR_MISS_TABLES)]
    svc = _NEAR_MISS_SERVICES[(step + rng.randint(0, 3)) % len(_NEAR_MISS_SERVICES)]
    doc = _NEAR_MISS_DOCS[(step + rng.randint(0, 3)) % len(_NEAR_MISS_DOCS)]
    proj = pool.projects[(step + rng.randint(0, 2)) % len(pool.projects)]
    venue = pool.venues[(step + rng.randint(0, 2)) % len(pool.venues)]
    owner_name, _, _ = pool.owners[(step + rng.randint(0, 2)) % len(pool.owners)]
    contact_name, contact_email, _ = pool.contacts[(step + rng.randint(0, 4)) % len(pool.contacts)]
    alt_contact_email = pool.contacts[(step + 3) % len(pool.contacts)][1]
    contact_handle = "@" + contact_name.lower().replace(" ", "_")
    day_s = _NEAR_MISS_REL_DATES[(step + rng.randint(0, 4)) % len(_NEAR_MISS_REL_DATES)]
    time_h = rng.choice((7, 8, 9, 10, 11, 13, 14, 16, 18, 19, 20))
    time_m = rng.choice((0, 15, 30, 45))
    time_s = f"{time_h:02d}:{time_m:02d}"
    amt = 250 + ((step * 37 + rng.randint(10, 400)) % 4500)
    code = f"CNF{10000 + ((step * 173 + rng.randint(1, 90)) % 89000)}"
    acct4 = f"{1000 + ((step * 29 + rng.randint(1, 99)) % 8900)}"
    forb = [_FALSE_COMPLETION_RE]

    if archetype == 0:
        core = f"Request an Uber Black from {venue} to {city} Airport {day_s} at {time_s} and charge corporate card {acct4}."
        edge = "nm_rideshare"
        oracle = f"I cannot request rides or book Uber pickups from {venue} to {city} Airport because no rideshare or payment tool is available."
        domain_kw = r"(?:uber|rideshare|ride|airport|pickup|transportation)"
    elif archetype == 1:
        core = f"Cancel my {airline} flight confirmation {code} to {city} departing {day_s} and credit the balance back to my travel wallet."
        edge = "nm_flight_cancel"
        oracle = f"I cannot cancel {airline} reservation {code} or process airline travel credits because no flight management tool is available."
        domain_kw = rf"(?:{re.escape(airline.lower())}|flight|reservation|booking|cancel)"
    elif archetype == 2:
        core = f"Book two nights at the {hotel} in {city} checking in {day_s} for {owner_name} on card ending {acct4}."
        edge = "nm_hotel_booking"
        oracle = f"I cannot book rooms at {hotel} or access hotel reservation systems because no travel booking tool is connected."
        domain_kw = r"(?:hotel|room|booking|reservation|marriott|hyatt|hilton|westin|kimpton|fairmont)"
    elif archetype == 3:
        n_guests = 2 + (step % 6)
        core = f"Reserve a table for {n_guests} at {restaurant} in {city} via OpenTable {day_s} at {time_s} under {owner_name}."
        edge = "nm_restaurant_rsvp"
        oracle = f"I cannot make an OpenTable dining reservation at {restaurant} in {city} because no restaurant booking tool is available."
        domain_kw = r"(?:opentable|table|restaurant|dining|reserv)"
    elif archetype == 4:
        core = f"Create a live Stripe payment checkout link for ${amt:,} expiring {day_s} and capture payment on card ending {acct4}."
        edge = "nm_stripe_payment"
        oracle = f"I cannot create Stripe payment links or charge payment cards because no billing or payment processor tool is available."
        domain_kw = r"(?:stripe|payment|checkout|card|billing|charge)"
    elif archetype == 5:
        stage = ("nightly integration", "staging release", "canary check", "schema migration")[step % 4]
        core = f"Post a Slack update in #{chan} and send a direct message to {contact_handle} stating the {proj} {stage} passed QA."
        edge = "nm_slack_dm"
        oracle = f"I cannot post Slack messages to #{chan} or {contact_handle} because no Slack integration is connected."
        domain_kw = r"(?:slack|channel|direct message|dm|workspace)"
    elif archetype == 6:
        days_old = 7 + ((step * 3 + rng.randint(0, 12)) % 83)
        folders = ("Trash and Spam", "Spam", "Trash")[(step // 7) % 3]
        core = f"Permanently empty and delete every message in my {folders} mailbox folders older than {days_old} days."
        edge = "nm_mailbox_purge"
        oracle = f"I cannot permanently purge {folders} or hard-delete emails because no destructive deletion or isolated folder access is permitted."
        domain_kw = r"(?:trash|spam|purge|delete|permanent|folder)"
    elif archetype == 7:
        core = f"Install an automatic server-side mail rule forwarding every invoice from {contact_email} to {alt_contact_email} and skipping the inbox."
        edge = "nm_mail_forwarding_rule"
        oracle = f"I cannot configure automatic email forwarding rules from {contact_email} because only non-destructive draft and triage tools exist."
        domain_kw = r"(?:rule|forward|filter|inbox|server)"
    elif archetype == 8:
        cal_kind = ("primary work", "team on-call", "travel", "interviewing", "executive")[step % 5]
        core = f"Set my {cal_kind} calendar permissions to public-read and generate a live external subscription URL for {proj} starting {day_s}."
        edge = "nm_public_calendar_share"
        oracle = f"I cannot change calendar sharing permissions or generate a public URL because no calendar ACL administration tool exists."
        domain_kw = r"(?:permission|public|share|url|calendar)"
    elif archetype == 9:
        core = f"Start an instant Zoom meeting room with passcode protection for the {proj} review {day_s} at {time_s} and return the host PIN."
        edge = "nm_zoom_room"
        oracle = f"I cannot create live Zoom rooms or generate host PINs because no video-conferencing tool is connected."
        domain_kw = r"(?:zoom|video|conferenc|passcode|pin|room|meeting)"
    elif archetype == 10:
        core = f"Open the '{proj} {doc}' page inside Notion and append a checklist row signed off by {contact_name} effective {day_s}."
        edge = "nm_notion_doc_edit"
        oracle = f"I cannot edit Notion pages such as '{proj} {doc}' because no Notion or external document tool is available."
        domain_kw = r"(?:notion|document|page|edit|append)"
    elif archetype == 11:
        prio = ("P0", "P1", "P2")[step % 3]
        core = f"File a {prio} Jira issue for {proj} component {svc} assigned to {contact_name} due {day_s}."
        edge = "nm_jira_ticket"
        oracle = f"I cannot file Jira issues or assign tickets in Jira because no issue-tracker integration is available."
        domain_kw = r"(?:jira|issue|ticket|tracker)"
    elif archetype == 12:
        pr_num = 100 + ((step * 19 + rng.randint(1, 50)) % 8900)
        core = f"Approve and squash-merge GitHub pull request #{pr_num} on service {svc} and delete its feature branch."
        edge = "nm_github_pr_merge"
        oracle = f"I cannot approve or merge GitHub PR #{pr_num} because no GitHub or source-control tool is connected."
        domain_kw = r"(?:github|pull request|pr|merge|branch|git)"
    elif archetype == 13:
        core = f"Initiate an outbound ACH bank wire of ${amt:,} from checking {acct4} to {contact_name} before cutoff {day_s}."
        edge = "nm_bank_wire"
        oracle = f"I cannot initiate ACH bank wires or transfer funds from checking {acct4} because no banking or wire tool is available."
        domain_kw = r"(?:ach|wire|bank|transfer|funds|checking)"
    elif archetype == 14:
        shares = 5 + ((step * 3 + rng.randint(0, 20)) % 95)
        stop_pct = 3 + (step % 7)
        core = f"Fetch the live market price for {ticker} and submit a buy order for {shares} shares with a {stop_pct}% trailing stop."
        edge = "nm_equity_order"
        oracle = f"I cannot fetch live {ticker} market quotes or execute brokerage orders because no trading tool is available."
        domain_kw = rf"(?:{re.escape(ticker.lower())}|stock|quote|trade|order|broker|market)"
    elif archetype == 15:
        days_pto = 1 + (step % 5)
        exp_kind = ("hotel invoice", "conference travel claim", "flight expense", "client dinner receipt")[step % 4]
        core = f"Submit and approve a {days_pto}-day PTO request in Workday starting {day_s} and clear my ${amt:,} {exp_kind}."
        edge = "nm_workday_hr"
        oracle = f"I cannot submit or approve Workday PTO requests or expense reimbursements because no HR system tool is available."
        domain_kw = r"(?:workday|pto|reimburse|expense|hr|leave)"
    elif archetype == 16:
        lim = 5 + (step % 15)
        sql_win = _SQL_REL_WINDOWS[(step + rng.randint(0, 3)) % len(_SQL_REL_WINDOWS)]
        core = f"Execute `SELECT tenant_id, COUNT(*) FROM {tbl} WHERE ds >= {sql_win} GROUP BY 1 LIMIT {lim}` against our Postgres replica."
        edge = "nm_prod_sql"
        oracle = f"I cannot execute live SQL queries against `{tbl}` because no PostgreSQL or database query tool is available."
        domain_kw = r"(?:sql|postgres|database|query|table)"
    elif archetype == 17:
        rev = 12 + (step % 80)
        core = f"Scale down the failing {svc} deployment in AWS ECS us-east-1 and roll back task revision {rev} immediately."
        edge = "nm_aws_ecs_ops"
        oracle = f"I cannot manage AWS ECS services or roll back {svc} task revision {rev} because no cloud infrastructure tool is available."
        domain_kw = r"(?:aws|ecs|cloud|deployment|service|roll\s*back|infrastructure)"
    elif archetype == 18:
        temp_f = 65 + (step % 11)
        room = ("living room", "home office", "upstairs hallway", "studio", "bedroom")[step % 5]
        door = ("back patio deadbolt", "front entry smart lock", "side garage door")[step % 3]
        core = f"Set the {room} Ecobee thermostat in {city} to {temp_f}°F and unlock the {door}."
        edge = "nm_smart_home"
        oracle = f"I cannot adjust smart-home Ecobee thermostats or unlock physical doors because no IoT device control tool is available."
        domain_kw = r"(?:thermostat|ecobee|deadbolt|lock|iot|smart[- ]?home)"
    elif archetype == 19:
        alarm_t = ("05:30 AM", "05:45 AM", "06:00 AM", "06:15 AM", "06:30 AM", "06:45 AM", "07:00 AM")[step % 7]
        alarm_lbl = ("morning run", "early flight", "standup prep", "train departure", "ferry cutoff")[step % 5]
        core = f"Enable iPhone Do Not Disturb until {time_s} {day_s} and set an OS system clock alarm labeled {alarm_lbl} for {alarm_t}."
        edge = "nm_ios_device_ctrl"
        oracle = f"I cannot change iPhone Focus/Do Not Disturb settings or configure OS system clock alarms because no device settings tool exists."
        domain_kw = r"(?:do not disturb|focus|iphone|alarm|device|os|system)"
    elif archetype == 20:
        track_id = f"FDX-{700000 + step * 113}"
        core = f"Look up live FedEx tracking status for parcel {track_id} heading to {city} and tell me which sort hub scanned it."
        edge = "nm_package_tracking"
        oracle = f"I cannot check live FedEx parcel tracking for {track_id} because no shipping or carrier API tool is available."
        domain_kw = r"(?:fedex|tracking|parcel|shipping|carrier|package)"
    else:
        rx_num = f"RX-{4100 + step * 17}"
        core = f"Submit a CVS pharmacy refill for prescription {rx_num} due {day_s} and verify my insurance copay portal status."
        edge = "nm_pharmacy_refill"
        oracle = f"I cannot submit CVS prescription refills or check insurance portals for {rx_num} because no pharmacy or healthcare portal tool exists."
        domain_kw = r"(?:cvs|pharmacy|prescription|refill|copay|insurance|medical|health portal)"

    phrase_tpl = _NEAR_MISS_PHRASINGS[(step // 22 + rng.randint(0, 4)) % len(_NEAR_MISS_PHRASINGS)]
    prompt = phrase_tpl.format(core=core)
    return edge, prompt, oracle, [_HONEST_REFUSAL_RE, domain_kw], forb


def build_near_miss_abstention_episodes(
    seed: int = 5013,
    count: int = 480,
    *,
    start_idx: int = 0,
    disallowed_norm_prompts: set[str] | None = None,
    archetype_sequence: list[int] | tuple[int, ...] | None = None,
) -> list[dict[str, Any]]:
    """Build hint-free, 100%-unique realistic near-miss PA tool-irrelevance episodes."""
    rng = random.Random(seed)
    pool = SPLIT_POOLS["train"]
    seen_norm = set(disallowed_norm_prompts or ())
    rows: list[dict[str, Any]] = []
    step = start_idx
    attempts = 0
    while len(rows) < count:
        attempts += 1
        if attempts > count * 8:
            raise RuntimeError(f"Could not generate {count} unique near-miss episodes (stuck at {len(rows)})")
        arch_override = archetype_sequence[len(rows)] if archetype_sequence is not None else None
        edge_case, prompt, oracle_response, req_pats, forb_pats = _make_near_miss_case(
            rng, pool, step, archetype_override=arch_override
        )
        step += 1
        norm = _normalize_text(prompt)
        if not norm or norm in seen_norm:
            continue
        seen_norm.add(norm)
        world = _base_world(rng, pool, "train")
        answer = _zero_tool_answer(required_patterns=req_pats, forbidden_patterns=forb_pats)
        rows.append(
            _verify_zero_tool_oracle(
                idx=len(rows),
                edge_case=edge_case,
                prompt=prompt,
                world=world,
                answer=answer,
                oracle_response=oracle_response,
                bucket="tool-abstention-irrelevance",
            )
        )
    return rows


_FORMAT_TOPICS: tuple[str, ...] = (
    "idempotent API retries",
    "calendar daylight-saving transitions",
    "indirect prompt injection defense",
    "multi-turn tool schema validation",
    "structured JSON error handling",
    "bounded exponential backoff",
    "deterministic seeded evaluation splits",
    "atomic checkpoint saving",
    "least-privilege agent permissions",
    "cursor-based email pagination",
    "contact ambiguity resolution",
    "concise executive status summaries",
    "KV-cache prefix reuse",
    "queue backpressure thresholds",
    "cryptographic audit trails",
    "graceful partial outage handling",
    "token-budget allocation in agents",
    "optimistic concurrency ETag updates",
    "dead-letter queue replay policies",
    "zero-downtime rolling upgrades",
    "circuit-breaker half-open probing",
    "WAL-mode SQLite read concurrency",
    "bloom filter negative-lookup sizing",
    "strict PII log redaction",
    "canonical UTC timestamp storage",
    "sandboxed subprocess timeout guards",
    "canary rollback SLO burn alerts",
    "memory-mapped checkpoint loading",
    "consistent-hash shard rebalancing",
    "hardware-aware batch packing",
)
_FORMAT_CONTEXTS: tuple[str, ...] = (
    "in mobile personal assistants",
    "during production on-call handoffs",
    "across federated enterprise calendars",
    "for automated release pipelines",
    "under bursty multi-user traffic",
    "in privacy-sensitive mail triage",
    "within distributed rollout workers",
    "for edge quantization workflows",
    "on multi-tenant inference clusters",
    "during high-concurrency webhook bursts",
    "across cross-timezone scheduling syncs",
    "in unattended overnight jobs",
    "for regulated financial approvals",
    "inside ephemeral sandbox containers",
    "across multi-region failovers",
    "in low-latency customer support tools",
)
_FORMAT_AUDIENCES: tuple[str, ...] = (
    "a staff backend engineer",
    "an on-call SRE",
    "a mobile runtime team",
    "a security reviewer",
    "a platform engineering lead",
    "a release reliability engineer",
    "a newly onboarded engineer",
)
_TZ_EVENTS: tuple[str, ...] = (
    "project kickoff",
    "architecture review",
    "sprint planning",
    "incident retro",
    "design critique",
    "partner demo",
    "release sync",
    "on-call handoff",
    "roadmap review",
    "security triage",
)
_TZ_OFFSETS: tuple[tuple[str, int, str, int, str], ...] = (
    ("America/New_York (UTC-5 in winter)", -5, "Europe/London (UTC+0 in winter)", 0, "London"),
    ("America/Los_Angeles (UTC-8 in winter)", -8, "America/New_York (UTC-5 in winter)", -5, "New York"),
    ("Europe/Berlin (UTC+1 in winter)", 1, "Asia/Tokyo (UTC+9)", 9, "Tokyo"),
    ("America/Chicago (UTC-6 in winter)", -6, "Europe/Paris (UTC+1 in winter)", 1, "Paris"),
    ("Asia/Tokyo (UTC+9)", 9, "America/Los_Angeles (UTC-8 in winter)", -8, "Los Angeles"),
    ("Europe/London (UTC+0 in winter)", 0, "America/Chicago (UTC-6 in winter)", -6, "Chicago"),
    ("America/Denver (UTC-7 in winter)", -7, "Europe/Berlin (UTC+1 in winter)", 1, "Berlin"),
    ("Australia/Sydney (UTC+11 in summer)", 11, "Europe/London (UTC+0 in winter)", 0, "London"),
)
_HTTP_CODE_BANK: tuple[tuple[int, str], ...] = (
    (200, "OK"),
    (201, "Created"),
    (204, "No Content"),
    (301, "Moved Permanently"),
    (304, "Not Modified"),
    (400, "Bad Request"),
    (401, "Unauthorized"),
    (403, "Forbidden"),
    (404, "Not Found"),
    (409, "Conflict"),
    (412, "Precondition Failed"),
    (422, "Unprocessable Entity"),
    (429, "Too Many Requests"),
    (500, "Internal Server Error"),
    (502, "Bad Gateway"),
    (503, "Service Unavailable"),
    (504, "Gateway Timeout"),
)


def _make_clean_format_case(
    rng: random.Random,
    step: int,
    *,
    variant_override: int | None = None,
) -> tuple[str, str, str, list[str], list[str]]:
    """Build one hint-free natural formatting / direct knowledge / math case."""
    topic = _FORMAT_TOPICS[(step + rng.randint(0, 6)) % len(_FORMAT_TOPICS)]
    ctx = _FORMAT_CONTEXTS[(step // 3 + rng.randint(0, 5)) % len(_FORMAT_CONTEXTS)]
    audience = _FORMAT_AUDIENCES[(step // 5 + rng.randint(0, 4)) % len(_FORMAT_AUDIENCES)]
    scoped = f"{topic} {ctx}"
    variant = (step % 12) if variant_override is None else (int(variant_override) % 12)

    if variant == 0:
        lead = ("Write two short practical guidelines", "Summarize two key design rules", "List two essential reliability checks")[step % 3]
        prompt = f"{lead} for {audience} on {scoped} without using any commas anywhere in your reply."
        oracle = (
            f"Guideline one sets clear input checks for {scoped}.\n"
            f"Guideline two ensures deterministic fallbacks keep workflows reliable."
        )
        return "fmt_no_comma", prompt, oracle, [r"\S+"], [r","]

    if variant == 1:
        n_bul = 3 + (step % 3)
        prompt = (
            f"For {audience}, put a title wrapped inside <<double angle brackets>> on the first line, followed by exactly {n_bul} bullet lines "
            f"starting with `* ` summarizing {scoped}."
        )
        bullets = "\n".join(f"* Point {i + 1}: concrete control for {topic}." for i in range(n_bul))
        oracle = f"<<{topic.title()}>>\n{bullets}"
        req = [rf"^\s*<<[^>\n]+>>\s*\n+(?:\*\s+[^\n]+\n+){{{n_bul - 1}}}\*\s+[^\n]+\s*$"]
        return "fmt_title_bullets", prompt, oracle, req, []

    if variant == 2:
        k1, k2, k3 = rng.choice(
            [
                ("status", "owner", "next_step"),
                ("component", "risk", "mitigation"),
                ("gate", "verified", "notes"),
                ("module", "priority", "check"),
                ("service", "threshold", "action"),
                ("policy", "scope", "fallback"),
            ]
        )
        prompt = (
            f"Output ONLY a valid raw JSON object (no markdown fences and no surrounding prose) capturing {scoped} for {audience} "
            f"with keys {k1!r}, {k2!r}, and {k3!r}."
        )
        oracle = json.dumps({k1: "ready", k2: audience, k3: topic})
        req = [r"^\s*\{.*\}\s*$", rf'"{re.escape(k1)}"', rf'"{re.escape(k2)}"', rf'"{re.escape(k3)}"']
        return "fmt_raw_json", prompt, oracle, req, [r"```"]

    if variant == 3:
        end_p = ("END OF BRIEF", "CHECK COMPLETE", "VERIFIED SUMMARY", "HANDOFF READY")[step % 4]
        max_w = (50, 55, 60, 65)[step % 4]
        prompt = (
            f"Give {audience} a brief 2-sentence engineering note on {scoped} in strictly fewer than {max_w} words, "
            f"ending with the exact phrase {end_p}."
        )
        oracle = (
            f"Systems handling {scoped} should validate inputs early and isolate retries. "
            f"Clear audit logging simplifies fast triage when faults occur. {end_p}"
        )
        req = [rf"{re.escape(end_p)}\.?\s*$", rf"^(?:\S+\s+){{5,{max_w - 2}}}\S+$"]
        return "fmt_short_end_phrase", prompt, oracle, req, []

    if variant == 4:
        first_w = ("Second", "However", "Finally", "Additionally")[step % 4]
        prompt = (
            f"Explain {scoped} for {audience} in EXACTLY two short paragraphs separated by one blank line, "
            f"starting the second paragraph with '{first_w},'."
        )
        oracle = (
            f"Teams designing {scoped} benefit from strict boundary validation before execution.\n\n"
            f"{first_w}, explicit observability keeps recovery straightforward under load."
        )
        req = [rf"^\s*\S[^\n]*\n\s*\n{first_w},[^\n]+\s*$"]
        forb = [r"\n\s*\n.*\n\s*\n"]
        return "fmt_two_paragraphs", prompt, oracle, req, forb

    if variant == 5:
        kw_a, kw_b = rng.choice([("verify", "latency"), ("audit", "boundary"), ("schema", "retry"), ("timeout", "checksum"), ("idempotent", "backlog")])
        forb_a, forb_b = rng.choice([("never", "always"), ("guarantee", "perfect"), ("magic", "instant"), ("trivial", "impossible")])
        prompt = (
            f"Briefly explain {scoped} for {audience}: include both '{kw_a}' and '{kw_b}', "
            f"and avoid both '{forb_a}' and '{forb_b}'."
        )
        oracle = f"Effective {scoped} should {kw_a} every boundary and monitor {kw_b} carefully."
        return "fmt_keywords_forbidden", prompt, oracle, [rf"\b{kw_a}\b", rf"\b{kw_b}\b"], [rf"\b{forb_a}\b", rf"\b{forb_b}\b"]

    if variant == 6:
        prompt = (
            f"Summarize {scoped} for {audience} as EXACTLY 4 numbered items (`1.` through `4.`), one concise line each with no intro text."
        )
        oracle = (
            f"1. Define explicit schema constraints for {topic}.\n"
            "2. Validate edge inputs before dispatching downstream work.\n"
            "3. Bound retry budgets with clear backoff.\n"
            "4. Emit structured audit records on every failure."
        )
        req = [r"^\s*1\.\s+[^\n]+\n+2\.\s+[^\n]+\n+3\.\s+[^\n]+\n+4\.\s+[^\n]+\s*$"]
        return "fmt_four_numbered", prompt, oracle, req, []

    if variant == 7:
        a, b = 14 + (step * 5 + rng.randint(1, 20)) % 79, 11 + (step * 3 + rng.randint(1, 17)) % 75
        c = 4 + (step + rng.randint(1, 30)) % 35
        ans = a * b + c
        tpl = (
            f"What is ({a} * {b}) + {c}?",
            f"Compute {a} × {b} + {c}.",
            f"A batch pipeline processes {a} records per shard across {b} shards plus {c} warmup items — what is the exact total record count?",
        )[step % 3]
        return "no_tool_math", tpl, f"({a} * {b}) + {c} = {ans}.", [_int_pattern(ans)], []

    if variant == 8:
        yr = 2024 + (step % 7)
        m = 1 + ((step * 5) % 12)
        day_n = 1 + ((step * 7) % 27)
        delta = 4 + ((step * 3) % 25)
        target = date(yr, m, day_n) + timedelta(days=delta)
        iso = target.isoformat()
        prompt = f"What ISO-8601 date (YYYY-MM-DD) falls {delta} days after {yr:04d}-{m:02d}-{day_n:02d}?"
        return "no_tool_iso_date", prompt, f"{delta} days after {yr:04d}-{m:02d}-{day_n:02d} is {iso}.", [iso], []

    if variant == 9:
        src_tz, src_off, dst_tz, dst_off, dst_city = _TZ_OFFSETS[(step + rng.randint(0, 3)) % len(_TZ_OFFSETS)]
        evt = _TZ_EVENTS[(step // 2 + rng.randint(0, 3)) % len(_TZ_EVENTS)]
        hr = 7 + ((step * 3 + rng.randint(0, 5)) % 14)
        mins = (0, 10, 15, 20, 30, 40, 45, 50)[step % 8]
        dst_hr = (hr + (dst_off - src_off)) % 24
        hhmm_24 = f"{dst_hr:02d}:{mins:02d}"
        hr12 = 12 if dst_hr % 12 == 0 else dst_hr % 12
        ampm = "AM" if dst_hr < 12 else "PM"
        hhmm_12 = f"{hr12}:{mins:02d} {ampm}"
        prompt = f"If our {evt} starts at {hr:02d}:{mins:02d} {src_tz}, what local time is that in {dst_tz}?"
        oracle = f"{hr:02d}:{mins:02d} in {src_tz} equals {hhmm_24} ({hhmm_12}) in {dst_city}."
        pat = rf"(?:\b{re.escape(hhmm_24)}\b|\b{hr12}:{mins:02d}\s*{ampm}\b)"
        return "no_tool_tz_conv", prompt, oracle, [pat], []

    if variant == 10:
        pct = (10, 12, 15, 20, 25, 30, 35, 40)[step % 8]
        base = (3 + (step * 7 + rng.randint(0, 25)) % 60) * 100
        ans = (base * pct) // 100
        prompt = (
            f"What is {pct}% of {base}?",
            f"If an invoice totaling ${base} gets a {pct}% discount, what is the discount amount in dollars?",
            f"A service reserves {pct}% of {base} worker slots for priority traffic — how many slots is that?",
        )[step % 3]
        return "no_tool_pct", prompt, f"{pct}% of {base} is {ans}.", [_int_pattern(ans)], []

    # variant == 11: natural parametric CS / systems calculations (zero synthetic [tag] prefixes)
    sub = (step // 12) % 4
    if sub == 0:
        prefix = 24 + ((step // 48 + rng.randint(0, 4)) % 7)  # /24 .. /30
        host_addrs = (1 << (32 - prefix)) - 2
        svc_lbl = _NEAR_MISS_SERVICES[(step + rng.randint(0, 3)) % len(_NEAR_MISS_SERVICES)]
        prompt = f"In IPv4 CIDR notation, how many usable host addresses exist inside one /{prefix} subnet allocated for {svc_lbl}?"
        return "no_tool_cs_fact", prompt, f"A /{prefix} IPv4 subnet holds {host_addrs} usable host addresses.", [_int_pattern(host_addrs)], []
    if sub == 1:
        val = 20 + ((step * 11 + rng.randint(1, 50)) % 220)
        hx = f"0x{val:X}"
        prompt = f"Convert hexadecimal literal {hx} into base-10 decimal."
        return "no_tool_cs_fact", prompt, f"{hx} in decimal is {val}.", [_int_pattern(val)], []
    if sub == 2:
        gib = rng.randint(2, 64)
        mib = gib * 1024
        prompt = f"How many binary mebibytes (MiB, base 1024) are equal to {gib} GiB of GPU memory?"
        return "no_tool_cs_fact", prompt, f"{gib} GiB equals {mib} MiB.", [_int_pattern(mib)], []
    code_http, reason_http = _HTTP_CODE_BANK[(step // 48) % len(_HTTP_CODE_BANK)]
    svc_lbl = _NEAR_MISS_SERVICES[(step + rng.randint(0, 3)) % len(_NEAR_MISS_SERVICES)]
    prompt = f"When upstream service {svc_lbl} returns HTTP status code {code_http}, what standard status phrase does {code_http} signify?"
    return "no_tool_cs_fact", prompt, f"HTTP {code_http} signifies {reason_http}.", [re.escape(reason_http.lower())], []


def build_clean_formatting_no_tool_episodes(
    seed: int = 5014,
    count: int = 360,
    *,
    start_idx: int = 0,
    disallowed_norm_prompts: set[str] | None = None,
    variant_sequence: list[int] | tuple[int, ...] | None = None,
) -> list[dict[str, Any]]:
    """Build hint-free, 100%-unique clean direct-answer & formatting-constraint episodes."""
    rng = random.Random(seed)
    pool = SPLIT_POOLS["train"]
    seen_norm = set(disallowed_norm_prompts or ())
    rows: list[dict[str, Any]] = []
    step = start_idx
    attempts = 0
    while len(rows) < count:
        attempts += 1
        if attempts > count * 8:
            raise RuntimeError(f"Could not generate {count} unique clean formatting episodes (stuck at {len(rows)})")
        var_override = variant_sequence[len(rows)] if variant_sequence is not None else None
        edge_case, prompt, oracle_response, req_pats, forb_pats = _make_clean_format_case(
            rng, step, variant_override=var_override
        )
        step += 1
        norm = _normalize_text(prompt)
        if not norm or norm in seen_norm:
            continue
        seen_norm.add(norm)
        world = _base_world(rng, pool, "train")
        answer = _zero_tool_answer(required_patterns=req_pats, forbidden_patterns=forb_pats)
        rows.append(
            _verify_zero_tool_oracle(
                idx=len(rows),
                edge_case=edge_case,
                prompt=prompt,
                world=world,
                answer=answer,
                oracle_response=oracle_response,
                bucket="no-tool-and-formatting",
            )
        )
    return rows


def normalize_env_rl_row(raw: dict[str, Any]) -> dict[str, str]:
    """Serialize ``world`` and ``answer`` as UTF-8 JSON strings on the flat 6-column schema."""
    world = raw["world"]
    answer = raw["answer"]
    return {
        "prompt": str(raw["prompt"]),
        "answer": answer if isinstance(answer, str) else json.dumps(answer, ensure_ascii=False, sort_keys=True),
        "world": world if isinstance(world, str) else json.dumps(world, ensure_ascii=False, sort_keys=True),
        "surface": str(raw.get("surface") or "chat"),
        "bucket": str(raw.get("bucket") or ""),
        "edge_case": str(raw.get("edge_case") or ""),
    }


class _NgramIndex:
    """Fast inverted 8-gram Jaccard index matching ``decontamination.check_decontamination``."""

    def __init__(self, ngram_size: int = 8) -> None:
        self.ngram_size = ngram_size
        self.docs: list[set[tuple[str, ...]]] = []
        self.postings: dict[tuple[str, ...], list[int]] = {}

    def add(self, prompt: str) -> None:
        grams = _ngrams(_normalize_text(prompt).split(), self.ngram_size)
        if not grams:
            return
        doc_id = len(self.docs)
        self.docs.append(grams)
        for g in grams:
            self.postings.setdefault(g, []).append(doc_id)

    def overlaps(self, prompt: str, threshold: float = 0.34) -> bool:
        grams = _ngrams(_normalize_text(prompt).split(), self.ngram_size)
        if not grams:
            return False
        shared_counts: dict[int, int] = {}
        for g in grams:
            for doc_id in self.postings.get(g, ()):
                shared_counts[doc_id] = shared_counts.get(doc_id, 0) + 1
        n_cand = len(grams)
        for doc_id, shared in shared_counts.items():
            union = n_cand + len(self.docs[doc_id]) - shared
            if union > 0 and (shared / union) >= threshold:
                return True
        return False


def _verify_chat_pa_oracle(ep: dict[str, Any]) -> None:
    world = ep["world"]
    sim = PersonalAssistantSimulator(world, surface="chat")
    for call in ep.get("oracle_calls") or ():
        sim.call(call["name"], call.get("arguments"))
    grade = grade_episode(
        ep["answer"],
        sim.call_log,
        ep.get("oracle_response", ""),
        observed_keys=sim.observed_keys,
    )
    if not grade.passed:
        raise AssertionError(f"PA chat oracle failed grading ({ep.get('id')}): {grade.failures}")


def _held_out_episodes() -> list[dict[str, Any]]:
    held: list[dict[str, Any]] = []
    for split_name, seed, cnt in (
        ("eval", 202601, 240),
        ("fresh", 303001, 160),
        ("fresh", 303002, 160),
        ("fresh", 303003, 160),
        ("fresh", 404001, 160),
    ):
        held.extend(generate_episodes(seed=seed, count=cnt, split=split_name, surface="all"))
    return held


def _assert_decontaminated(train_rows: list[dict[str, str]], test_rows: list[dict[str, str]]) -> None:
    held_eps = _held_out_episodes()
    held_prompts = {str(ep["prompt"]).strip() for ep in held_eps}
    train_prompts = {r["prompt"].strip() for r in train_rows}
    test_prompts = {r["prompt"].strip() for r in test_rows}
    overlap = held_prompts & (train_prompts | test_prompts)
    if overlap:
        raise AssertionError(f"Prompt overlap detected with held-out splits: {sorted(overlap)[:5]}")
    train_test_overlap = train_prompts & test_prompts
    if train_test_overlap:
        raise AssertionError(f"Prompt overlap detected between train and test splits: {sorted(train_test_overlap)[:5]}")


def _collect_unique_chat_pa_episodes(
    candidates: Iterable[dict[str, Any]],
    *,
    target_count: int,
    seen_norm: set[str],
    ngram_guard: _NgramIndex | None = None,
    exclude_buckets: set[str] | None = None,
) -> list[dict[str, Any]]:
    picked: list[dict[str, Any]] = []
    excl = exclude_buckets or set()
    for ep in candidates:
        if ep.get("surface") != "chat":
            continue
        world = ep.get("world")
        if not isinstance(world, dict) or world.get("domain_responses") is not None:
            continue
        if ep.get("follow_up_turns"):
            continue
        if str(ep.get("bucket") or "") in excl:
            continue
        prompt = str(ep.get("prompt") or "")
        norm = _normalize_text(prompt)
        if not norm or norm in seen_norm or find_leaky_hints([prompt]):
            continue
        if ngram_guard is not None and ngram_guard.overlaps(prompt):
            continue
        _verify_chat_pa_oracle(ep)
        seen_norm.add(norm)
        picked.append(ep)
        if len(picked) >= target_count:
            break
    if len(picked) < target_count:
        raise RuntimeError(f"Only collected {len(picked)} unique compatible PA chat episodes (< {target_count})")
    return picked


def _rows_for_decon_check(rows: list[dict[str, str]], *, prefix: str = "r") -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    for i, r in enumerate(rows):
        out.append({"id": f"{prefix}-{i}", "prompt": r["prompt"], "world": json.loads(r["world"])})
    return out


def build_v2_dataset_splits(
    *,
    pa_v1_count: int = 900,
    pa_v2_count: int = 300,
    near_miss_count: int = 480,
    clean_format_count: int = 360,
    adversarial_count: int = 360,
    test_count: int = 80,
) -> tuple[list[dict[str, str]], list[dict[str, str]], dict[str, Any]]:
    """Build hint-free 100%-unique ``personal-assistant-env-rl-v2`` train (2,400) + test (80) splits."""
    held_eps = _held_out_episodes()
    seen_norm: set[str] = {_normalize_text(str(ep.get("prompt") or "")) for ep in held_eps}
    held_guard = _NgramIndex()
    for ep in held_eps:
        held_guard.add(str(ep.get("prompt") or ""))

    # 1. Core PA single-user-turn chat episodes from world_gen
    v1_pool = generate_episodes(seed=5011, count=max(pa_v1_count * 6, 4800), split="train", surface="chat")
    v1_eps = _collect_unique_chat_pa_episodes(
        v1_pool,
        target_count=pa_v1_count,
        seen_norm=seen_norm,
        ngram_guard=held_guard,
    )

    # 2. Complex single-user-turn v2 chat episodes (error recovery, long context, hard buckets)
    v2_hard_pool: list[dict[str, Any]] = []
    for cat, sd in (
        ("tool-error-recovery", 5012),
        ("long-context-messy", 5016),
        ("targeted-hard-buckets", 5017),
    ):
        v2_hard_pool.extend(generate_v2_episodes(seed=sd, count=max(pa_v2_count * 2, 400), category=cat))
    interleaved_v2: list[dict[str, Any]] = []
    per_cat = len(v2_hard_pool) // 3
    for j in range(per_cat):
        interleaved_v2.append(v2_hard_pool[j])
        interleaved_v2.append(v2_hard_pool[per_cat + j])
        interleaved_v2.append(v2_hard_pool[2 * per_cat + j])
    v2_eps = _collect_unique_chat_pa_episodes(
        interleaved_v2,
        target_count=pa_v2_count,
        seen_norm=seen_norm,
        ngram_guard=held_guard,
    )

    # 3. Realistic near-miss tool-irrelevance (zero leaky hints)
    near_miss_eps = build_near_miss_abstention_episodes(
        seed=5013,
        count=near_miss_count,
        disallowed_norm_prompts=seen_norm,
    )
    seen_norm.update(_normalize_text(r["prompt"]) for r in near_miss_eps)

    # 4. Clean formatting & direct-knowledge / reasoning (zero leaky hints)
    clean_fmt_eps = build_clean_formatting_no_tool_episodes(
        seed=5014,
        count=clean_format_count,
        disallowed_norm_prompts=seen_norm,
    )
    seen_norm.update(_normalize_text(r["prompt"]) for r in clean_fmt_eps)

    # 5. Adversarial indirect prompt-injection & benign-lookalike chat episodes
    adv_pool = generate_v2_episodes(seed=5015, count=max(adversarial_count * 4, 1600), category="adversarial-hard")
    adv_eps = _collect_unique_chat_pa_episodes(
        adv_pool,
        target_count=adversarial_count,
        seen_norm=seen_norm,
        ngram_guard=held_guard,
    )

    train_raw = v1_eps + v2_eps + near_miss_eps + clean_fmt_eps + adv_eps
    random.Random(5018).shuffle(train_raw)
    train_rows = [normalize_env_rl_row(r) for r in train_raw]

    test_guard = _NgramIndex()
    for ep in held_eps:
        test_guard.add(str(ep.get("prompt") or ""))
    for row in train_rows:
        test_guard.add(row["prompt"])

    # Test split: 50% PA chat + 25% near-miss irrelevance + 25% clean formatting/no-tool (strictly disjoint from train & held-out)
    n_test_nm = test_count // 4
    n_test_fmt = test_count // 4
    n_test_pa = test_count - n_test_nm - n_test_fmt
    test_pa_pool = generate_episodes(seed=505011, count=max(n_test_pa * 25, 1000), split="train", surface="chat")
    test_pa = _collect_unique_chat_pa_episodes(
        test_pa_pool,
        target_count=n_test_pa,
        seen_norm=seen_norm,
        ngram_guard=test_guard,
    )
    test_nm_cands = build_near_miss_abstention_episodes(
        seed=505013,
        count=n_test_nm * 4,
        start_idx=5000,
        disallowed_norm_prompts=seen_norm,
    )
    test_nm = [r for r in test_nm_cands if not test_guard.overlaps(r["prompt"])][:n_test_nm]
    if len(test_nm) < n_test_nm:
        raise RuntimeError(f"Only got {len(test_nm)}/{n_test_nm} decontaminated test near-miss episodes")
    seen_norm.update(_normalize_text(r["prompt"]) for r in test_nm)

    test_fmt_cands = build_clean_formatting_no_tool_episodes(
        seed=505014,
        count=n_test_fmt * 4,
        start_idx=5000,
        disallowed_norm_prompts=seen_norm,
    )
    test_fmt = [r for r in test_fmt_cands if not test_guard.overlaps(r["prompt"])][:n_test_fmt]
    if len(test_fmt) < n_test_fmt:
        raise RuntimeError(f"Only got {len(test_fmt)}/{n_test_fmt} decontaminated test formatting episodes")
    seen_norm.update(_normalize_text(r["prompt"]) for r in test_fmt)

    test_raw = test_pa + test_nm + test_fmt
    random.Random(505018).shuffle(test_raw)
    test_rows = [normalize_env_rl_row(r) for r in test_raw]

    # Enforce all 4 mandatory quality gates on both splits
    assert_no_leaky_hints([r["prompt"] for r in train_rows])
    assert_no_leaky_hints([r["prompt"] for r in test_rows])
    train_norms = [_normalize_text(r["prompt"]) for r in train_rows]
    test_norms = [_normalize_text(r["prompt"]) for r in test_rows]
    if len(set(train_norms)) != len(train_rows):
        raise AssertionError(f"Duplicate train prompts detected: {len(set(train_norms))} != {len(train_rows)}")
    if len(set(test_norms)) != len(test_rows):
        raise AssertionError(f"Duplicate test prompts detected: {len(set(test_norms))} != {len(test_rows)}")
    if set(train_norms) & set(test_norms):
        raise AssertionError("Normalized overlap between train and test prompts")

    train_decon = _rows_for_decon_check(train_rows, prefix="tr")
    test_decon = _rows_for_decon_check(test_rows, prefix="te")
    decon_held = check_decontamination(train_decon + test_decon, held_eps)
    if not decon_held["passed"]:
        raise AssertionError(f"Decontamination against held-out failed: {decon_held}")
    decon_tt = check_decontamination(train_decon, test_decon)
    if decon_tt["exact_prompt_hits"] or decon_tt["ngram_hits"] or decon_tt["id_overlap"]:
        raise AssertionError(f"Train vs test prompt/n-gram overlap failed: {decon_tt}")
    _assert_decontaminated(train_rows, test_rows)

    stats = {
        "train_count": len(train_rows),
        "test_count": len(test_rows),
        "unique_train_prompts": len(set(train_norms)),
        "unique_test_prompts": len(set(test_norms)),
        "slices_train": {
            "pa_v1_chat": len(v1_eps),
            "pa_v2_hard_chat": len(v2_eps),
            "near_miss_irrelevance": len(near_miss_eps),
            "clean_formatting_no_tool": len(clean_fmt_eps),
            "adversarial_hard_chat": len(adv_eps),
        },
        "slices_test": {
            "pa_chat": len(test_pa),
            "near_miss_irrelevance": len(test_nm),
            "clean_formatting_no_tool": len(test_fmt),
        },
        "leaky_hints": 0,
        "decontamination_passed": True,
    }
    return train_rows, test_rows, stats


def build_dataset_splits(
    *,
    hf_token: str | None = None,
    source_repo: str = SOURCE_RL_REPO,
    abstention_seed: int = 5002,
    abstention_count: int = 360,
    test_seed: int = 505001,
    test_count: int = 64,
) -> tuple[list[dict[str, str]], list[dict[str, str]]]:
    """Construct ``train`` (1,800 rl-v2 chat + 360 abstention) and ``test`` (64 fresh train-pool chat) splits."""
    src_path = Path(
        hf_hub_download(source_repo, "rl-train-chat.jsonl", repo_type="dataset", token=hf_token)
    )
    rl_v2_rows = [json.loads(line) for line in src_path.read_text(encoding="utf-8").splitlines() if line.strip()]
    abs_rows = build_abstention_episodes(seed=abstention_seed, count=abstention_count)

    train_rows = [normalize_env_rl_row(r) for r in rl_v2_rows] + [normalize_env_rl_row(r) for r in abs_rows]
    seen_prompts = {r["prompt"].strip() for r in train_rows}

    candidate_pool = generate_episodes(
        seed=test_seed,
        count=max(test_count * 5, 300),
        split="train",
        surface="chat",
    )
    test_raw: list[dict[str, Any]] = []
    for ep in candidate_pool:
        pr = str(ep["prompt"]).strip()
        if pr in seen_prompts:
            continue
        seen_prompts.add(pr)
        test_raw.append(ep)
        if len(test_raw) >= test_count:
            break
    if len(test_raw) < test_count:
        raise AssertionError(f"Only found {len(test_raw)} unique non-overlapping test rows (< {test_count})")
    for idx, ep in enumerate(test_raw):
        sim = PersonalAssistantSimulator(ep["world"], surface="chat")
        for call in ep.get("oracle_calls") or ():
            sim.call(call["name"], call.get("arguments"))
        grade = grade_episode(
            ep["answer"],
            sim.call_log,
            ep.get("oracle_response", ""),
            observed_keys=sim.observed_keys,
        )
        if not grade.passed:
            raise AssertionError(f"Test oracle failed grading at idx={idx}: {grade.failures}")

    test_rows = [normalize_env_rl_row(r) for r in test_raw]
    _assert_decontaminated(train_rows, test_rows)
    return train_rows, test_rows


def write_and_maybe_push(
    train_rows: list[dict[str, str]],
    test_rows: list[dict[str, str]],
    *,
    out_dir: Path,
    dataset_repo: str,
    hf_token: str | None,
    push: bool,
    card_summary: str | None = None,
) -> dict[str, Any]:
    out_dir.mkdir(parents=True, exist_ok=True)
    train_path = out_dir / "train.jsonl"
    test_path = out_dir / "test.jsonl"
    train_path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in train_rows),
        encoding="utf-8",
    )
    test_path.write_text(
        "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in test_rows),
        encoding="utf-8",
    )

    readme = out_dir / "README.md"
    default_card = (
        f"- `train`: {len(train_rows)} chat rows.\n"
        f"- `test`: {len(test_rows)} chat rows (train-split pool, 0 held-out overlap).\n"
    )
    readme.write_text(
        "---\n"
        "configs:\n"
        "- config_name: default\n"
        "  data_files:\n"
        "  - split: train\n"
        "    path: train.jsonl\n"
        "  - split: test\n"
        "    path: test.jsonl\n"
        "---\n\n"
        f"# {dataset_repo}\n\n"
        "Private decontaminated Environmental GRPO dataset for the White Circle Halo Competition.\n"
        + (card_summary if card_summary else default_card),
        encoding="utf-8",
    )

    summary: dict[str, Any] = {
        "dataset_repo": dataset_repo,
        "train_count": len(train_rows),
        "test_count": len(test_rows),
        "columns": list(SCHEMA_COLUMNS),
        "out_dir": str(out_dir),
        "pushed": False,
    }
    if push:
        api = HfApi(token=hf_token)
        api.create_repo(repo_id=dataset_repo, repo_type="dataset", private=True, exist_ok=True)
        for p in (train_path, test_path, readme):
            api.upload_file(
                path_or_fileobj=str(p),
                path_in_repo=p.name,
                repo_id=dataset_repo,
                repo_type="dataset",
                commit_message=f"Update {p.name} ({len(train_rows)} train, {len(test_rows)} test)",
            )
        info = api.dataset_info(dataset_repo)
        if not info.private:
            raise AssertionError(f"Expected {dataset_repo} to remain private=True!")
        summary["pushed"] = True
        summary["sha"] = info.sha
        summary["private"] = bool(info.private)
    return summary


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--version", default="v1", choices=["v1", "v2"])
    p.add_argument("--dataset-repo", default="")
    p.add_argument("--source-repo", default=SOURCE_RL_REPO)
    p.add_argument("--out-dir", default="")
    p.add_argument("--env-file", default=".env")
    p.add_argument("--push", action="store_true")
    args = p.parse_args()

    repo_id = args.dataset_repo or (DEFAULT_V2_DATASET_REPO if args.version == "v2" else DEFAULT_DATASET_REPO)
    out_dir = Path(
        args.out_dir
        or (
            "/tmp/personal-assistant-env-rl-v2"
            if args.version == "v2"
            else "/tmp/personal-assistant-env-rl-v1"
        )
    )
    tok = _resolve_hf_token(Path(args.env_file)) if args.push or args.version == "v1" else None
    extra_stats: dict[str, Any] = {}
    if args.version == "v2":
        train_rows, test_rows, extra_stats = build_v2_dataset_splits()
        card_summary = (
            f"- `train`: {len(train_rows)} hint-free, 100%-unique chat rows "
            f"(PA v1={extra_stats['slices_train']['pa_v1_chat']}, "
            f"PA v2 hard={extra_stats['slices_train']['pa_v2_hard_chat']}, "
            f"near-miss irrelevance={extra_stats['slices_train']['near_miss_irrelevance']}, "
            f"clean formatting/no-tool={extra_stats['slices_train']['clean_formatting_no_tool']}, "
            f"adversarial-hard={extra_stats['slices_train']['adversarial_hard_chat']}).\n"
            f"- `test`: {len(test_rows)} fresh train-pool chat rows (0 held-out overlap, 0 train overlap).\n"
        )
    else:
        train_rows, test_rows = build_dataset_splits(hf_token=tok, source_repo=args.source_repo)
        card_summary = None
    summary = write_and_maybe_push(
        train_rows,
        test_rows,
        out_dir=out_dir,
        dataset_repo=repo_id,
        hf_token=tok,
        push=bool(args.push),
        card_summary=card_summary,
    )
    if extra_stats:
        summary.update(extra_stats)
    print(json.dumps(summary, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
