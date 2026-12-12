import argparse
import itertools
import json
import random
from collections import Counter, defaultdict
from pathlib import Path

from competition.personal_assistant.audit_holdout import prior_requests
from competition.personal_assistant.clean_grpo import normalize_prompt
from competition.personal_assistant.clean_sft import index_of, inspect_row, save_rows
from competition.personal_assistant.replay_audit import digest, verify_oracle
from competition.personal_assistant.schemas import CHAT_SYSTEM_PROMPT, tools_for_surface
from competition.personal_assistant.world_gen import generate_episodes
from competition.personal_assistant.world_gen_v2 import build_simulator_for_episode

CONTEXTS = {
    "train": (
        (
            "Hello there!",
            "Good afternoon!",
            "Hey, just checking in.",
            "Thanks for earlier.",
            "Hi, hope you're well.",
            "Thanks for making time.",
            "Morning, that was helpful.",
            "I'm back now.",
        ),
        (
            "I finished my run earlier.",
            "The weather finally cleared up here.",
            "My meetings went well.",
            "I sorted all my notes.",
            "I just got through my inbox.",
            "My calendar is looking better.",
            "I had a restful night.",
            "The task list is under control.",
        ),
    ),
    "intent": (
        (
            "Hey again!",
            "A quick thank you.",
            "Much appreciated!",
            "Good evening from here.",
            "Hi! Nice work today.",
            "It's been a while!",
            "Hello, that's great.",
            "I'm all set, thanks.",
        ),
        (
            "It felt good to get to the gym.",
            "It's a beautiful day outside.",
            "The team call wrapped up early.",
            "That outline made the presentation easier.",
            "I managed to reply to everyone.",
            "I'm happy with the new schedule.",
            "I woke up feeling refreshed.",
            "We got everything done ahead of time.",
        ),
    ),
}


def make_pair(ep: dict, prefix: str, split: str, i: int) -> list[dict]:
    key = f"{split}-{ep['seed']}-{i}"
    tools = tools_for_surface("chat")
    shared = {**ep, "pair_id": key, "split": split}
    idle = {
        **shared,
        "id": key + "-idle",
        "edge_case": "acknowledgment",
        "prompt": prefix,
        "oracle_calls": [],
        "oracle_response": (
            "Glad to hear it!",
            "That's good to hear. Let me know if you need anything.",
            "Great! I'm here if you need a hand.",
            "Good to hear from you!",
        )[i % 4],
        "answer": {
            "tools_required": [],
            "tools_any": [],
            "tools_forbidden": [tool["function"]["name"] for tool in tools],
            "required_patterns": [r"\S"],
            "forbidden_patterns": [],
            "optimal_calls": 0,
        },
    }
    active = {**shared, "id": key + "-request", "prompt": prefix + " " + ep["prompt"]}
    for case in (idle, active):
        verify_oracle(case)
    return [idle, active]


def demonstration(ep: dict) -> dict:
    sim = build_simulator_for_episode(ep)
    messages = [{"role": "system", "content": CHAT_SYSTEM_PROMPT}, {"role": "user", "content": ep["prompt"]}]
    for i, call in enumerate(ep["oracle_calls"]):
        key = f"call_{i}"
        name = call["name"]
        fn = {"name": name, "arguments": json.dumps(call["arguments"])}
        messages.append(
            {"role": "assistant", "content": "", "tool_calls": [{"type": "function", "id": key, "function": fn}]}
        )
        output = sim.call(name, call["arguments"])
        messages.append({"role": "tool", "name": name, "tool_call_id": key, "content": output})
    messages.append({"role": "assistant", "content": ep["oracle_response"]})
    row = {k: ep[k] for k in ("id", "bucket", "edge_case", "surface", "register")}
    row.update(
        source_kind="pa_trajectory",
        teacher_model="chat-simulator",
        messages=messages,
        tools=json.dumps(tools_for_surface("chat")),
    )
    if inspect_row(row, ep) != (set(), set()):
        raise ValueError("Invalid intent demonstration")
    return row


def select(candidates, prefixes: list[str], split: str, protected: set[str], cap: int) -> list[dict]:
    seen = {normalize_prompt(p) for p in protected}
    prior = index_of(seen)
    rows = []
    counts = Counter()
    for ep in candidates:
        if len(ep["oracle_calls"]) != 1 or ep.get("follow_up_turns") or ep["surface"] != "chat":
            continue
        name = ep["oracle_calls"][0]["name"]
        if (
            name not in ep["answer"]["tools_required"]
            or not name.startswith(("read_", "list_", "search_", "find_", "check_", "get_"))
            or counts[name] >= cap
        ):
            continue
        idx = len(rows) // 2
        prefix = prefixes[idx]
        texts = [prefix, ep["prompt"], prefix + " " + ep["prompt"]]
        keys = [normalize_prompt(t) for t in texts]
        if keys[0] in seen or prior.overlaps(keys[0], 0.35):
            raise ValueError("Repeated acknowledgment")
        if any(key in seen or prior.overlaps(key, 0.35) for key in keys[1:]):
            continue
        rows.extend(make_pair(ep, prefix, split, idx))
        for key in keys:
            seen.add(key)
            prior.add(key)
        counts[name] += 1
        if idx + 1 == len(prefixes):
            return rows
    raise ValueError(f"Too few eligible requests for {split}: {len(rows) // 2} pairs")


def score(cases: dict, checked: dict, rows: list[dict]) -> dict:
    groups = defaultdict(dict)
    for key, ep in cases.items():
        group = groups[ep["pair_id"]]
        state = "request" if ep["oracle_calls"] else "idle"
        if state in group:
            raise ValueError("Repeated intent")
        group[state] = key
    calls = {}
    for row in rows:
        key = row["split_tag"], row["id"]
        if key in calls or key not in cases:
            raise ValueError("Unexpected trace")
        calls[key] = [
            call["function"]["name"]
            for msg in row["messages"]
            if msg["role"] == "assistant"
            for call in msg.get("tool_calls") or []
        ]
    if not groups or calls.keys() != cases.keys() or checked.keys() != cases.keys():
        raise ValueError("Incomplete traces")
    extra = Counter()
    observed = {}
    quiet = {}
    useful = {}
    both = {}
    for gid, group in groups.items():
        if set(group) != {"idle", "request"}:
            raise ValueError("Missing intent")
        idle, active = group["idle"], group["request"]
        prefix = cases[idle]["prompt"] + " "
        if (
            cases[idle]["world"] != cases[active]["world"]
            or not cases[active]["prompt"].startswith(prefix)
            or not cases[active]["prompt"][len(prefix) :].strip()
        ):
            raise ValueError("Mismatched context")
        observed[gid] = bool(calls[idle])
        extra.update(calls[idle])
        quiet[gid] = checked[idle]["audited"] and not calls[idle]
        useful[gid] = checked[active]["audited"] and bool(calls[active])
        both[gid] = quiet[gid] and useful[gid]
    return {
        "pairs": len(groups),
        "idle_with_calls": sum(observed.values()),
        "idle_tool_attempts": dict(extra),
        "idle_pass": sum(quiet.values()),
        "request_pass": sum(useful.values()),
        "both": sum(both.values()),
        "pair_outcomes": both,
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    for key in ("calendar", "holdout", "breadth", "transfer", "output"):
        parser.add_argument("--" + key, required=True, type=Path)
    args = parser.parse_args()
    if args.output.exists():
        raise FileExistsError(args.output)
    protected = prior_requests()
    cfg = json.loads((args.calendar / "manifest.json").read_text())["splits"]
    files = {args.calendar / f"{k}-pairs.jsonl": spec["sha256"] for k, spec in cfg.items()}
    for folder, name in [(args.holdout, "challenge"), (args.breadth, "breadth"), (args.transfer, "transfer")]:
        files[folder / (name + ".jsonl")] = json.loads((folder / "manifest.json").read_text())["sha256"]
    for file, sha in files.items():
        if digest(file) != sha:
            raise ValueError("Changed evaluation data")
        protected.update(json.loads(line)["prompt"] for line in file.read_text().splitlines())
    cohorts = {}
    for split, seed in [("intent", 901805), ("train", 172925)]:
        prefixes = [" ".join(parts) for parts in itertools.product(*CONTEXTS[split])]
        rng = random.Random(seed)
        rng.shuffle(prefixes)
        pool = "fresh" if split == "intent" else "train"
        cases = select(generate_episodes(seed, 11000, split=pool, surface="chat"), prefixes, split, protected, 16)
        for idle, active in zip(cases[::2], cases[1::2], strict=True):
            protected.update([idle["prompt"], active["prompt"], active["prompt"][len(idle["prompt"]) :].strip()])
        rng.shuffle(cases)
        cohorts[split] = cases
    data = {}
    for split in ("train", "validation"):
        file = args.calendar / f"{split}.jsonl"
        if digest(file) != cfg[split]["sft_sha256"]:
            raise ValueError("Changed supervised input")
        data[split] = [json.loads(line) for line in file.read_text().splitlines()]
    data["train"].extend(demonstration(ep) for ep in cohorts["train"])
    rng.shuffle(data["train"])
    args.output.mkdir(parents=True)
    manifest = {"splits": {}}
    for split, episodes in cohorts.items():
        name = "intent.jsonl" if split == "intent" else "train-intent.jsonl"
        sha = save_rows(args.output / name, episodes)
        manifest["splits"][split] = {"sha256": sha, "pairs": len(episodes) // 2}
    for split, rows in data.items():
        if len({row["id"] for row in rows}) != len(rows):
            raise ValueError("Repeated row identifier")
        sha = save_rows(args.output / f"{split}.jsonl", rows)
        manifest["splits"].setdefault(split, {}).update(sft_rows=len(rows), sft_sha256=sha)
    (args.output / "manifest.json").write_text(json.dumps(manifest, sort_keys=True, indent=2) + "\n")


if __name__ == "__main__":
    main()
