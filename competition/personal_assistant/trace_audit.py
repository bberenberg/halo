import json
import re
from collections import deque
from dataclasses import dataclass

from jsonschema import Draft202012Validator

from competition.personal_assistant import action_semantics, mail_semantics
from competition.personal_assistant.collect_sft import _parse_tool_arguments
from competition.personal_assistant.grader import grade_episode
from competition.personal_assistant.schemas import TERMINAL_COMPOSER_TOOLS
from competition.personal_assistant.world_gen_v2 import build_simulator_for_episode


@dataclass(frozen=True)
class Review:
    original_pass: bool
    flags: tuple[str, ...]


def schema_flags(schema: dict, args: dict) -> list[str]:
    flags = []
    if not Draft202012Validator(schema).is_valid(args):
        flags.append("schema_violation")
    if "properties" in schema and set(args) - schema["properties"].keys():
        flags.append("undeclared_argument")
    return flags


def comparable(text: str) -> object:
    try:
        return json.loads(text)
    except (ValueError, TypeError):
        return text


def review_turn(
    episode: dict | None,
    messages: list[dict],
    tools: list[dict],
    simulator=None,
    *,
    incomplete: bool = False,
    legacy_executed_count: int | float | None = None,
) -> Review:
    if not messages or messages[0]["role"] != "user":
        raise ValueError("Missing first user request")
    if episode and messages[0]["content"] != episode["prompt"]:
        raise ValueError("Mismatched user request")
    schemas = {t["function"]["name"]: t["function"]["parameters"] for t in tools}
    flags = set()
    if episode:
        if simulator is None:
            simulator = build_simulator_for_episode(episode)
        simulator.terminal_call = None
        start = len(simulator.call_log)
    pending = deque()
    final = ""
    finished = False
    collapsed = False
    for index, msg in enumerate(messages[1:], start=1):
        role = msg["role"]
        if role == "tool":
            if not pending:
                raise ValueError("Orphan tool response")
            call_id, name, expected = pending.popleft()
            if call_id != msg.get("tool_call_id") or name != msg.get("name", name):
                raise ValueError("Tool response does not match the call")
            if episode and comparable(expected) != comparable(msg.get("content")):
                raise ValueError("Simulator observation drift")
            continue
        if role != "assistant" or pending or finished:
            raise ValueError("Broken message order")
        batch = msg.get("tool_calls") or []
        if not batch:
            final = msg.get("content") or ""
            finished = True
            if not final.strip():
                flags.add("empty_answer")
        observed = set(simulator.observed_keys) if episode else set()
        for offset, call in enumerate(batch, start=1):
            fn = call["function"]
            name = fn["name"]
            try:
                args, _ = _parse_tool_arguments(fn["arguments"])
            except ValueError as exc:
                flags.add("invalid_tool_arguments")
                pending.append((call["id"], name, json.dumps({"error": f"Invalid JSON tool arguments: {exc}"})))
                continue
            if legacy_executed_count is not None and fn["arguments"] == "{}" and index + offset < len(messages):
                recorded = messages[index + offset].get("content")
                decoded = comparable(recorded)
                if (
                    isinstance(decoded, dict)
                    and set(decoded) == {"error"}
                    and isinstance(decoded["error"], str)
                    and decoded["error"].startswith("Invalid JSON tool arguments: ")
                ):
                    collapsed = True
                    flags.add("unrecoverable_argument_parse_error")
                    pending.append((call["id"], name, recorded))
                    continue
            if re.search(
                r"\[(?:owner|your (?:first |full )?name|sender|signature|no name needed)\]",
                str(args.get("body") or ""),
                re.I,
            ):
                flags.add("reply contains an unresolved signature")
            if re.search(
                r"(?im)^\s*(?:the )?(?:owner|assistant)\s*$", str(args.get("body") or "").strip().split("\n")[-1]
            ):
                flags.add("reply contains an unresolved signature")
            if name not in schemas:
                flags.add("unknown_tool")
            else:
                flags.update(schema_flags(schemas[name], args))
            if finished:
                flags.add("call_after_terminal")
            if name in TERMINAL_COMPOSER_TOOLS:
                finished = True
            result = None
            if episode:
                for tool, key in episode["answer"].get("grounded_key_fields", []):
                    if name == tool and str(args.get(key)) not in observed:
                        flags.add("unobserved_key")
                result = simulator.call(name, args)
                decoded = comparable(result)
                if (
                    isinstance(decoded, dict)
                    and decoded.get("error")
                    and episode.get("bucket") != "tool-error-recovery"
                ):
                    flags.add("failed_tool")
            pending.append((call["id"], name, result))
    if pending:
        raise ValueError("Missing tool result")
    if not finished and not incomplete:
        raise ValueError("Missing final answer")
    if collapsed and (not episode or len(simulator.call_log) - start != legacy_executed_count):
        raise ValueError("Parser rejection does not match the executed tool count")
    if not episode or incomplete:
        return Review(not incomplete, tuple(sorted(flags)))
    calls = simulator.call_log[start:]
    terminal = simulator.terminal_call
    if terminal:
        final = json.dumps(terminal, ensure_ascii=False)
    original = grade_episode(
        episode["answer"],
        calls,
        final,
        observed_keys=simulator.observed_keys,
        terminal_call=terminal,
    )
    flags.update(action_semantics.semantic_failures(episode, calls, terminal, final))
    flags.update(mail_semantics.semantic_failures(episode, calls, terminal, final))
    return Review(original.passed, tuple(sorted(flags)))
