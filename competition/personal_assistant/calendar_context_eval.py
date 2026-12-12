"""Evaluate calendar tool context separately from the scored model comparison."""

import argparse
import hashlib
import json
from collections import Counter
from copy import deepcopy
from pathlib import Path
from threading import Lock

from competition.personal_assistant.calendar_context import enrich
from competition.personal_assistant.collect_sft import _parse_tool_arguments
from competition.personal_assistant.eval_api_model import _post_chat_completions, evaluate_episodes
from competition.personal_assistant.lora_merge import build_chat_request_overrides
from competition.personal_assistant.replay_audit import digest, paired, replay, summarize
from competition.personal_assistant.weekday_holdout import score

URL = "http://127.0.0.1:8000/v1"


def _hash(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, allow_nan=False).encode()).hexdigest()


def _send(payload):
    return _post_chat_completions(base_url=URL, api_key="EMPTY", payload=payload, pacer=None)


class CalendarClient:
    def __init__(self, enabled, send=_send):
        self.enabled = enabled
        self.send = send
        self.receipts = []
        self.lock = Lock()

    def __call__(self, payload):
        raw = _hash(payload["messages"])
        outgoing = enrich(payload) if self.enabled else payload
        if raw != _hash(payload["messages"]):
            raise ValueError("Tool context mutated the source transcript")
        receipt = [raw, _hash(outgoing["messages"]), _hash(outgoing)]
        with self.lock:
            self.receipts.append(receipt)
        return self.send(outgoing)


def load_inputs(weekday, breadth):
    episodes = []
    for tag, path in (("weekday", weekday), ("breadth", breadth)):
        rows = [json.loads(line) for line in path.read_text().splitlines()]
        if not rows or len({r["id"] for r in rows}) != len(rows) or any(r["surface"] != "chat" for r in rows):
            raise ValueError("Missing, duplicate or non-chat observations")
        episodes.extend({**r, "_split_tag": tag} for r in rows)
    return episodes


def _check_requests(rows, receipts, enabled):
    expected = Counter()
    for row in rows:
        messages = deepcopy(row["messages"])
        for message in messages:
            for call in message.get("tool_calls") or []:
                function = call["function"]
                try:
                    _, arguments = _parse_tool_arguments(function.get("arguments"))
                except ValueError:
                    arguments = "{}"
                function["arguments"] = arguments
        boundaries = [i for i, m in enumerate(messages) if m["role"] == "assistant"]
        if row["api_error"]:
            boundaries.append(len(messages))
        for index in boundaries:
            history = messages[:index]
            derived = enrich({"messages": history})["messages"] if enabled else history
            expected[_hash(history), _hash(derived)] += 1
    if expected != Counter((a, b) for a, b, _ in receipts):
        raise ValueError("Transmitted calendar context disagrees with raw tool observations")
    return sum(n for (a, b), n in expected.items() if a != b)


def review(episodes, root):
    cases = {(r["_split_tag"], r["id"]): r for r in episodes}
    days = {key: row for key, row in cases.items() if key[0] == "weekday"}
    results = {}
    outcomes = {}
    for label in ("raw", "context"):
        trace = root / (label + ".jsonl")
        rows = [json.loads(line) for line in trace.read_text().splitlines()]
        checked = replay(cases, rows)
        requests = root / (label + "-requests.json")
        receipts = json.loads(requests.read_text())
        n = _check_requests(rows, receipts, label == "context")
        metrics = score(
            days,
            {k: checked[k] for k in days},
            [row for row in rows if row["split_tag"] == "weekday"],
        )
        decisions = metrics.pop("outcomes")
        breadth = {key: value for key, value in checked.items() if key[0] == "breadth"}
        results[label] = {
            "trace_sha256": digest(trace),
            "request_sha256": digest(requests),
            "requests": len(receipts),
            "enriched_requests": n,
            "weekday": metrics,
            "breadth": summarize(breadth, {}),
            "api_errors": sum(x["api_error"] for x in checked.values()),
            "incomplete": sum(x["incomplete"] for x in checked.values()),
        }
        outcomes[label] = {"breadth": breadth}
        for group in ("explicit", "neutral"):
            outcomes[label][group] = {
                key: {"audited": decisions[key[1]]} for key, row in days.items() if row["edge_case"] == group
            }
    results["changes"] = {k: paired(left, outcomes["context"][k], {}) for k, left in outcomes["raw"].items()}
    return results


def evaluate(episodes, root, model, profile, send=_send):
    root.mkdir(parents=True, exist_ok=False)
    for label in ("raw", "context"):
        client = CalendarClient(label == "context", send)
        report = evaluate_episodes(
            episodes,
            model_id=model,
            run_label=label,
            base_url=URL,
            api_key="EMPTY",
            episodes_jsonl=root / (label + ".jsonl"),
            concurrency=24,
            request_overrides=build_chat_request_overrides(profile, False),
            wc_audit_count=0,
            client_fn=client,
        )
        (root / (label + "-requests.json")).write_text(json.dumps(sorted(client.receipts)) + "\n")
        (root / (label + "-report.json")).write_text(json.dumps(report, sort_keys=True, indent=2) + "\n")
    result = review(episodes, root)
    (root / "comparison.json").write_text(json.dumps(result, sort_keys=True, indent=2) + "\n")
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    for name in ("weekday", "breadth", "output"):
        parser.add_argument("--" + name, type=Path, required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--profile", required=True)
    args = parser.parse_args()
    evaluate(load_inputs(args.weekday, args.breadth), args.output, args.model, args.profile)
