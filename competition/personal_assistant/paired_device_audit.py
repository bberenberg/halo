import argparse
import hashlib
import json
import socket
import subprocess
import sys
import time
import urllib.request
from collections import Counter
from pathlib import Path

from competition.personal_assistant.clean_grpo import normalize_prompt
from competition.personal_assistant.eval_api_model import run_raw_api_episode
from competition.personal_assistant.replay_audit import digest, paired, replay, suites, summarize, verify_oracle
from competition.personal_assistant.world_gen import generate_episodes

SEED = 20261212
QUOTAS = {"chat": 48, "mail-composer": 16}


def freeze(old: list[dict]) -> dict:
    seen = {normalize_prompt(e["prompt"]) for e in old}
    counts = Counter()
    cases = {}
    for ep in generate_episodes(SEED, 320, split="fresh"):
        key = normalize_prompt(ep["prompt"])
        surface = ep["surface"]
        if key in seen or counts[surface] >= QUOTAS[surface]:
            continue
        seen.add(key)
        counts[surface] += 1
        ep["_split_tag"] = f"device-{SEED}"
        verify_oracle(ep)
        cases[(ep["_split_tag"], ep["id"])] = ep
    if counts != QUOTAS:
        raise ValueError("Insufficient unique requests")
    return cases


def run(binary: Path, model: Path, target: Path, cases: dict) -> dict:
    with socket.socket() as listener:
        listener.bind(("127.0.0.1", 0))
        port = listener.getsockname()[1]
    base = f"http://127.0.0.1:{port}/v1"
    args = [
        str(binary),
        "--model",
        str(model),
        "--host",
        "127.0.0.1",
        "--port",
        str(port),
        "--no-vision",
        "--ctx-size",
        "32768",
        "--max-tokens",
        "2048",
        "--prefix-cache-mem",
        "1GB",
        "--no-pld",
        "--prefill-chunk",
        "512",
        "--ssm-checkpoint-stride",
        "512",
    ]
    with target.with_suffix(".log").open("x") as log:
        proc = subprocess.Popen(args, stdout=log, stderr=log)
        try:
            deadline = time.monotonic() + 120
            while proc.poll() is None and time.monotonic() < deadline:
                try:
                    with urllib.request.urlopen(base + "/models", timeout=2) as response:
                        model_id = json.load(response)["data"][0]["id"]
                    break
                except OSError:
                    time.sleep(0.5)
            else:
                raise RuntimeError("Local model failed to start")
            with target.open("x") as stream:
                for i, ep in enumerate(cases.values(), 1):
                    start = time.monotonic()
                    row = run_raw_api_episode(
                        ep,
                        base_url=base,
                        model_id=model_id,
                        api_key="",
                        reasoning_effort="none",
                        request_overrides={"enable_thinking": False, "stream": False, "parallel_tool_calls": True},
                    )
                    row["wall_s"] = round(time.monotonic() - start, 3)
                    stream.write(json.dumps(row) + "\n")
                    stream.flush()
                    if i % 8 == 0 or row["api_error"]:
                        sys.stderr.write(f"{target.stem} {i} {row['api_error']=}\n")
        finally:
            if proc.poll() is None:
                proc.terminate()
                try:
                    proc.wait(timeout=10)
                except subprocess.TimeoutExpired:
                    proc.kill()
                    proc.wait()
    return replay(cases, [json.loads(line) for line in target.read_text().splitlines()])


def main() -> None:
    parser = argparse.ArgumentParser()
    for arg in ("server", "stock", "tuned", "output"):
        parser.add_argument("--" + arg, type=Path, required=True)
    args = parser.parse_args()
    pa, ood = suites()
    cases = freeze([*pa.values(), *ood.values()])
    args.output.mkdir(exist_ok=False, parents=True)
    data = args.output / "cases.jsonl"
    data.write_text("".join(json.dumps(ep, sort_keys=True) + "\n" for ep in cases.values()))
    report = {"seed": SEED, "server_sha256": digest(args.server), "cases_sha256": digest(data)}
    scores = {}
    for label, model in (("stock", args.stock), ("tuned", args.tuned)):
        target = args.output / f"{label}.jsonl"
        hashes = {}
        for path in sorted(model.glob("*.safetensors")):
            with path.open("rb") as file:
                hashes[path.name] = hashlib.file_digest(file, "sha256").hexdigest()
        scores[label] = run(args.server, model, target, cases)
        report[label] = {**summarize(scores[label], {}), "weights": hashes, "trace_sha256": digest(target)}
    report["paired"] = paired(scores["stock"], scores["tuned"], {})
    (args.output / "summary.json").write_text(json.dumps(report, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
