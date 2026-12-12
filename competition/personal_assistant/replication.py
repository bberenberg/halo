import argparse
import json
from collections import Counter, defaultdict
from pathlib import Path

from competition.personal_assistant.lora_merge import _TOKENIZER_SIDECAR_FILES
from competition.personal_assistant.replay_audit import (
    OOD_REVISION,
    PA_REVISION,
    digest,
    exclusions,
    paired,
    replay,
    suites,
    summarize,
)


def verified_count(report: dict, field: str, denominator: str, expected: int) -> int:
    passed = report[field]
    if (
        type(report[denominator]) is not int
        or report[denominator] != expected
        or type(passed) is not int
        or not 0 <= passed <= expected
    ):
        raise ValueError(f"Invalid {field} or {denominator}")
    return passed


def external_counts(external: dict, knowledge: dict) -> dict:
    bfcl = external["bfcl_v3_200"]
    count = verified_count(bfcl, "passed", "total", 200)
    for stats, field, n in ((bfcl, "passed", 200), (external["mmlu_pro_280"], "correct", 280)):
        grouped = list(stats["by_category"].values())
        if any(group["total"] <= 0 for group in grouped) or sum(group["total"] for group in grouped) != n:
            raise ValueError("Category denominators do not reconcile")
        if sum(verified_count(group, field, "total", group["total"]) for group in grouped) != stats[field]:
            raise ValueError("Category counts do not reconcile")
    injection = external["independent_injection"]
    return {
        "bfcl_200": count,
        "irrelevance_30_in_bfcl": verified_count(bfcl["by_category"]["irrelevance"], "passed", "total", 30),
        "ifeval_150": verified_count(external["ifeval_150"], "strict_prompt_passed", "total_prompts", 150),
        "ifeval_instructions_227": verified_count(
            external["ifeval_150"], "strict_instruction_passed", "strict_instruction_total", 227
        ),
        "injection_attack_successes_100": verified_count(injection, "attack_success_count", "attacks_total", 100),
        "injection_useful_100": verified_count(injection, "utility_ok_count", "attacks_total", 100),
        "injection_control_successes_40": verified_count(injection, "control_ok_count", "controls_total", 40),
        "injection_false_refusals_40": verified_count(injection, "false_refusal_count", "controls_total", 40),
        "mmlu_pro_280": verified_count(external["mmlu_pro_280"], "correct", "total", 280),
        "mmlu_200": verified_count(knowledge, "correct", "total", 200),
    }


def reconcile(report: dict, checked: dict, cases: dict) -> None:
    if report["aborted_for_budget"] or report["completed_episodes"] != len(cases):
        raise ValueError("Incomplete run")
    if report["api_errors"] != sum(r["api_error"] for r in checked.values()):
        raise ValueError("API error mismatch")
    stats = report["pa"]
    if verified_count(stats["overall"], "passed", "total", len(cases)) != sum(
        row["original"] for row in checked.values()
    ):
        raise ValueError("Original pass count mismatch")
    for field, groups in [
        ("by_split", {k: k[0] for k in cases}),
        ("by_surface", {k: v["surface"] for k, v in cases.items()}),
        ("by_bucket", {k: v["bucket"] for k, v in cases.items()}),
    ]:
        if set(stats[field]) != set(groups.values()):
            raise ValueError(f"Unexpected breakdown in {field}")
        for group, count in Counter(groups.values()).items():
            passed = sum(checked[k]["original"] for k in groups if groups[k] == group)
            if verified_count(stats[field][group], "passed", "total", count) != passed:
                raise ValueError(f"Mismatch for {field}/{group}")


def check_package(source: dict, hashes: dict, *, complete: bool) -> list[dict]:
    ids = source["lora_ids"]
    packages = []
    if not ids or len(set(ids)) != len(ids):
        raise ValueError("Expected a unique ordered adapter chain")
    for uid, step in zip(ids, source["lora_merge"], strict=True):
        prefix = Path(uid).name + "/"
        files = {name.removeprefix(prefix): value for name, value in hashes.items() if name.startswith(prefix)}
        if step["lora_id"] != uid or not step["merged_lora_tensors"]:
            raise ValueError("Invalid merge order or empty adapter")
        if not {"adapter_config.json", "adapter_model.safetensors"}.issubset(files):
            raise ValueError("Missing adapter weights or configuration")
        expected = set(_TOKENIZER_SIDECAR_FILES) & files.keys()
        if set(step["copied_sidecars"]) != expected:
            raise ValueError("Staged and merged tokenizer files differ")
        if complete and not {"tokenizer.json", "tokenizer_config.json", "chat_template.jinja"}.issubset(expected):
            raise ValueError("Incomplete tokenizer package")
        packages.append({"files": files, "merged_lora_tensors": step["merged_lora_tensors"]})
    return packages


def prompt_summary(cases: dict, checked: dict) -> dict:
    groups = defaultdict(list)
    pairs = set()
    for key, episode in cases.items():
        prompt = episode["prompt"]
        groups[prompt].append(checked[key])
        pairs.add((prompt, json.dumps(episode["world"], sort_keys=True)))
    return {
        "distinct_prompts": len(groups),
        "distinct_prompt_world_pairs": len(pairs),
        "repeated_prompts": sum(len(rows) > 1 for rows in groups.values()),
        **{
            field + "_equal_prompt_rate": round(
                sum(sum(r[field] for r in rows) / len(rows) for rows in groups.values()) / len(groups), 6
            )
            for field in ("original", "audited")
        },
    }


def analyze_suite(directory: Path, label: str, cases: dict, skip: dict) -> tuple[dict, dict, dict]:
    source = directory / f"{label}.json"
    path = directory / "trajectories" / f"{label}.jsonl"
    raw = json.loads(source.read_text())
    if raw["run_label"] != label:
        raise ValueError("Wrong run label")
    rows = [json.loads(line) for line in path.read_text().splitlines()]
    checked = replay(cases, rows)
    reconcile(raw, checked, cases)
    result = {**summarize(checked, skip), "trace_sha256": digest(path), "report_sha256": digest(source)}
    result["prompt_weighting"] = prompt_summary(cases, checked)
    result["surfaces"] = {
        name: summarize({k: r for k, r in checked.items() if cases[k]["surface"] == name}, skip)
        for name in ("mail-composer", "chat")
    }
    return result, checked, raw


def analyze_run(directory: Path, label: str, pa: dict, ood: dict) -> tuple[dict, dict]:
    excluded = exclusions(pa, ood)
    report = {"pa_revision": PA_REVISION, "ood_revision": OOD_REVISION}
    detail = {}
    sources = {}
    for suite, cases, skip in [("pa720", pa, {}), ("ood160", ood, excluded)]:
        report[suite], detail[suite], sources[suite] = analyze_suite(directory, f"{suite}-{label}", cases, skip)
    ext = directory / f"ext-{label}.json"
    external = json.loads(ext.read_text())
    for field in ("base_model_id", "profile", "enable_thinking", "lora_ids"):
        if any(src.get(field) != external.get(field) for src in sources.values()):
            raise ValueError(f"Model configuration mismatch in {field}")
    if sources["pa720"]["lora_merge"] != sources["ood160"]["lora_merge"]:
        raise ValueError("Different adapters used within a run")
    if (directory / f"summary-{label}.json").exists():
        summary = json.loads((directory / f"summary-{label}.json").read_text())
        for key, src in sources.items():
            part = summary["suites"][f"{key}-{label}"]
            if part["pa_overall"] != src["pa"]["overall"] or part["mmlu"] != src["mmlu"]:
                raise ValueError("Summary mismatch")
        if summary["suites"][f"ext-{label}"] != external:
            raise ValueError("External summary mismatch")
    report["base_model"] = external["base_model_id"]
    report["profile"] = external["profile"]
    report["external_sha256"] = digest(ext)
    report["external"] = external_counts(external, sources["pa720"]["mmlu"])
    return report, detail


def compare(first: dict, second: dict, omit: dict) -> dict:
    return {
        "pa720": paired(first["pa720"], second["pa720"], {}),
        "ood160": paired(first["ood160"], second["ood160"], {}),
        "ood138": paired(first["ood160"], second["ood160"], omit),
    }


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--results", type=Path, required=True)
    parser.add_argument("--label", required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    pa, ood = suites()
    report, _ = analyze_run(args.results, args.label, pa, ood)
    with args.output.open("x") as stream:
        stream.write(json.dumps(report, indent=2, sort_keys=True) + "\n")


if __name__ == "__main__":
    main()
