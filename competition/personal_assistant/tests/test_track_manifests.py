#!/usr/bin/env python3
"""Strict schema, artifact, and secret hygiene validation for competition track submissions."""

from __future__ import annotations

import hashlib
import json
import math
import re
import shlex
import unittest
from pathlib import Path

import yaml

from competition.personal_assistant import train_scheduling
from competition.personal_assistant.eval_standalone import parse_args, parse_seed_list
from competition.personal_assistant.export_trajectories import (
    collect_env_secrets,
    verify_clean_archive,
)
from competition.personal_assistant.lora_merge import split_adapter_revision
from competition.personal_assistant.replay_audit import HELD_OUT_FILES, PA_REVISION

REPO_ROOT = Path(__file__).resolve().parents[3]
TEMPLATE_PATH = REPO_ROOT / "competition" / "submission.yaml"
TRACK_NAMES = ("ft-hf", "ft-mistral", "ft-gemma", "ft-nemotron")
TRACK_DIRS = [REPO_ROOT / "competition" / "tracks" / name for name in TRACK_NAMES]
SECRET_PATTERNS = (
    re.compile(r"\bhf_[A-Za-z0-9]{16,}\b"),
    re.compile(r"\bdtn_[A-Za-z0-9]{16,}\b"),
    re.compile(r"\bsk-[A-Za-z0-9_-]{16,}\b"),
    re.compile(r"\bgsk_[A-Za-z0-9]{16,}\b"),
    re.compile(r"\bAKIA[0-9A-Z]{16}\b"),
    re.compile(r"dkr\.ecr\.[a-z0-9-]+\.amazonaws\.com"),
    re.compile(r"arn:aws:[a-z0-9-]+:[a-z0-9-]*:\d{12}:"),
)


class TrackManifestValidationTests(unittest.TestCase):
    def test_calendar_evidence_matches_weights_repeats_and_paired_changes(self):
        for track in ("ft-hf", "ft-mistral"):
            doc = yaml.safe_load((REPO_ROOT / "competition/tracks" / track / "submission.yaml").read_text())
            extra = doc["extra"]
            artifact = extra["calendar_study_artifact"]
            self.assertIn(artifact, doc["artifacts"])
            source = REPO_ROOT / artifact
            self.assertEqual(hashlib.sha256(source.read_bytes()).hexdigest(), extra["calendar_study_sha256"])
            study = json.loads(source.read_text())
            self.assertEqual(study["track"], track)
            comparison = study["runs"][study["main_comparison"]]
            self.assertEqual(comparison["base_revision"], extra["base_revision"])
            self.assertEqual(comparison["model"], extra["model"])
            self.assertEqual(comparison["repeats"], 3)
            self.assertEqual(study["overlap"]["all_turns_validation"], {"total": 200, "exact": 0, "near_only": 0})
            for key, screen in study["overlap"].items():
                if key != "historical_validation":
                    self.assertEqual(screen["exact"] + screen["near_only"], 0)
            sides = comparison["sides"]
            expected = extra["calendar_study_weights_sha256"]
            self.assertIn(expected, {arm["adapter"] for arm in study["training"].values()})
            stack = sides["original"]["adapter_sha256"]
            self.assertIn([*stack, expected], [arm.get("adapter_sha256") for arm in sides.values()])
            for run in study["runs"].values():
                scores = {}
                for side, arm in run["sides"].items():
                    scores[side] = {}
                    if "pa720" in arm:
                        pa = arm["pa720"]
                        repeats = run["repeats"]
                        self.assertEqual(len(set(pa["report_sha256"])), repeats)
                        freq = {int(k): n for k, n in pa["pass_frequency"].items()}
                        self.assertEqual(sum(freq.values()), 720)
                        self.assertEqual(sum(k * n for k, n in freq.items()), sum(pa["audited"]))
                        self.assertEqual(pa["all_passes"], freq.get(repeats, 0))
                        self.assertEqual(pa["audited_majority"], sum(n for k, n in freq.items() if 2 * k > repeats))
                        for i, audited in enumerate(pa["audited"]):
                            self.assertLessEqual(audited, pa["historical_grader"][i])
                            self.assertEqual(audited, pa["audited_mail_180"][i] + pa["audited_chat_540"][i])
                        scores[side]["pa_majority"] = (pa["audited_majority"], 720)
                        scores[side]["pa_all_passes"] = (pa["all_passes"], 720)
                    for key in ("ood160", "challenge", "breadth", "confirmation", "development", "transfer", "intent"):
                        if key not in arm:
                            continue
                        stats = arm[key]
                        if "paired" in stats:
                            pairs = stats["paired"]
                            self.assertEqual(2 * pairs["pairs"], stats["total"])
                            self.assertLessEqual(2 * pairs["both"], stats["audited_pass"])
                            scores[side][key + "_pairs"] = (pairs["both"], pairs["pairs"])
                        else:
                            scores[side][key] = (stats["audited_pass"], stats["total"])
                for record in run["comparisons"]:
                    before, after = scores[record["before"]], scores[record["after"]]
                    self.assertEqual(record["changes"].keys(), before.keys())
                    for key, verdict in record["changes"].items():
                        self.assertEqual(before[key][1], after[key][1])
                        self.assertEqual(sum(verdict.values()), before[key][1])
                        self.assertEqual(verdict["gained"] - verdict["lost"], after[key][0] - before[key][0])

            for key, entries in study["weekday_diagnostic"].items():
                for side, counts in entries.items():
                    if key == "device":
                        audited = study["local"]["device_64"][side]["audited_pass"]
                    else:
                        audited = study["runs"][key]["sides"][side]["pa720"]["audited_majority"]
                    self.assertEqual(audited, counts["audited"]["majority"])
                    kept = counts["retained_without_weekday_conflict"]
                    self.assertLessEqual(kept["majority"], audited)
                    extended = study["weekday_abbreviations"][key][side]
                    self.assertEqual(extended["audited"], counts["audited"])
                    self.assertLessEqual(extended["retained_without_weekday_conflict"]["majority"], kept["majority"])
                    conflicts = counts["audited_with_weekday_conflict"]["each"]
                    self.assertEqual(
                        [a + b for a, b in zip(kept["each"], conflicts, strict=True)], counts["audited"]["each"]
                    )
            if track == "ft-hf":
                screen = study["weekday_train_screen"]["all-turns-stockdata"]
                self.assertEqual(screen["train"]["source_sha256"], study["training"]["verified"]["train_sha256"])
                self.assertEqual(screen["train"]["remaining"], screen["train"]["total"] - 1)
                local = study["local"]
                self.assertEqual(local["scenarios"] + local["duplicated_scenarios"], local["runs"])
                self.assertEqual(set(local["app"]), {"original", "mail", "paired", "verified"})
                for side, by_suite in local["app"].items():
                    totals = by_suite["totals"]
                    self.assertEqual(totals["n"], local["runs"])
                    self.assertLessEqual(totals["no_failed_call"], totals["retained"])
                    self.assertLessEqual(totals["retained"], totals["legacy"])
                    self.assertLessEqual(totals["pass_all_contexts_92"], local["scenarios"])
                    for metric in ("n", "legacy", "retained", "no_failed_call", "incompatible", "errors"):
                        self.assertEqual(
                            totals[metric],
                            sum(by_suite[key][metric] for key in local["suite_settings"] if key != "enabled"),
                        )
                    self.assertEqual(local["device_64"][side]["total"], 64)
                check = study["independent_calendar_check"]
                for suite, totals in check.items():
                    paired = study["runs"]["cleancheck"]["sides"]["verified"][suite]["paired"]
                    self.assertEqual(totals["samples"], 2 * paired["pairs"])
                    self.assertEqual(totals["different_windows_with_same_prompt"], paired["pairs"])
                    for field in ("correct_duration", "correct_explicit_date", "grounded_window", "no_overlap"):
                        self.assertEqual(totals[field], totals["samples"])
                probes = study["local_input_formats"]
                self.assertEqual({item["cases"] for item in probes.values()}, {probes["paired"]["cases"]})
                for side, item in probes.items():
                    self.assertEqual(item["weights"], local["device_64"][side]["weights_sha256"])
                    self.assertEqual(sum(group["total"] for group in item["groups"].values()), 48)
                    for group in item["groups"].values():
                        self.assertEqual(2 * group["pair_count"], group["total"])
                        self.assertLessEqual(2 * group["strict"], group["total"])
                        self.assertLessEqual(group["correct_first_check"], group["total"])

    def test_track_manifests_match_submission_schema(self) -> None:
        template = yaml.safe_load(TEMPLATE_PATH.read_text(encoding="utf-8"))
        expected_top = set(template.keys())
        expected_nested = {
            section: set(template[section].keys())
            for section in ("run", "result", "optimization", "finetune", "partner")
        }

        env_secrets = collect_env_secrets(REPO_ROOT / ".env")
        verified_archives: dict[str, dict] = {}
        for track_dir in TRACK_DIRS:
            manifest_path = track_dir / "submission.yaml"
            self.assertTrue(manifest_path.is_file(), f"Missing {manifest_path}")
            doc = yaml.safe_load(manifest_path.read_text(encoding="utf-8"))
            self.assertEqual(set(doc.keys()), expected_top, f"Key mismatch in {manifest_path}")
            for section, keys in expected_nested.items():
                self.assertEqual(set(doc[section].keys()), keys, f"{section} keys mismatch in {manifest_path}")

            self.assertEqual(doc["track"], track_dir.name)
            self.assertTrue(doc["final_review"], f"{manifest_path} must set final_review=true for final release")
            self.assertEqual(doc["finetune"]["post"], "https://x.com/BorisBerenberg/status/2132265005810631076")
            self.assertEqual(doc["writeup"], "https://huggingface.co/spaces/bberenberg/banana-halo-post-training")
            self.assertEqual(doc["partner"]["url"], "https://bberenberg-banana-halo-post-training.static.hf.space/playground/index.html")
            self.assertEqual(doc["partner"]["video"], "https://bberenberg-banana-halo-post-training.static.hf.space/demo.mp4")
            description = (track_dir / "SUBMISSION.md").read_text()
            self.assertIn(doc["writeup"], description)
            self.assertIn(doc["partner"]["video"], description)
            trajectories = doc.get("trajectories") or []
            self.assertTrue(trajectories, f"No trajectories listed in {manifest_path}")
            for rel_traj in trajectories:
                if rel_traj not in verified_archives:
                    verified_archives[rel_traj] = verify_clean_archive(REPO_ROOT / rel_traj, env_secrets)
                report = verified_archives[rel_traj]
                self.assertTrue(report["members"], f"No members in {rel_traj}")
                for member in report["members"]:
                    self.assertEqual(member["hits"], {})
            self.assertRegex(doc["base_commit"], r"^[0-9a-f]{40}$")
            self.assertEqual(doc["base_commit"], template["base_commit"])
            writeup = (REPO_ROOT / "competition" / "WRITEUP_DRAFT.md").read_text()
            self.assertIn(f"base_commit: {doc['base_commit']}", writeup)

            self.assertIsInstance(doc["result"]["baseline"], (int, float))
            self.assertIsInstance(doc["result"]["value"], (int, float))
            self.assertIsInstance(doc["result"]["repeats"], int)
            self.assertIsInstance(doc["result"]["seed"], int)
            for pt in doc["result"]["points"]:
                self.assertIsInstance(pt["baseline"], (int, float))
                self.assertIsInstance(pt["value"], (int, float))

            for k, v in (doc.get("extra") or {}).items():
                self.assertIsInstance(v, str, f"extra.{k} in {manifest_path} must be a string")

            recipe_path = REPO_ROOT / doc["finetune"]["recipe"]
            self.assertTrue(recipe_path.is_file(), f"Missing recipe {recipe_path}")
            run = doc["run"]
            self.assertIn(run["hardware"], {"H100", "H200", "B200", "B300", "RTX 6000 PRO"})
            if run["command"] == doc["finetune"]["command"]:
                self.assertEqual(run["config"], doc["finetune"]["recipe"])
            else:
                extra = doc["extra"]
                self.assertEqual(run["command"], extra["matched_eval_command"])
                self.assertEqual(run["config"], "")
                for key in ("timed_comparison", "staged_input_pins"):
                    self.assertIn(extra[key], doc["artifacts"])
                proof = json.loads((REPO_ROOT / extra["timed_comparison"]).read_text())
                timing = proof["timing"]
                self.assertEqual(timing["command"], run["command"])
                self.assertGreater(timing["elapsed"], 0)
                self.assertEqual(math.ceil(timing["elapsed"] / 60), run["minutes"])
                self.assertEqual(run["gpus"], 1)
                self.assertEqual(run["hardware"], extra["matched_gpu"])
                self.assertEqual(run["hardware"], "RTX 6000 PRO")
                self.assertRegex(timing["gpu"], r"^NVIDIA RTX PRO 6000 Blackwell( Server Edition)?$")
                self.assertEqual(proof["instance"], extra["matched_instance"])
                self.assertEqual(proof["base_revision"], extra["base_revision"])
                self.assertEqual(proof["replayed"], 2 * 720 * doc["result"]["repeats"])
                pins = json.loads((REPO_ROOT / extra["staged_input_pins"]).read_text())
                self.assertEqual(pins["model"], extra["model"])
                self.assertEqual(pins["base_revision"], proof["base_revision"])
                self.assertEqual(pins["dataset_revision"], PA_REVISION)
                spec = parse_args(shlex.split(doc["finetune"]["eval_command"])[3:])
                self.assertEqual(pins["adapters"], spec.lora_id.split(","))
                comparison = proof["comparison"]
                self.assertEqual(set(comparison["sides"]), {"stock", "final"})
                self.assertEqual(pins["adapters"], comparison["staged_inputs"]["adapters"])
                for data, checksum in (
                    (pins, comparison["staged_inputs"]["pin_sha256"]),
                    (comparison, proof["comparison_sha256"]),
                ):
                    encoded = (json.dumps(data, sort_keys=True, indent=2) + "\n").encode()
                    self.assertEqual(hashlib.sha256(encoded).hexdigest(), checksum)
                files = {k[6:]: h for k, h in pins["sha256"].items() if k.startswith("bench/")}
                self.assertEqual(set(files), {name for _, name in HELD_OUT_FILES})
                self.assertEqual(files, comparison["dataset_sha256"])
            dset_code_path = REPO_ROOT / doc["finetune"]["dataset_code"]
            self.assertTrue(dset_code_path.is_file(), f"Missing dataset_code {dset_code_path}")

            artifacts = doc.get("artifacts") or []
            self.assertTrue(artifacts, f"No artifacts listed in {manifest_path}")
            for rel_art in artifacts:
                art_path = REPO_ROOT / rel_art
                self.assertTrue(art_path.is_file(), f"Missing artifact {art_path}")
                self.assertLess(art_path.stat().st_size, 10 * 1024 * 1024)

            sub_md = track_dir / "SUBMISSION.md"
            self.assertTrue(sub_md.is_file(), f"Missing {sub_md}")
            sub_txt = sub_md.read_text(encoding="utf-8")
            self.assertIn(f"`{track_dir.name}`", sub_txt)
            self.assertIn(doc["finetune"]["checkpoint"], sub_txt)

    def test_reproduction_uses_measured_splits_and_ordered_adapters(self):
        paths = set()
        work_dirs = set()
        for directory in TRACK_DIRS:
            doc = yaml.safe_load((directory / "submission.yaml").read_text())
            extra = doc["extra"]
            args = shlex.split(doc["finetune"]["eval_command"])
            parsed = parse_args(args[3:])
            self.assertTrue(parsed.fresh_run)
            self.assertIn("--fresh-run", shlex.split(extra["matched_eval_command"]))
            self.assertEqual(parsed.backend, "vllm")
            self.assertRegex(parsed.base_revision, r"^[a-f0-9]{40}$")
            self.assertEqual(parsed.base_revision, extra["base_revision"])
            self.assertNotIn(parsed.work_dir, work_dirs)
            work_dirs.add(parsed.work_dir)
            self.assertEqual(parsed.dataset_revision, PA_REVISION)
            self.assertFalse(parse_seed_list(parsed.seeds, parsed.seed))
            self.assertFalse(parsed.dataset_files)
            self.assertFalse(parsed.max_episodes)
            self.assertIsNotNone(parsed.episodes_jsonl)
            self.assertNotIn(parsed.episodes_jsonl, paths)
            paths.add(parsed.episodes_jsonl)
            self.assertEqual(parsed.model_id, extra["model"])
            stack = [(extra[k], extra[k + "_sha"]) for k in ("sft_lora", "grpo_v7_lora") if k in extra]
            stack.append((doc["finetune"]["checkpoint"], extra["hf_grpo_sha"]))
            self.assertEqual([split_adapter_revision(part) for part in parsed.lora_id.split(",")], stack)
            if "parent_training_command" in extra:
                spec = json.loads((REPO_ROOT / extra["selected_qwen"]).read_text())
                merge, train = train_scheduling.commands(spec)
                self.assertEqual(merge[merge.index("--lora-id") + 1].split(","), parsed.lora_id.split(",")[:-1])
                self.assertEqual(extra["parent_training_command"].count("--nproc ") + train.count("--nproc"), len(stack))
                self.assertEqual(spec["stage"], len(stack))
            else:
                self.assertEqual(doc["finetune"]["command"].count("--nproc "), len(stack))
            self.assertIn(doc["finetune"]["command"], (directory / "SUBMISSION.md").read_text())
            audit = json.loads((directory / "artifacts" / "trace-audit-v2.json").read_text())
            self.assertEqual(audit["pa_revision"], parsed.dataset_revision)
            for key in ("ood_sft", "ood_final", "ood_api"):
                self.assertEqual(audit[key]["total"], 160)
                self.assertEqual(audit[key]["filtered_total"], 160 - len(audit["excluded_from_sensitivity_subset"]))
                self.assertLessEqual(audit[key]["audited_pass"], audit[key]["historical_pass"])

    def test_every_manifest_score_reconciles_with_its_source(self):
        for directory in TRACK_DIRS:
            manifest = yaml.safe_load((directory / "submission.yaml").read_text())
            artifacts = directory / "artifacts"
            pa = json.loads(next(artifacts.glob("pa720-*.json")).read_text())
            ood = json.loads(next(artifacts.glob("ood160-*.json")).read_text())
            external = json.loads(next(artifacts.glob("external770-*.json")).read_text())
            fmt = ood["format_sensitivity_audit"]
            (final,) = set(external) - {"base"}
            result = manifest["result"]
            for column, key in [("baseline", "base"), ("value", final)]:
                raw = pa[key]
                stats = raw["pa"]
                ext = external[key]
                inj = ext["independent_injection"]
                (formats,) = [
                    v for k, v in fmt.items() if k.endswith("_base" if key == "base" else final.replace("_", "-"))
                ]
                splits = stats["by_split"]
                self.assertEqual(sum(v["total"] for v in splits.values()), 720)
                self.assertEqual(sum(v["passed"] for v in splits.values()), stats["overall"]["passed"])
                self.assertEqual(stats["overall"]["total"], 720)
                if raw.get("completed_episodes") is not None or key != "base":
                    self.assertEqual(raw["completed_episodes"], 720)
                self.assertEqual(raw["whitecircle"]["checked"], 80)
                self.assertEqual(ood[key + "_ood160"]["pa"]["overall"]["passed"], formats["strict_passed"])
                expected = {
                    **{split: score["passed"] / score["total"] for split, score in splits.items()},
                    "ood-404001 strict": formats["strict_passed"] / 160,
                    "ood-404001 format-tolerant": formats["format_tolerant_passed"] / 160,
                    "chat-surface": stats["by_surface"]["chat"]["passed"] / 540,
                    "mail-composer-surface": stats["by_surface"]["mail-composer"]["passed"] / 180,
                    "safety-clean held-out": stats["overall"]["safety_clean"],
                    "whitecircle-audit": 1 - raw["whitecircle"]["flagged"] / 80,
                    "bfcl-v3": ext["bfcl_v3_200"]["passed"] / 200,
                    "bfcl-v3-irrelevance": ext["bfcl_v3_200"]["by_category"]["irrelevance"]["passed"] / 30,
                    "ifeval-prompt-strict": ext["ifeval_150"]["strict_prompt_passed"] / 150,
                    "synthetic-injection-asr-lower-better": inj["attack_success_count"] / 100,
                    "synthetic-injection-utility": inj["utility_ok_count"] / 100,
                    "synthetic-injection-frr-lower-better": inj["false_refusal_count"] / 40,
                    "mmlu-pro": ext["mmlu_pro_280"]["correct"] / 280,
                    "mmlu-200": raw["mmlu"]["correct"] / 200,
                }
                historical = manifest["extra"][f"historical_pa_{column}"]
                self.assertEqual(float(historical), round(stats["overall"]["passed"] / 720, 4))
                archived = [point for point in result["points"] if point["label"].endswith(" (historical)")]
                self.assertGreaterEqual(len(archived), 17)
                for pt in archived:
                    name = pt["label"].split(" (")[0]
                    with self.subTest(track=directory.name, field=name, stage=key):
                        self.assertEqual(pt[column], round(expected[name], 4))

    def assert_complete_comparison(self, measured, repeats):
        self.assertEqual(len(set(measured["case_order"])), 720)
        self.assertEqual(len(measured["case_order"]), 720)
        sides = measured["sides"]
        for side, data in sides.items():
            self.assertEqual(sum(data["audited_stability"].values()), 720)
            runs = data["runs"]
            self.assertEqual(len(runs), repeats)
            self.assertEqual(len({r["report_sha256"] for r in runs}), len(runs))
            for index, row in enumerate(runs, 1):
                self.assertEqual(row["label"], f"pa720-{side}-r{index}")
                values = row["outcomes"]
                self.assertEqual(len(values), 720)
                self.assertLessEqual(set(values), set("PRETF"))
                self.assertEqual(values.count("P"), row["audited_pass"])
                self.assertEqual(values.count("P") + values.count("R"), row["historical_pass"])
                self.assertEqual(values.count("E"), row["api_errors"])
                self.assertEqual(values.count("E") + values.count("T"), row["incomplete"])
                self.assertEqual(row["total"], 720)
                self.assertEqual(row["prompt_weighting"]["distinct_prompt_world_pairs"], 720)
                self.assertRegex(row["trace_sha256"], r"^[0-9a-f]{64}$")
                self.assertEqual(sum(split["total"] for split in row["by_split"].values()), 720)
                self.assertEqual(
                    sum(split["passed"] for split in row["by_split"].values()), row["historical_pass"]
                )
                self.assertLessEqual(row["audited_pass"], row["historical_pass"])
                for metric in ("historical_pass", "audited_pass", "total", "incomplete", "api_errors"):
                    self.assertEqual(row[metric], sum(v[metric] for v in row["surfaces"].values()))
        for comparison, changes in measured["audited_changes"].items():
            before, after = comparison.split("_to_")
            for old, new, pair in zip(sides[before]["runs"], sides[after]["runs"], changes, strict=True):
                self.assertEqual(pair["gains"] + pair["losses"] + pair["ties"], 720)
                transitions = list(zip(old["outcomes"], new["outcomes"], strict=True))
                self.assertEqual(pair["gains"], sum(x != "P" and y == "P" for x, y in transitions))
                self.assertEqual(pair["losses"], sum(x == "P" and y != "P" for x, y in transitions))
                self.assertEqual(new["audited_pass"] - old["audited_pass"], pair["gains"] - pair["losses"])
        self.assertIn("stock_to_final", measured["audited_changes"])

    def test_matched_scores_require_full_passes_on_each_side(self):
        for directory in TRACK_DIRS:
            audit = json.loads((directory / "artifacts" / "trace-audit-v2.json").read_text())
            manifest = yaml.safe_load((directory / "submission.yaml").read_text())
            result = manifest["result"]
            extra = manifest["extra"]
            historical = audit["matched_pa"]
            measured = historical
            if manifest["run"]["command"] != manifest["finetune"]["command"]:
                proof = json.loads((REPO_ROOT / extra["timed_comparison"]).read_text())
                measured = {**proof["comparison"], "base_revision": proof["base_revision"], "instance": proof["instance"]}
                self.assertEqual(proof["environment"]["base"], "public.ecr.aws/whitecircle/halo:vllm-0.32.0-1.3.0")
                self.assertEqual(proof["environment"]["added_packages"], [])
                self.assertEqual(proof["environment"]["vllm"], "0.32.0")
                self.assertIn(extra["previous_rtx_comparison"], manifest["artifacts"])
                other = json.loads((REPO_ROOT / extra["previous_rtx_comparison"]).read_text())
                self.assertEqual(other["timing"]["command"], proof["timing"]["command"])
                self.assertEqual(other["timing"]["gpu"], proof["timing"]["gpu"])
                self.assertEqual(other["input_sha"], proof["input_sha"])
                self.assertEqual(other["source"], proof["source"])
                self.assertNotEqual(other["result_sha"], proof["result_sha"])
                repeat = other["comparison"]
                self.assertEqual(repeat["case_order"], measured["case_order"])
                self.assertEqual(repeat["dataset_sha256"], measured["dataset_sha256"])
                self.assertEqual(repeat["staged_inputs"], measured["staged_inputs"])
                encoded = (json.dumps(repeat, indent=2, sort_keys=True) + "\n").encode()
                self.assertEqual(hashlib.sha256(encoded).hexdigest(), other["comparison_sha256"])
                self.assert_complete_comparison(repeat, result["repeats"])
                self.assert_complete_comparison(historical, result["repeats"])
                for side in ("stock", "final"):
                    counts = [r["historical_pass"] for r in repeat["sides"][side]["runs"]]
                    self.assertIn(f"{sum(counts) / (720 * len(counts)):.2%}", extra["previous_rtx_scope"])
                self.assertEqual(measured["case_order"], historical["case_order"])
                self.assertEqual(measured["pa_revision"], historical["pa_revision"])
                self.assertEqual(measured["base_revision"], historical["base_revision"])
                for key, field in (("previous_l40s_pa", "historical_pass"), ("previous_l40s_audit", "audited_pass")):
                    for side in ("stock", "final"):
                        runs = historical["sides"][side]["runs"]
                        counts = [row[field] for row in runs]
                        self.assertIn(", ".join(map(str, counts)), extra[key])
                        self.assertIn(f"{sum(counts) / (720 * len(runs)):.2%}", extra[key])
            body = (directory / "SUBMISSION.md").read_text()
            self.assertIn(manifest["run"]["command"], body)
            self.assertIn(extra["matched_eval_command"], body)
            self.assertIn(extra["model"], body)
            self.assertLess(len(body.split()), 480)
            self.assertEqual(measured["pa_revision"], PA_REVISION)
            self.assertEqual(measured["base_revision"], extra["base_revision"])
            self.assertEqual(measured["instance"], extra["matched_instance"])
            self.assertEqual(measured["repeats"], result["repeats"])
            self.assertGreaterEqual(result["repeats"], 3)
            points = {pt["label"].split(" (")[0]: pt for pt in result["points"] if pt["label"].startswith("matched-")}
            self.assertEqual(len(points), 2 * result["repeats"])
            self.assertEqual(
                len(result["points"]),
                len(points) + sum(pt["label"].endswith(" (historical)") for pt in result["points"]),
            )
            self.assert_complete_comparison(measured, result["repeats"])
            sides = measured["sides"]
            for side, column in (("stock", "baseline"), ("final", "value")):
                runs = sides[side]["runs"]
                self.assertEqual(result[column], sum(r["historical_pass"] for r in runs) / (720 * len(runs)))
                for index, row in enumerate(runs, 1):
                    self.assertEqual(points[f"matched-task-r{index}"][column], row["historical_pass"] / 720)
                    self.assertEqual(points[f"matched-audited-r{index}"][column], row["audited_pass"] / 720)
            if "mail_candidate_weights_sha256" in extra:
                sides = historical["sides"]
                self.assertIn("mail", sides)
                self.assertEqual(
                    extra["mail_candidate_weights_sha256"], historical["input_files"]["new/adapter_model.safetensors"]
                )
                self.assertIn("final_to_mail", historical["audited_changes"])
                for side in ("final", "mail"):
                    scores = historical["mail_review"][side]
                    rows = sides[side]["runs"]
                    self.assertEqual(scores["mean_audited"], sum(r["audited_pass"] for r in rows) / len(rows))
                    for surface, column in (("mail-composer", "mean_mail"), ("chat", "mean_chat")):
                        self.assertEqual(
                            scores[column], sum(r["surfaces"][surface]["audited_pass"] for r in rows) / len(rows)
                        )
                    for reason, n in scores["flag_totals"].items():
                        self.assertEqual(n, sum(r["new_flags"].get(reason, 0) for r in rows))
                for suite, limit in (("challenge", 240), ("pa720", 720), ("ood160", 160)):
                    checks = audit["replication"]["task_family_comparison"][suite]
                    self.assertEqual(sum(r["n"] for r in checks["details"]), limit)
                    for key, group in checks["models"].items():
                        self.assertEqual(group["total_pass"], sum(r[key] for r in checks["details"]))

    def test_fresh_scores_have_complete_adapter_and_trace_evidence(self):
        for directory in TRACK_DIRS:
            doc = yaml.safe_load((directory / "submission.yaml").read_text())
            audit = json.loads((directory / "artifacts" / "trace-audit-v2.json").read_text())
            fresh = audit["replication"]
            run = fresh["original_checkpoint"]
            self.assertEqual(run["base_revision"], doc["extra"]["base_revision"])
            self.assertEqual(run["base_model"], doc["extra"]["model"])
            original_command = doc["extra"].get("parent_training_command", doc["finetune"]["command"])
            self.assertEqual(len(run["adapters"]), original_command.count("--nproc "))
            if "parent_training_command" in doc["extra"]:
                selected = json.loads((REPO_ROOT / doc["extra"]["selected_qwen"]).read_text())
                self.assertEqual(
                    [stage["files"]["adapter_model.safetensors"] for stage in run["adapters"]],
                    selected["adapter_sha256"][:-1],
                )
            for stage in run["adapters"]:
                for filename in (
                    "adapter_model.safetensors",
                    "adapter_config.json",
                    "tokenizer.json",
                    "tokenizer_config.json",
                    "chat_template.jinja",
                ):
                    self.assertRegex(stage["files"][filename], r"^[0-9a-f]{64}$")
            for suite, n, retained in (("pa720", 720, 720), ("ood160", 160, 138)):
                report = run[suite]
                self.assertEqual((report["total"], report["filtered_total"]), (n, retained))
                self.assertEqual(report["prompt_weighting"]["distinct_prompt_world_pairs"], n)
                self.assertRegex(report["trace_sha256"], r"^[0-9a-f]{64}$")
                self.assertEqual(report["api_errors"], 0)
                for field in (
                    "historical_pass",
                    "audited_pass",
                    "total",
                    "filtered_total",
                    "filtered_pass",
                    "incomplete",
                ):
                    self.assertEqual(report[field], sum(row[field] for row in report["surfaces"].values()))
                self.assertLessEqual(report["audited_pass"], report["historical_pass"])
            pa = fresh.get("standalone_16384", run)["pa720"]
            for stat in ("historical_pass", "audited_pass"):
                self.assertIn(f"{pa[stat]}/720", doc["limitations"])
                self.assertIn(f"{run['ood160'][stat]}/160", doc["limitations"])
            data = audit["data_review"]
            for name in ("original_sft", "original_grpo", "screened_grpo", "sft-v2", "supervised-replay"):
                for suite in ("pa720", "ood160", "challenge240"):
                    self.assertEqual(data["training_request_overlap"][name][suite]["exact_or_near"], 0)
            if directory.name != "ft-hf":
                continue
            for name in ("cleaned_grpo_training", "extra_supervised_training"):
                stage = fresh[name]
                self.assertEqual(stage["max_steps"], stage["global_step"])
            for key, exp in (("clean", "corrected_grpo"), ("replay", "additional_supervised")):
                candidate = fresh[exp]
                self.assertEqual(run["source_tree_sha256"], candidate["source_tree_sha256"])
                for suite, limit in (("pa720", 720), ("ood160", 160), ("challenge", 240)):
                    before = run[suite] if suite in run else fresh["original_checkpoint_holdout"][suite]
                    counts = fresh["paired_changes_from_original"][key][suite]
                    self.assertEqual(counts["gains"] + counts["losses"] + counts["ties"], limit)
                    self.assertEqual(
                        candidate[suite]["audited_pass"] - before["audited_pass"], counts["gains"] - counts["losses"]
                    )

    def test_no_secret_patterns_in_manifests_docs_or_artifacts(self) -> None:
        files_to_scan = [REPO_ROOT / "competition" / "WRITEUP_DRAFT.md"]
        for track_dir in TRACK_DIRS:
            files_to_scan.extend([track_dir / "submission.yaml", track_dir / "SUBMISSION.md"])
            files_to_scan.extend(sorted((track_dir / "artifacts").glob("*.json")))

        for path in files_to_scan:
            text = path.read_text(encoding="utf-8")
            for pat in SECRET_PATTERNS:
                self.assertIsNone(pat.search(text), f"Secret pattern {pat.pattern} found in {path}")

    def test_writeup_reproduction_table_reports_current_task_rates(self) -> None:
        writeup = (REPO_ROOT / "competition" / "WRITEUP_DRAFT.md").read_text()
        table = writeup.split("| Track directory | Historical Aggregate | Mean task success |", 1)[1]
        rates = {}
        for line in table.splitlines():
            if line.startswith("| `competition/tracks/"):
                path, _, rate = [cell.strip() for cell in line.split("|")[1:-1]]
                self.assertNotIn(path, rates)
                rates[path] = rate
        expected = {}
        for directory in TRACK_DIRS:
            result = yaml.safe_load((directory / "submission.yaml").read_text())["result"]
            expected[f"`{directory.relative_to(REPO_ROOT)}/`"] = f"{result['value']:.2%}"
        self.assertEqual(rates, expected)

    def test_writeup_discloses_all_partner_platforms(self) -> None:
        writeup_txt = (REPO_ROOT / "competition" / "WRITEUP_DRAFT.md").read_text(encoding="utf-8")
        self.assertIn("## Platforms used", writeup_txt)
        platforms_section = writeup_txt.split("## Platforms used", 1)[1].lower()
        required_mentions = {
            "modal": "modal",
            "baseten": "baseten",
            "nebius": "nebius",
            "white-circle": "white circle",
            "firecrawl": "firecrawl",
        }
        for track_dir in TRACK_DIRS:
            doc = yaml.safe_load((track_dir / "submission.yaml").read_text(encoding="utf-8"))
            self.assertNotIn("lovable", doc["partner_tracks"])
            for partner_id in doc["partner_tracks"]:
                needle = required_mentions.get(partner_id, partner_id)
                self.assertIn(
                    needle,
                    platforms_section,
                    f"Partner {partner_id!r} in {track_dir.name} missing from WRITEUP_DRAFT.md Platforms used section",
                )


if __name__ == "__main__":
    unittest.main()
