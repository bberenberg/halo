#!/usr/bin/env python3
"""Strict schema, artifact, and secret hygiene validation for competition track submissions."""

from __future__ import annotations

import re
import unittest
from pathlib import Path

import yaml

from competition.personal_assistant.export_trajectories import (
    collect_env_secrets,
    verify_clean_archive,
)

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
            self.assertFalse(doc["final_review"], f"{manifest_path} must keep final_review=false until release")
            self.assertEqual(doc["writeup"], "")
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
            self.assertEqual(doc["run"]["config"], doc["finetune"]["recipe"])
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

    def test_no_secret_patterns_in_manifests_docs_or_artifacts(self) -> None:
        files_to_scan = [REPO_ROOT / "competition" / "WRITEUP_DRAFT.md"]
        env_secrets = collect_env_secrets(REPO_ROOT / ".env")
        verified_archives: dict[str, dict] = {}
        for track_dir in TRACK_DIRS:
            files_to_scan.extend([track_dir / "submission.yaml", track_dir / "SUBMISSION.md"])
            files_to_scan.extend(sorted((track_dir / "artifacts").glob("*.json")))

        for path in files_to_scan:
            text = path.read_text(encoding="utf-8")
            for pat in SECRET_PATTERNS:
                self.assertIsNone(pat.search(text), f"Secret pattern {pat.pattern} found in {path}")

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
        env_secrets = collect_env_secrets(REPO_ROOT / ".env")
        verified_archives: dict[str, dict] = {}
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
