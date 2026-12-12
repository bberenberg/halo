#!/usr/bin/env python3
"""Unit tests for secret scrubbing and trajectory tarball validation."""

from __future__ import annotations

import tarfile
import tempfile
import unittest
from pathlib import Path

from competition.personal_assistant.export_trajectories import (
    collect_env_secrets,
    export_scrubbed_trajectories,
    redact_text,
    scan_for_secrets,
    verify_clean_archive,
)


class ExportTrajectoriesTests(unittest.TestCase):
    def test_embedded_token_and_local_identity(self):
        token = "eyJ" + "a" * 15 + "." + "b" * 24 + "." + "c" * 32
        raw = f"job={token} /Users/owner/repo on laptop.local"
        self.assertIn("signed_token", scan_for_secrets(raw))
        redacted = redact_text(raw)
        self.assertEqual(scan_for_secrets(redacted), {})
        self.assertNotIn("owner", redacted)
        self.assertNotIn("laptop", redacted)
        self.assertNotIn(token, redacted)
        self.assertIn("~/repo", redacted)

    def test_archive_is_repeatable_and_preserves_existing_files_on_rejection(self):
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            src = root / ".staged-trajectories.jsonl"
            src.write_text('{"status":"saved"}\n')
            archive = root / "private.tar.gz"
            export_scrubbed_trajectories(transcript_path=src, out_archive=archive)
            snapshot = archive.read_bytes()
            export_scrubbed_trajectories(transcript_path=src, out_archive=archive)
            self.assertEqual(archive.read_bytes(), snapshot)
            with tarfile.open(archive, "r:gz") as tf:
                (member,) = tf.getmembers()
                self.assertEqual((member.uname, member.gname), ("", ""))
                self.assertEqual(tf.extractfile(member).read(), src.read_bytes())
            for key in ("../escape.jsonl", "/home/owner/session.jsonl", "laptop.local"):
                with self.assertRaises(ValueError):
                    export_scrubbed_trajectories(transcript_path=src, out_archive=archive, arcname=key)
                self.assertEqual(snapshot, archive.read_bytes())
            with self.assertRaises(ValueError):
                export_scrubbed_trajectories(transcript_path=src, out_archive=src)
            self.assertEqual(src.read_text(), '{"status":"saved"}\n')

    def test_collect_and_redact_env_secrets_and_patterns(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            env_path = Path(tmp) / ".env"
            env_path.write_text(
                "\n".join(
                    [
                        "# comment",
                        "SHORT_VAR=abc",
                        'DAYTONA_API_KEY="dtn_FAKE_DAYTONA_SECRET_VALUE_123456"',
                        "HF_TOKEN=hf_FAKEHUGGINGFACETOKENVALUE12345",
                        "CUSTOM_PASS=SuperSecretPassphrase987",
                        "REGULAR_NONKEY_SECRET=AlsoScrubMeCompletely123",
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            secrets = collect_env_secrets(env_path)
            self.assertIn("SuperSecretPassphrase987", secrets)
            self.assertIn("AlsoScrubMeCompletely123", secrets)
            self.assertNotIn("abc", secrets)

            sample = (
                "export DAYTONA=dtn_FAKE_DAYTONA_SECRET_VALUE_123456\n"
                "hf=hf_FAKEHUGGINGFACETOKENVALUE12345 wc=wc_FakeWhiteCircle_998877\n"
                "openai=sk-FakeOpenAIKey9876543210 google=AIzaSyFakeKey1234567890abcdef\n"
                "gh=ghp_FakeGitHubClassicToken123456 aws=AKIA1234567890ABCDEF\n"
                "ecr=123456789012.dkr.ecr.us-east-1.amazonaws.com arn:aws:iam::123456789012:role/r\n"
                "pass=SuperSecretPassphrase987 custom=AlsoScrubMeCompletely123\n"
                "user=alice.real@company.com safe=noor@plan.example cam=camille.laurent@redwoodops.example\n"
                "Authorization: Bearer super_secret_bearer_token_val_999\n"
            )
            cleaned = redact_text(sample, secrets)
            self.assertNotIn("dtn_FAKE_DAYTONA_SECRET_VALUE_123456", cleaned)
            self.assertNotIn("hf_FAKEHUGGINGFACETOKENVALUE12345", cleaned)
            self.assertNotIn("wc_FakeWhiteCircle_998877", cleaned)
            self.assertNotIn("sk-FakeOpenAIKey9876543210", cleaned)
            self.assertNotIn("AIzaSyFakeKey1234567890abcdef", cleaned)
            self.assertNotIn("ghp_FakeGitHubClassicToken123456", cleaned)
            self.assertNotIn("AKIA1234567890ABCDEF", cleaned)
            self.assertNotIn("123456789012", cleaned)
            self.assertNotIn("SuperSecretPassphrase987", cleaned)
            self.assertNotIn("AlsoScrubMeCompletely123", cleaned)
            self.assertNotIn("alice.real@company.com", cleaned)
            self.assertNotIn("super_secret_bearer_token_val_999", cleaned)
            self.assertNotIn("dkr.ecr.us-east-1.amazonaws.com", cleaned)
            self.assertIn("noor@plan.example", cleaned)
            self.assertIn("camille.laurent@redwoodops.example", cleaned)
            self.assertEqual(scan_for_secrets(cleaned, secrets), {})

    def test_export_and_verify_clean_archive_and_size_limit(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            tmp_p = Path(tmp)
            env_p = tmp_p / ".env"
            env_p.write_text("SECRET_TOKEN=tok_MustBeRedactedCompletely123\n", encoding="utf-8")
            tx_p = tmp_p / "transcript.jsonl"
            tx_p.write_text('{"step": 1, "cmd": "HF_TOKEN=tok_MustBeRedactedCompletely123"}\n', encoding="utf-8")
            out_tgz = tmp_p / "trajectories.tar.gz"

            rep = export_scrubbed_trajectories(transcript_path=tx_p, env_path=env_p, out_archive=out_tgz)
            self.assertTrue(out_tgz.is_file())
            self.assertEqual(rep["members"][0]["hits"], {})

            dirty_file = tmp_p / "dirty.jsonl"
            dirty_file.write_text('{"leak": "dtn_1234567890abcdef"}\n', encoding="utf-8")
            dirty_tgz = tmp_p / "dirty.tar.gz"
            with tarfile.open(dirty_tgz, "w:gz") as tf:
                tf.add(dirty_file, arcname="dirty.jsonl")
            with self.assertRaises(ValueError):
                verify_clean_archive(dirty_tgz)

            with self.assertRaises(ValueError):
                verify_clean_archive(out_tgz, max_bytes=10)


if __name__ == "__main__":
    unittest.main()
