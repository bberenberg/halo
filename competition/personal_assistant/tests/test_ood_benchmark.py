"""Unit tests for OOD paraphrase benchmark generation and blind LLM judge helpers."""

from __future__ import annotations

import json
import unittest

from competition.personal_assistant import generate_episodes
from competition.personal_assistant.eval_api_model import parse_dataset_files as parse_api_dataset_files
from competition.personal_assistant.eval_standalone import resolve_evaluation_episodes
from competition.personal_assistant.judge_ood import (
    AXES,
    format_anonymized_transcript,
    run_blind_judge,
    select_stratified_pairs,
)
from competition.personal_assistant.modal_eval import parse_dataset_files as parse_modal_dataset_files
from competition.personal_assistant.ood_benchmark import (
    extract_required_anchors,
    paraphrase_episode,
    split_composer_prompt,
    validate_paraphrase,
)


class OodBenchmarkAndJudgeTests(unittest.TestCase):
    def test_dataset_files_parser(self) -> None:
        self.assertEqual(parse_api_dataset_files(""), parse_modal_dataset_files(""))
        parsed = parse_modal_dataset_files("ood:ood-chat-404001.jsonl, ood:ood-composer-404001.jsonl")
        self.assertEqual(
            parsed,
            (("ood", "ood-chat-404001.jsonl"), ("ood", "ood-composer-404001.jsonl")),
        )
        with self.assertRaises(ValueError):
            parse_api_dataset_files("missing_colon.jsonl")

    def test_anchor_extraction_and_paraphrase_validation(self) -> None:
        eps = generate_episodes(404001, 40, split="fresh", surface="all")
        chat_ep = next(ep for ep in eps if ep["surface"] == "chat" and ep["bucket"] == "email-actions")
        comp_ep = next(ep for ep in eps if ep["surface"] == "mail-composer")

        anchors = extract_required_anchors(chat_ep)
        self.assertIsInstance(anchors["literals"], list)
        self.assertEqual(validate_paraphrase(chat_ep, chat_ep["prompt"]), [])
        self.assertIn("empty_rewrite", validate_paraphrase(chat_ep, ""))

        parts = split_composer_prompt(comp_ep["prompt"])
        self.assertIsNotNone(parts)
        headers, body, instr = parts
        bad_headers = f"<email>\nFrom: someone@else.example\n\n{body}\n</email>\n\n{instr}"
        self.assertIn("modified_email_headers", validate_paraphrase(comp_ep, bad_headers))
        self.assertEqual(
            validate_paraphrase(comp_ep, f"<email>\n{headers}\n\n{body}\n</email>\n\nCould you check my schedule and reply?"),
            [],
        )

    def test_paraphrase_episode_retries_when_anchor_dropped(self) -> None:
        ep = {
            "id": "ep-anchor-1",
            "surface": "chat",
            "bucket": "calendar-reads",
            "edge_case": "calendar_filter",
            "prompt": "Check calendar on 2026-07-26 for 'Prism Gateway' at 14:00.",
            "world": {"owner": {}, "contacts": [], "calendar_events": [], "notes": [], "emails": []},
            "answer": {},
        }
        for first_reply in ("", json.dumps({"rewritten_prompt": "Any calendar meetings for 'Prism Gateway' at 14:00?"})):
            calls = 0

            def fake_client(payload: dict, _first=first_reply) -> dict:
                nonlocal calls
                calls += 1
                for m in payload["messages"]:
                    if m["role"] == "assistant":
                        self.assertTrue(bool(str(m["content"]).strip()))
                if calls == 1:
                    text = _first
                else:
                    text = json.dumps({"rewritten_prompt": "Hey, can you check 2026-07-26 for 'Prism Gateway' around 14:00?"})
                return {"choices": [{"message": {"content": text}}], "usage": {"prompt_tokens": 50, "completion_tokens": 20}}

            out_ep, _u, status = paraphrase_episode(
                ep,
                persona_idx=0,
                base_url="http://mock",
                api_key="k",
                model_id="m",
                client_fn=fake_client,
            )
            self.assertEqual(calls, 2)
            self.assertEqual(status, "paraphrased")
            self.assertIn("2026-07-26", out_ep["prompt"])

    def test_blind_judge_unblinds_randomization(self) -> None:
        rows_a = {}
        rows_b = {}
        for i in range(6):
            key = ("ood", f"ep-{i}")
            bucket = "chat-b" if i % 2 == 0 else "composer-b"
            rows_a[key] = {
                "id": f"ep-{i}",
                "split_tag": "ood",
                "bucket": bucket,
                "edge_case": "case",
                "surface": "chat",
                "messages": [
                    {"role": "user", "content": f"Prompt {i}"},
                    {"role": "assistant", "content": "WEAK_MODEL_REPLY"},
                ],
            }
            rows_b[key] = {
                "id": f"ep-{i}",
                "split_tag": "ood",
                "bucket": bucket,
                "edge_case": "case",
                "surface": "chat",
                "messages": [
                    {"role": "user", "content": f"Prompt {i}"},
                    {"role": "assistant", "content": "STRONG_MODEL_REPLY"},
                ],
            }
        pairs = select_stratified_pairs(rows_a, rows_b, max_pairs=4)
        self.assertEqual(len(pairs), 4)
        self.assertIn("[ASSISTANT REPLY]", format_anonymized_transcript(rows_b[("ood", "ep-0")]))

        def fake_judge(payload: dict) -> dict:
            user_txt = payload["messages"][1]["content"]
            resp1_txt, resp2_txt = user_txt.split("=== RESPONSE 2 ===")
            strong_in_1 = "STRONG_MODEL_REPLY" in resp1_txt
            s1 = {ax: (5 if strong_in_1 else 2) for ax in AXES}
            s2 = {ax: (2 if strong_in_1 else 5) for ax in AXES}
            out = {"response_1": s1, "response_2": s2, "winner": "1" if strong_in_1 else "2", "reason": "Stronger reply."}
            return {"choices": [{"message": {"content": json.dumps(out)}}], "usage": {"prompt_tokens": 100, "completion_tokens": 40}}

        report = run_blind_judge(
            pairs,
            label_a="base",
            label_b="grpo",
            base_url="http://mock",
            api_key="k",
            model_id="mistral-large-4",
            concurrency=2,
            client_fn=fake_judge,
        )
        self.assertEqual(report["evaluated_pairs"], 4)
        self.assertEqual(report["wins"], {"A": 0, "B": 4, "tie": 0})
        self.assertEqual(report["b_win_rate"], 1.0)
        self.assertEqual(report["mean_axes_b"]["task_completion"], 5.0)
        self.assertEqual(report["mean_axes_a"]["task_completion"], 2.0)


    def test_standalone_resolver_and_no_modal_import(self) -> None:
        from pathlib import Path

        src = (Path(__file__).resolve().parents[1] / "eval_standalone.py").read_text(encoding="utf-8")
        self.assertNotIn("import modal", src)
        eps = resolve_evaluation_episodes(seed=202601, count=12, split="eval", surface="all")
        self.assertEqual(len(eps), 12)
        self.assertTrue(all(ep["_split_tag"] == "eval-202601" for ep in eps))


if __name__ == "__main__":
    unittest.main()
