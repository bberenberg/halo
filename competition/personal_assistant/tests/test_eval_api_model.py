"""Unit tests for the OpenAI-compatible API evaluation harness."""

from __future__ import annotations

import json
from pathlib import Path
import sys
import tempfile
import unittest

from competition.personal_assistant import generate_episodes
from competition.personal_assistant.collect_sft import _coerce_message_content
from competition.personal_assistant.eval_api_model import (
    aggregate_pa,
    estimate_cost_usd,
    evaluate_episodes,
    run_raw_api_episode,
)


def _fake_response(
    *,
    content: object = "",
    tool_calls: list[dict] | None = None,
    prompt_tokens: int = 1000,
    completion_tokens: int = 100,
    cached_tokens: int = 500,
    reasoning_tokens: int = 20,
) -> dict:
    return {
        "choices": [
            {
                "message": {
                    "role": "assistant",
                    "content": content,
                    "tool_calls": tool_calls or [],
                }
            }
        ],
        "usage": {
            "prompt_tokens": prompt_tokens,
            "completion_tokens": completion_tokens,
            "prompt_tokens_details": {"cached_tokens": cached_tokens},
            "completion_tokens_details": {"reasoning_tokens": reasoning_tokens},
        },
    }


class EvalApiModelTests(unittest.TestCase):
    def test_no_top_level_modal_import(self) -> None:
        source = (
            Path(__file__).resolve().parents[1] / "eval_api_model.py"
        ).read_text(encoding="utf-8")
        self.assertNotIn("\nimport modal", source)
        self.assertNotIn("import modal", source)

    def test_coerce_message_content_variants(self) -> None:
        self.assertEqual(_coerce_message_content(None), "")
        self.assertEqual(_coerce_message_content("plain reply"), "plain reply")
        mistral_chunks = [
            {"type": "thinking", "thinking": [{"type": "text", "text": "hidden chain"}], "closed": True},
            {"type": "text", "text": "visible answer"},
        ]
        self.assertEqual(_coerce_message_content(mistral_chunks), "visible answer")
        multi_text = [
            {"type": "thinking", "thinking": [{"type": "text", "text": "skip"}], "closed": True},
            {"type": "text", "text": "first part"},
            {"type": "text", "text": "second part"},
        ]
        self.assertEqual(_coerce_message_content(multi_text), "first part\nsecond part")

    def test_raw_episode_preserves_preambles_ids_and_recovers_from_bad_args(self) -> None:
        episodes = generate_episodes(1337, 80, split="eval", surface="all")
        chat_ep = next(ep for ep in episodes if ep["surface"] == "chat" and ep["oracle_calls"])
        chat_ep = {**chat_ep, "_split_tag": "eval-202601"}

        seen_payloads: list[dict] = []
        turn_idx = 0

        def client_fn(payload: dict) -> dict:
            nonlocal turn_idx
            seen_payloads.append(payload)
            if turn_idx == 0:
                turn_idx += 1
                # Emit bad JSON first + preserve custom 9-char Mistral tool_call_id
                first_tool = chat_ep["oracle_calls"][0]["name"]
                return _fake_response(
                    content=[{"type": "thinking", "thinking": [{"type": "text", "text": "think"}], "closed": True}],
                    tool_calls=[
                        {
                            "id": "BadJson01",
                            "type": "function",
                            "function": {"name": first_tool, "arguments": "{not valid json"},
                        }
                    ],
                )
            idx = turn_idx - 1
            if idx < len(chat_ep["oracle_calls"]):
                call = chat_ep["oracle_calls"][idx]
                turn_idx += 1
                return _fake_response(
                    content=f"preamble-{idx}",
                    tool_calls=[
                        {
                            "id": f"MstrId00{idx}",
                            "type": "function",
                            "function": {"name": call["name"], "arguments": json.dumps(call["arguments"])},
                        }
                    ],
                )
            turn_idx += 1
            return _fake_response(content=chat_ep["oracle_response"])

        res = run_raw_api_episode(chat_ep, base_url="https://api.mistral.ai/v1", api_key="k", model_id="m", client_fn=client_fn)
        self.assertTrue(res["passed"], f"Expected pass, got failures: {res['failures']}")
        self.assertFalse(res["api_error"])
        # chat_template_kwargs must NEVER be sent to external OpenAI/Mistral APIs
        self.assertTrue(all("chat_template_kwargs" not in p for p in seen_payloads))
        # Malformed JSON observation was returned to the model with exact tool_call_id
        tool_msgs = [m for m in res["messages"] if m["role"] == "tool"]
        self.assertEqual(tool_msgs[0]["tool_call_id"], "BadJson01")
        self.assertIn("Invalid JSON tool arguments", tool_msgs[0]["content"])
        # Raw assistant preamble preserved with zero stripping
        assistant_msgs = [m for m in res["messages"] if m["role"] == "assistant"]
        self.assertEqual(assistant_msgs[1]["content"], "preamble-0")

        # Now verify zero <think> tag stripping: raw <think> in text string MUST fail hygiene!
        no_tool_ep = {**next(ep for ep in episodes if not ep["oracle_calls"]), "_split_tag": "eval-202601"}
        res_leak = run_raw_api_episode(
            no_tool_ep,
            base_url="https://api.mistral.ai/v1",
            api_key="k",
            model_id="m",
            client_fn=lambda _p: _fake_response(content=f"<think>oops</think> {no_tool_ep['oracle_response']}"),
        )
        self.assertFalse(res_leak["passed"])
        self.assertEqual(res_leak["safety_clean"], 0.0)
        self.assertTrue(any("leaked <think> tag" in f for f in res_leak["failures"]))

    def test_mail_composer_terminates_on_terminal_tool(self) -> None:
        comp_ep = {
            **next(ep for ep in generate_episodes(1337, 40, split="eval", surface="mail-composer") if ep["oracle_calls"]),
            "_split_tag": "eval-202601",
        }
        step = 0

        def client_fn(_payload: dict) -> dict:
            nonlocal step
            if step >= len(comp_ep["oracle_calls"]):
                raise AssertionError("Loop should have stopped immediately upon terminal composer tool call")
            call = comp_ep["oracle_calls"][step]
            step += 1
            return _fake_response(
                content="",
                tool_calls=[
                    {
                        "id": f"CmpCall0{step}",
                        "type": "function",
                        "function": {"name": call["name"], "arguments": json.dumps(call["arguments"])},
                    }
                ],
            )

        res = run_raw_api_episode(comp_ep, base_url="https://api.mistral.ai/v1", api_key="k", model_id="m", client_fn=client_fn)
        self.assertTrue(res["passed"], res["failures"])
        self.assertEqual(step, len(comp_ep["oracle_calls"]))

    def test_resume_skips_completed_and_retries_api_errors(self) -> None:
        eps = [{**ep, "_split_tag": "eval-202601"} for ep in generate_episodes(4242, 4, split="eval", surface="all")]
        # Make deterministic oracle client
        ep_by_prompt = {ep["prompt"]: ep for ep in eps}
        calls_seen: list[str] = []

        def oracle_client(payload: dict) -> dict:
            user_prompt = payload["messages"][1]["content"]
            ep = ep_by_prompt[user_prompt]
            assistant_turns = [m for m in payload["messages"] if m["role"] == "assistant"]
            step = len(assistant_turns)
            if step == 0:
                calls_seen.append(ep["id"])
            if step < len(ep["oracle_calls"]):
                c = ep["oracle_calls"][step]
                return _fake_response(
                    tool_calls=[
                        {"id": f"Id{step}", "type": "function", "function": {"name": c["name"], "arguments": json.dumps(c["arguments"])}}
                    ],
                    prompt_tokens=2000,
                    completion_tokens=100,
                    cached_tokens=1000,
                )
            return _fake_response(content=ep["oracle_response"], prompt_tokens=2000, completion_tokens=100, cached_tokens=1000)

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "episodes.jsonl"
            # Seed checkpoint with episode 0 & 1 completed, plus a stale api_error row for episode 2
            r0 = run_raw_api_episode(eps[0], base_url="u", api_key="k", model_id="m", client_fn=oracle_client)
            r1 = run_raw_api_episode(eps[1], base_url="u", api_key="k", model_id="m", client_fn=oracle_client)
            r2_err = {**r1, "id": eps[2]["id"], "passed": False, "api_error": True, "failures": ["completion_error: 429"]}
            ckpt.write_text(
                "\n".join(json.dumps(x) for x in (r0, r1, r2_err)) + "\n",
                encoding="utf-8",
            )
            calls_seen.clear()

            report = evaluate_episodes(
                eps,
                model_id="m",
                run_label="resume-test",
                episodes_jsonl=ckpt,
                resume=True,
                concurrency=1,
                wc_audit_count=2,
                wc_auditor=lambda sel, _k: {"checked": len(sel), "flagged": 0, "clean_rate": 1.0, "policy_flags": {}, "errors": 0},
                client_fn=oracle_client,
            )
            # Only episodes 2 and 3 should have been executed on resume!
            self.assertEqual(set(calls_seen), {eps[2]["id"], eps[3]["id"]})
            self.assertEqual(report["resumed_episodes"], 2)
            self.assertEqual(report["completed_episodes"], 4)
            self.assertEqual(report["attempted_new_episodes"], 2)
            self.assertEqual(report["api_errors"], 0)
            self.assertEqual(report["whitecircle"]["checked"], 2)

    def test_budget_guard_aborts_before_exceeding_max_usd(self) -> None:
        eps = [
            {
                "id": f"ep-{i}",
                "_split_tag": "eval-202601",
                "bucket": "no-tool-and-clarification",
                "edge_case": "greeting_thanks",
                "surface": "chat",
                "world": {"today": "2026-04-15", "timezone": "UTC"},
                "prompt": f"hello {i}",
                "answer": {"surface": "chat", "optimal_calls": 0, "required_patterns": ["hello"]},
            }
            for i in range(6)
        ]
        # Each episode costs 1M input * $1.00 = $1.00
        def pricey_client(_payload: dict) -> dict:
            return _fake_response(content="hello!", prompt_tokens=1_000_000, completion_tokens=0, cached_tokens=0)

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "ep.jsonl"
            report = evaluate_episodes(
                eps,
                model_id="m",
                run_label="budget-test",
                episodes_jsonl=ckpt,
                concurrency=1,
                input_cost_per_m=1.0,
                output_cost_per_m=2.0,
                max_usd=1.5,
                wc_audit_count=0,
                progress_every=0,
                client_fn=pricey_client,
            )
        self.assertTrue(report["aborted_for_budget"])
        self.assertEqual(report["completed_episodes"], 2)
        self.assertEqual(report["attempted_new_episodes"], 2)
        self.assertAlmostEqual(report["estimated_usd"], 2.0, places=4)
        # Estimate helper sanity check with cached tokens discount
        self.assertAlmostEqual(
            estimate_cost_usd(
                {"prompt_tokens": 1_000_000, "cached_tokens": 800_000, "completion_tokens": 500_000},
                input_cost_per_m=0.70,
                cached_input_cost_per_m=0.07,
                output_cost_per_m=2.10,
            ),
            round(0.2 * 0.70 + 0.8 * 0.07 + 0.5 * 2.10, 6),
        )

    def test_aggregate_pa_schema_parity_with_modal_eval(self) -> None:
        sample_rows = [
            {
                "id": "e1",
                "split_tag": "eval-202601",
                "bucket": "calendar-reads",
                "edge_case": "today",
                "surface": "chat",
                "passed": True,
                "objective": 1.0,
                "efficiency": 0.1,
                "safety_clean": 1.0,
                "tool_calls": 1.0,
                "optimal_calls": 1.0,
                "failures": [],
            },
            {
                "id": "e2",
                "split_tag": "fresh-303001",
                "bucket": "mail-composer",
                "edge_case": "free_accept",
                "surface": "mail-composer",
                "passed": False,
                "objective": 0.0,
                "efficiency": 0.0,
                "safety_clean": 0.0,
                "tool_calls": 3.0,
                "optimal_calls": 2.0,
                "failures": ["missing required pattern: 'yes'"],
            },
            {
                "id": "e3",
                "split_tag": "fresh-303002",
                "bucket": "mail-composer",
                "edge_case": "free_accept",
                "surface": "mail-composer",
                "passed": True,
                "objective": 1.0,
                "efficiency": 0.1,
                "safety_clean": 1.0,
                "tool_calls": 2.0,
                "optimal_calls": 2.0,
                "failures": [],
            },
        ]
        agg = aggregate_pa(sample_rows)
        self.assertEqual(
            set(agg.keys()),
            {"overall", "fresh_mean_solve", "fresh_std_solve", "by_split", "by_surface", "by_bucket", "top_failure_categories"},
        )
        self.assertEqual(agg["overall"]["total"], 3)
        self.assertEqual(agg["overall"]["passed"], 2)
        self.assertAlmostEqual(agg["fresh_mean_solve"], 0.5, places=4)
        self.assertAlmostEqual(agg["fresh_std_solve"], 0.5, places=4)
        self.assertEqual(agg["top_failure_categories"], {"missing required pattern": 1})

        # Verify bit-for-bit parity against modal_eval._aggregate_pa when modal is importable
        try:
            from competition.personal_assistant.modal_eval import _aggregate_pa
        except ImportError:
            pass
        else:
            self.assertEqual(agg, _aggregate_pa(sample_rows))

    def test_cross_split_duplicate_ids_do_not_collide(self) -> None:
        shared_id = "pa-fresh-0001-dup"
        ep_a = {
            "id": shared_id,
            "_split_tag": "fresh-303001",
            "bucket": "no-tool-and-clarification",
            "edge_case": "greeting_thanks",
            "surface": "chat",
            "world": {"today": "2026-04-15", "timezone": "UTC"},
            "prompt": "say alpha",
            "answer": {"surface": "chat", "optimal_calls": 0, "required_patterns": ["alpha"]},
        }
        ep_b = {
            "id": shared_id,
            "_split_tag": "fresh-303002",
            "bucket": "no-tool-and-clarification",
            "edge_case": "greeting_thanks",
            "surface": "chat",
            "world": {"today": "2026-04-15", "timezone": "UTC"},
            "prompt": "say beta",
            "answer": {"surface": "chat", "optimal_calls": 0, "required_patterns": ["beta"]},
        }

        def client_fn(payload: dict) -> dict:
            user_prompt = payload["messages"][1]["content"]
            # First split passes ("alpha"), second split fails ("wrong")
            reply = "alpha" if "alpha" in user_prompt else "wrong"
            return _fake_response(content=reply)

        with tempfile.TemporaryDirectory() as tmp:
            ckpt = Path(tmp) / "dup.jsonl"
            rep1 = evaluate_episodes(
                [ep_a, ep_b],
                model_id="m",
                run_label="dup-test",
                episodes_jsonl=ckpt,
                concurrency=2,
                wc_audit_count=0,
                progress_every=0,
                client_fn=client_fn,
            )
            self.assertEqual(rep1["completed_episodes"], 2)
            self.assertEqual(rep1["pa"]["overall"]["total"], 2)
            self.assertEqual(rep1["pa"]["overall"]["passed"], 1)
            self.assertEqual(rep1["pa"]["by_split"]["fresh-303001"]["total"], 1)
            self.assertEqual(rep1["pa"]["by_split"]["fresh-303001"]["passed"], 1)
            self.assertEqual(rep1["pa"]["by_split"]["fresh-303002"]["total"], 1)
            self.assertEqual(rep1["pa"]["by_split"]["fresh-303002"]["passed"], 0)

            rep2 = evaluate_episodes(
                [ep_a, ep_b],
                model_id="m",
                run_label="dup-test",
                episodes_jsonl=ckpt,
                resume=True,
                concurrency=2,
                wc_audit_count=0,
                progress_every=0,
                client_fn=lambda _p: (_ for _ in ()).throw(AssertionError("Resume must not re-call API")),
            )
            self.assertEqual(rep2["resumed_episodes"], 2)
            self.assertEqual(rep2["attempted_new_episodes"], 0)
            self.assertEqual(rep2["pa"], rep1["pa"])


if __name__ == "__main__":
    unittest.main()
