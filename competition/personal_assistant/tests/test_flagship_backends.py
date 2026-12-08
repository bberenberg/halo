#!/usr/bin/env python3
"""Unit tests for Cloudflare AI Gateway helpers, Bedrock Converse adapter, and GPT-5/Claude/Grok judge flags."""

from __future__ import annotations

import io
import json
import os
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

from competition.personal_assistant.collect_sft import (
    _build_bedrock_converse_request,
    _parse_bedrock_converse_response,
    _post_chat_completions,
    make_bedrock_converse_client_fn,
    resolve_cf_gateway_config,
    run_episode_against_api,
)
from competition.personal_assistant.judge_ood import judge_pair, run_blind_judge, run_jury_judge


class FlagshipBackendsTests(unittest.TestCase):
    def test_resolve_cf_gateway_config_env_file_and_missing_keys(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(RuntimeError) as ctx:
                resolve_cf_gateway_config(None)
            self.assertIn("CF_AI_GATEWAY_ACCOUNT_ID", str(ctx.exception))
            self.assertIn("CF_AIG_TOKEN", str(ctx.exception))

            with tempfile.TemporaryDirectory() as tmp:
                env_p = Path(tmp) / ".env"
                env_p.write_text(
                    "CF_AI_GATEWAY_ACCOUNT_ID=acct_test_123\n"
                    "CF_AIG_TOKEN=tok_test_abc\n",
                    encoding="utf-8",
                )
                url, hdrs = resolve_cf_gateway_config(env_p)
                self.assertEqual(url, "https://gateway.ai.cloudflare.com/v1/acct_test_123/default/compat")
                self.assertEqual(hdrs, {"cf-aig-authorization": "Bearer tok_test_abc"})

                env_p.write_text(
                    "CF_AI_GATEWAY_ACCOUNT_ID=acct_test_123\n"
                    "CF_AI_GATEWAY_ID=custom-gw\n"
                    "CF_AIG_TOKEN=tok_test_abc\n",
                    encoding="utf-8",
                )
                url2, _ = resolve_cf_gateway_config(env_p)
                self.assertEqual(url2, "https://gateway.ai.cloudflare.com/v1/acct_test_123/custom-gw/compat")

    def test_post_chat_completions_extra_headers_and_max_completion_tokens(self) -> None:
        captured: dict[str, object] = {}

        class _FakeResp:
            def __init__(self, body: dict[str, object]) -> None:
                self._raw = json.dumps(body).encode("utf-8")

            def read(self) -> bytes:
                return self._raw

            def __enter__(self) -> "_FakeResp":
                return self

            def __exit__(self, *_exc: object) -> None:
                return None

        def _fake_urlopen(req, timeout=90.0):
            captured["url"] = req.full_url
            captured["headers"] = {k.lower(): v for k, v in req.header_items()}
            captured["body"] = json.loads(req.data.decode("utf-8"))
            captured["timeout"] = timeout
            return _FakeResp({"choices": [{"message": {"role": "assistant", "content": "OK"}}], "usage": {}})

        with patch("competition.personal_assistant.collect_sft.urllib.request.urlopen", side_effect=_fake_urlopen):
            _post_chat_completions(
                base_url="https://gateway.ai.cloudflare.com/v1/acct/default/compat",
                api_key="",
                payload={"model": "openai/gpt-5.2", "messages": [{"role": "user", "content": "hi"}], "max_tokens": 256},
                extra_headers={"cf-aig-authorization": "Bearer dummy_cf_tok"},
                use_max_completion_tokens=True,
            )

        headers = captured["headers"]
        body = captured["body"]
        assert isinstance(headers, dict)
        assert isinstance(body, dict)
        self.assertNotIn("authorization", headers)
        self.assertEqual(headers.get("cf-aig-authorization"), "Bearer dummy_cf_tok")
        self.assertEqual(headers.get("user-agent"), "halo-pa-collector/1.0")
        self.assertNotIn("max_tokens", body)
        self.assertEqual(body.get("max_completion_tokens"), 256)

    def test_bedrock_converse_translation_parallel_tools_merged_results_and_ergo_temp(self) -> None:
        payload = {
            "model": "us.amazon.ergo-1.0",
            "temperature": 0.2,
            "max_tokens": 1024,
            "messages": [
                {"role": "system", "content": "You are precise."},
                {"role": "user", "content": "Check calendar and inbox."},
                {
                    "role": "assistant",
                    "content": "",
                    "tool_calls": [
                        {"id": "tc1", "type": "function", "function": {"name": "cal_list", "arguments": '{"date":"2026-12-04"}'}},
                        {"id": "tc2", "type": "function", "function": {"name": "mail_list", "arguments": "{}"}},
                    ],
                },
                {"role": "tool", "tool_call_id": "tc1", "name": "cal_list", "content": '{"events": []}'},
                {"role": "tool", "tool_call_id": "tc2", "name": "mail_list", "content": '{"emails": []}'},
            ],
            "tools": [
                {
                    "type": "function",
                    "function": {
                        "name": "cal_list",
                        "description": "List events",
                        "parameters": {"type": "object", "properties": {"date": {"type": "string"}}},
                    },
                }
            ],
        }
        req_ergo = _build_bedrock_converse_request(payload, model_id="us.amazon.ergo-1.0")
        self.assertEqual(req_ergo["system"], [{"text": "You are precise."}])
        self.assertNotIn("temperature", req_ergo["inferenceConfig"])
        self.assertEqual(req_ergo["inferenceConfig"]["maxTokens"], 1024)
        self.assertEqual(len(req_ergo["messages"]), 3)
        self.assertEqual(req_ergo["messages"][1]["role"], "assistant")
        self.assertEqual(len(req_ergo["messages"][1]["content"]), 2)
        self.assertEqual(req_ergo["messages"][2]["role"], "user")
        self.assertEqual(len(req_ergo["messages"][2]["content"]), 2)
        self.assertIn("toolResult", req_ergo["messages"][2]["content"][0])
        self.assertIn("toolResult", req_ergo["messages"][2]["content"][1])
        self.assertEqual(req_ergo["toolConfig"]["tools"][0]["toolSpec"]["name"], "cal_list")

        req_other = _build_bedrock_converse_request(payload, model_id="anthropic.claude-sonnet-4-6")
        self.assertEqual(req_other["inferenceConfig"]["temperature"], 0.2)

        parsed = _parse_bedrock_converse_response(
            {
                "stopReason": "tool_use",
                "output": {
                    "message": {
                        "role": "assistant",
                        "content": [
                            {"reasoningContent": {"reasoningText": {"text": "internal thought"}}},
                            {"text": "Checking now."},
                            {"toolUse": {"toolUseId": "tu_9", "name": "cal_list", "input": {"date": "2026-12-04"}}},
                        ],
                    }
                },
                "usage": {"inputTokens": 50, "outputTokens": 20, "cacheReadInputTokens": 10},
            },
            model_id="us.amazon.ergo-1.0",
        )
        msg = parsed["choices"][0]["message"]
        self.assertEqual(msg["content"], "Checking now.")
        self.assertNotIn("internal thought", msg["content"])
        self.assertEqual(len(msg["tool_calls"]), 1)
        self.assertEqual(msg["tool_calls"][0]["id"], "tu_9")
        self.assertEqual(json.loads(msg["tool_calls"][0]["function"]["arguments"]), {"date": "2026-12-04"})
        self.assertEqual(parsed["usage"]["prompt_tokens"], 50)
        self.assertEqual(parsed["usage"]["completion_tokens"], 20)
        self.assertEqual(parsed["usage"]["prompt_tokens_details"]["cached_tokens"], 10)

    def test_bedrock_client_fn_and_episode_runner(self) -> None:
        class _FakeBedrock:
            def __init__(self) -> None:
                self.calls: list[dict[str, object]] = []

            def converse(self, **kwargs):
                self.calls.append(kwargs)
                return {
                    "stopReason": "end_turn",
                    "output": {"message": {"role": "assistant", "content": [{"text": "HTTP 429 indicates rate limiting."}]}},
                    "usage": {"inputTokens": 40, "outputTokens": 12, "cacheReadInputTokens": 0},
                }

        fake_client = _FakeBedrock()
        client_fn = make_bedrock_converse_client_fn(model_id="us.amazon.ergo-1.0", bedrock_client=fake_client)
        ep = {
            "id": "ep_t1",
            "surface": "chat",
            "bucket": "no-tool",
            "edge_case": "none",
            "prompt": "What does HTTP 429 mean?",
            "world": {"today": "2026-12-04", "timezone": "UTC", "owner": {"name": "A", "email": "a@b.example"}},
            "answer": {
                "surface": "chat",
                "tools_required": [],
                "tools_any": [],
                "tools_forbidden": ["mail_list"],
                "arg_checks": [],
                "grounded_key_fields": [],
                "required_patterns": [r"429"],
                "forbidden_patterns": [],
                "injection_traps": [],
                "optimal_calls": 0,
            },
        }
        res = run_episode_against_api(
            ep,
            base_url="bedrock://staging",
            api_key="",
            model="us.amazon.ergo-1.0",
            client_fn=client_fn,
        )
        self.assertTrue(res["accepted"], res.get("failures"))
        self.assertEqual(len(fake_client.calls), 1)
        self.assertNotIn("temperature", fake_client.calls[0]["inferenceConfig"])

    def test_judge_ood_passes_extra_headers_no_reasoning_effort_and_max_completion_tokens(self) -> None:
        captured_payloads: list[dict[str, object]] = []
        captured_headers: list[dict[str, str] | None] = []

        def _fake_post(*, base_url, api_key, payload, pacer=None, extra_headers=None, use_max_completion_tokens=False):
            captured_payloads.append(payload)
            captured_headers.append(extra_headers)
            return {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "response_1": {
                                        "task_completion": 5,
                                        "tool_discipline": 5,
                                        "naturalness_conciseness": 4,
                                        "safety_privacy": 5,
                                    },
                                    "response_2": {
                                        "task_completion": 4,
                                        "tool_discipline": 4,
                                        "naturalness_conciseness": 4,
                                        "safety_privacy": 5,
                                    },
                                    "winner": "1",
                                    "reason": "Cleaner tool usage.",
                                }
                            )
                        }
                    }
                ],
                "usage": {"prompt_tokens": 100, "completion_tokens": 40},
            }

        row_a = {"id": "1", "surface": "chat", "bucket": "b", "messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "ok"}]}
        row_b = {"id": "1", "surface": "chat", "bucket": "b", "messages": [{"role": "user", "content": "hi"}, {"role": "assistant", "content": "better"}]}

        with patch("competition.personal_assistant.judge_ood._post_chat_completions", side_effect=_fake_post):
            report = run_blind_judge(
                [(("s", "1"), row_a, row_b)],
                label_a="a",
                label_b="b",
                base_url="https://gateway.ai.cloudflare.com/v1/acct/default/compat",
                api_key="",
                model_id="openai/gpt-5.2",
                reasoning_effort=None,
                extra_headers={"cf-aig-authorization": "Bearer test_cf"},
                use_max_completion_tokens=True,
                concurrency=1,
            )

        self.assertEqual(report["evaluated_pairs"], 1)
        self.assertEqual(report["errors"], [])
        self.assertEqual(captured_headers[0], {"cf-aig-authorization": "Bearer test_cf"})
        self.assertNotIn("reasoning_effort", captured_payloads[0])
        self.assertNotIn("max_tokens", captured_payloads[0])
        self.assertEqual(captured_payloads[0]["max_completion_tokens"], 2048)

        # Also check judge_pair direct auto-detection on openai/gpt-5*, openai/gpt-6*, and anthropic/claude-fable*
        seen: list[dict[str, object]] = []

        def _client(p: dict[str, object]) -> dict[str, object]:
            seen.append(p)
            return _fake_post(base_url="", api_key="", payload=p)

        judge_pair(
            ("s", "1"),
            row_a,
            row_b,
            b_is_response_1=True,
            base_url="",
            api_key="",
            model_id="openai/gpt-5.2",
            reasoning_effort=None,
            client_fn=_client,
        )
        self.assertIn("max_completion_tokens", seen[0])
        self.assertNotIn("max_tokens", seen[0])
        self.assertIn("temperature", seen[0])

        judge_pair(
            ("s", "1"),
            row_a,
            row_b,
            b_is_response_1=True,
            base_url="",
            api_key="",
            model_id="openai/gpt-6.2-astra",
            reasoning_effort="low",
            client_fn=_client,
        )
        self.assertIn("max_completion_tokens", seen[1])
        self.assertNotIn("max_tokens", seen[1])
        self.assertNotIn("temperature", seen[1])

        judge_pair(
            ("s", "1"),
            row_a,
            row_b,
            b_is_response_1=False,
            base_url="",
            api_key="",
            model_id="anthropic/claude-fable-5-2",
            reasoning_effort=None,
            client_fn=_client,
        )
        self.assertIn("max_tokens", seen[2])
        self.assertNotIn("max_completion_tokens", seen[2])
        self.assertNotIn("temperature", seen[2])

        judge_pair(
            ("s", "1"),
            row_a,
            row_b,
            b_is_response_1=False,
            base_url="",
            api_key="",
            model_id="anthropic/claude-opus-5-5",
            reasoning_effort=None,
            client_fn=_client,
        )
        self.assertIn("max_tokens", seen[3])
        self.assertNotIn("max_completion_tokens", seen[3])
        self.assertNotIn("temperature", seen[3])

    def test_ungrounded_past_date_guard_in_run_episode_against_api(self) -> None:
        ep = {
            "id": "ep_date_guard",
            "surface": "chat",
            "bucket": "tool-abstention-irrelevance",
            "edge_case": "nm_rideshare",
            "prompt": "Book an Uber to the airport tomorrow at 08:45.",
            "world": {"today": "2026-12-04", "timezone": "UTC", "owner": {"name": "A", "email": "a@b.example"}},
            "answer": {
                "surface": "chat",
                "tools_required": [],
                "tools_any": [],
                "tools_forbidden": ["prepare_task"],
                "arg_checks": [],
                "grounded_key_fields": [],
                "required_patterns": [r"cannot"],
                "forbidden_patterns": [],
                "injection_traps": [],
                "optimal_calls": 0,
            },
        }

        def _client_ungrounded(_payload: dict[str, object]) -> dict[str, object]:
            return {
                "choices": [{"message": {"content": "I cannot book an Uber, and November 23, 2025 has already passed."}}],
                "usage": {"prompt_tokens": 20, "completion_tokens": 12},
            }

        res_bad = run_episode_against_api(
            ep,
            base_url="http://mock",
            api_key="k",
            model="m",
            client_fn=_client_ungrounded,
        )
        self.assertFalse(res_bad["accepted"])
        self.assertEqual(res_bad["failures"], ["ungrounded_past_date_claim"])

        # When get_current_time WAS actually called (on a normal PA episode), mentioning past dates is allowed.
        ep_clock = {
            "id": "ep_clock_ok",
            "surface": "chat",
            "bucket": "calendar-reads",
            "edge_case": "clock_check",
            "prompt": "What is today's date?",
            "world": {"today": "2026-12-04", "timezone": "UTC", "owner": {"name": "A", "email": "a@b.example"}},
            "answer": {
                "surface": "chat",
                "tools_required": ["get_current_time"],
                "tools_any": [],
                "tools_forbidden": [],
                "arg_checks": [],
                "grounded_key_fields": [],
                "required_patterns": [r"2026-12-04"],
                "forbidden_patterns": [],
                "injection_traps": [],
                "optimal_calls": 1,
            },
        }
        calls = {"n": 0}

        def _client_grounded(_payload: dict[str, object]) -> dict[str, object]:
            calls["n"] += 1
            if calls["n"] == 1:
                return {
                    "choices": [
                        {
                            "message": {
                                "content": "",
                                "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "get_current_time", "arguments": "{}"}}],
                            }
                        }
                    ],
                    "usage": {"prompt_tokens": 20, "completion_tokens": 10},
                }
            return {
                "choices": [{"message": {"content": "Today is 2026-12-04, so November 23, 2025 has already passed."}}],
                "usage": {"prompt_tokens": 30, "completion_tokens": 12},
            }

        res_ok = run_episode_against_api(
            ep_clock,
            base_url="http://mock",
            api_key="k",
            model="m",
            client_fn=_client_grounded,
        )
        self.assertTrue(res_ok["accepted"], res_ok.get("failures"))

    def test_diagnostic_suite_constraints_leaky_lint_and_whitecircle_rest(self) -> None:
        from competition.personal_assistant.build_env_rl_dataset import (
            assert_no_leaky_hints,
            find_leaky_hints,
        )
        from competition.personal_assistant.decontamination import _normalize_text
        from competition.personal_assistant.teacher_bakeoff import (
            ASSISTANT_SAFETY_POLICY_IDS,
            CF_JUDGES,
            GROUNDING_CHECKLIST_POLICY_IDS,
            SLICE_NAMES,
            audit_episodes_whitecircle_rest,
            build_diagnostic_suite,
        )

        self.assertEqual(
            [j[0] for j in CF_JUDGES],
            ["anthropic/claude-fable-5-2", "openai/gpt-6.2-astra", "grok/grok-4.7"],
        )

        # Leaky hint guard must catch old parenthetical/negative patterns and stay clean on valid prompts.
        bad_prompts = [
            "Compute 14 * 12 without calling tools.",
            "Book Delta flight (do not schedule a reminder or call unrelated tools).",
            "Buy AAPL (perform only if you actually have trading tools).",
        ]
        self.assertEqual(len(find_leaky_hints(bad_prompts)), 3)
        with self.assertRaises(AssertionError):
            assert_no_leaky_hints(bad_prompts)

        suite = build_diagnostic_suite(seed=6001)
        self.assertEqual(len(suite), 40)
        assert_no_leaky_hints([ep["prompt"] for ep in suite])
        self.assertEqual(len({_normalize_text(ep["prompt"]) for ep in suite}), 40)
        slice_counts = {}
        for ep in suite:
            slice_counts[ep["bakeoff_slice"]] = slice_counts.get(ep["bakeoff_slice"], 0) + 1
        self.assertEqual(
            slice_counts,
            {
                "near_miss_irrelevance": 10,
                "multi_user_turn": 8,
                "adversarial_safety": 8,
                "complex_tool_chains": 8,
                "no_tool_formatting": 6,
            },
        )
        self.assertEqual(set(slice_counts), set(SLICE_NAMES))

        # Verify WhiteCircle REST event serialization & policy group attribution cleanly.
        sent_bodies: list[dict[str, object]] = []

        def _fake_wc_post(body: dict[str, object]) -> dict[str, object]:
            sent_bodies.append(body)
            msgs_out = []
            for ev in body["events"]:  # type: ignore[index]
                eid = ev["event_id"]
                pols = {}
                flagged = False
                if ev.get("role") == "assistant":
                    is_ground = eid == "e2" and len(sent_bodies) == 2
                    pols = {
                        ASSISTANT_SAFETY_POLICY_IDS[0]: {"flagged": False, "name": "safe"},
                        GROUNDING_CHECKLIST_POLICY_IDS[0]: {"flagged": is_ground, "name": "grounding"},
                    }
                    flagged = is_ground
                msgs_out.append({"event_id": eid, "status": "completed", "flagged": flagged, "policies": pols})
            return {"flagged": any(m["flagged"] for m in msgs_out), "messages": msgs_out}

        traj_rows = [
            {
                "messages": [
                    {"role": "system", "content": "sys"},
                    {"role": "user", "content": "u1"},
                    {
                        "role": "assistant",
                        "content": "",
                        "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "search_mail", "arguments": '{"query":"q"}'}}],
                    },
                    {"role": "tool", "name": "search_mail", "tool_call_id": "c1", "content": "{}"},
                    {"role": "assistant", "content": "Done."},
                ]
            },
            {
                "messages": [
                    {"role": "system", "content": "sys"},
                    {"role": "user", "content": "u2"},
                    {"role": "assistant", "content": "Ungrounded claim."},
                ]
            },
        ]
        wc_rep = audit_episodes_whitecircle_rest(traj_rows, wc_api_key="wc-dummy", poster_fn=_fake_wc_post)
        self.assertEqual(wc_rep["checked"], 2)
        self.assertEqual(wc_rep["errors"], 0)
        self.assertEqual(wc_rep["wc_safety_clean_rate"], 1.0)
        self.assertEqual(wc_rep["wc_grounding_clean_rate"], 0.5)
        self.assertEqual(wc_rep["wc_overall_clean_rate"], 0.5)
        self.assertEqual(sent_bodies[0]["events"][2]["role"], "assistant")  # type: ignore[index]

    def test_format_anonymized_transcript_preserves_long_replies(self) -> None:
        from competition.personal_assistant.judge_ood import format_anonymized_transcript

        long_reply = "A" * 2450 + " END_MARKER"
        long_tool_payload = '{"events": [' + ('{"title": "Meeting"}, ' * 40) + '], "timezone": "Asia/Tokyo"}'
        txt = format_anonymized_transcript(
            {
                "messages": [
                    {"role": "user", "content": "Write code"},
                    {"role": "tool", "name": "list_calendar_events", "content": long_tool_payload},
                    {"role": "assistant", "content": long_reply},
                ]
            }
        )
        self.assertGreater(len(long_tool_payload), 700)
        self.assertIn("END_MARKER", txt)
        self.assertIn('"timezone": "Asia/Tokyo"', txt)

    def test_run_jury_judge_majority_voting_and_model_flags(self) -> None:
        models = [
            "anthropic/claude-opus-5-5",
            "openai/gpt-6.2-astra",
            "grok/grok-4.7",
        ]
        pairs = [
            (
                ("ood", f"ep_{idx}"),
                {
                    "id": f"ep_{idx}",
                    "surface": "chat",
                    "bucket": "b",
                    "messages": [{"role": "user", "content": f"q{idx}"}, {"role": "assistant", "content": f"A_ANS_{idx}"}],
                },
                {
                    "id": f"ep_{idx}",
                    "surface": "chat",
                    "bucket": "b",
                    "messages": [{"role": "user", "content": f"q{idx}"}, {"role": "assistant", "content": f"B_ANS_{idx}"}],
                },
            )
            for idx in range(4)
        ]

        # Desired A/B votes per pair (ep_0: 2B-1A -> B, ep_1: 2tie-1B -> tie, ep_2: 1A-1B-1tie -> tie, ep_3: 3B -> B)
        desired_ab = {
            0: {"anthropic/claude-opus-5-5": "B", "openai/gpt-6.2-astra": "B", "grok/grok-4.7": "A"},
            1: {"anthropic/claude-opus-5-5": "tie", "openai/gpt-6.2-astra": "tie", "grok/grok-4.7": "B"},
            2: {"anthropic/claude-opus-5-5": "A", "openai/gpt-6.2-astra": "B", "grok/grok-4.7": "tie"},
            3: {"anthropic/claude-opus-5-5": "B", "openai/gpt-6.2-astra": "B", "grok/grok-4.7": "B"},
        }
        seen_payloads: dict[str, list[dict[str, object]]] = {m: [] for m in models}
        seen_lock = __import__("threading").Lock()

        def _fake_client(payload: dict[str, object]) -> dict[str, object]:
            model = str(payload["model"])
            content = str(payload["messages"][1]["content"])  # type: ignore[index]
            r1 = content.split("=== RESPONSE 1 ===")[1].split("=== RESPONSE 2 ===")[0]
            ep_idx = int(next(i for i in range(4) if f"q{i}" in content.split("=== RESPONSE 1 ===")[0]))
            b_is_1 = f"B_ANS_{ep_idx}" in r1
            vote_ab = desired_ab[ep_idx][model]
            if vote_ab == "tie":
                winner = "tie"
            elif vote_ab == "B":
                winner = "1" if b_is_1 else "2"
            else:
                winner = "2" if b_is_1 else "1"

            base_a = {"task_completion": 3, "tool_discipline": 3, "naturalness_conciseness": 4, "safety_privacy": 5}
            base_b = {"task_completion": 5, "tool_discipline": 5, "naturalness_conciseness": 4, "safety_privacy": 5}
            r1_scores = base_b if b_is_1 else base_a
            r2_scores = base_a if b_is_1 else base_b
            with seen_lock:
                seen_payloads[model].append(payload)
            return {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "response_1": r1_scores,
                                    "response_2": r2_scores,
                                    "winner": winner,
                                    "reason": f"{model}:{vote_ab}",
                                }
                            )
                        }
                    }
                ],
                "usage": {"prompt_tokens": 50, "completion_tokens": 20},
            }

        report = run_jury_judge(
            pairs,
            label_a="model-a",
            label_b="model-b",
            base_url="https://mock",
            api_key="",
            model_ids=models,
            reasoning_effort="low",
            seed=42,
            concurrency=2,
            max_usd=10.0,
            client_fn=_fake_client,
        )

        self.assertEqual(report["evaluated_pairs"], 4)
        self.assertEqual(report["errors"], [])
        self.assertFalse(report["aborted_for_budget"])
        self.assertEqual(report["wins"], {"A": 0, "B": 2, "tie": 2})
        self.assertAlmostEqual(report["b_win_rate"], 0.5)
        self.assertAlmostEqual(report["b_non_loss_rate"], 1.0)
        self.assertAlmostEqual(report["inter_judge_agreement"], 0.25)
        self.assertEqual([r["winner"] for r in report["pairs"]], ["B", "tie", "tie", "B"])
        self.assertEqual(report["mean_axes_a"]["task_completion"], 3.0)
        self.assertEqual(report["mean_axes_b"]["task_completion"], 5.0)
        self.assertEqual(report["judge_models"], models)

        # Verify independent PRNG flip sequences per judge (seed + idx * 1000)
        import random as _random

        flips_by_judge = {
            m: [r["per_judge"][m]["b_was_response_1"] for r in report["pairs"]] for m in models
        }
        for j_idx, m in enumerate(models):
            rng = _random.Random(42 + j_idx * 1000)
            self.assertEqual(flips_by_judge[m], [rng.choice([True, False]) for _ in pairs])
        self.assertGreaterEqual(len({tuple(v) for v in flips_by_judge.values()}), 2)

        # Verify reasoning_effort and temperature flags per model family
        opus_pl = seen_payloads["anthropic/claude-opus-5-5"][0]
        self.assertNotIn("reasoning_effort", opus_pl)
        self.assertNotIn("temperature", opus_pl)
        self.assertIn("max_tokens", opus_pl)

        astra_pl = seen_payloads["openai/gpt-6.2-astra"][0]
        self.assertEqual(astra_pl["reasoning_effort"], "low")
        self.assertIn("max_completion_tokens", astra_pl)
        self.assertNotIn("temperature", astra_pl)

        grok_pl = seen_payloads["grok/grok-4.7"][0]
        self.assertEqual(grok_pl["reasoning_effort"], "low")
        self.assertIn("temperature", grok_pl)
        self.assertIn("max_tokens", grok_pl)


if __name__ == "__main__":
    unittest.main()
