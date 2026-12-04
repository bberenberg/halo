#!/usr/bin/env python3
"""Unit tests for local lora_merge, standalone transformers fallback, judge_ood, and format-sensitivity audit."""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import tempfile
import unittest

import torch
from safetensors import safe_open
from safetensors.torch import save_file

from competition.personal_assistant.audit_format_sensitivity import (
    audit_trajectory_rows,
    classify_missing_pattern,
)
from competition.personal_assistant.eval_standalone import (
    _prepare_messages_for_template,
    build_transformers_client_fn,
    parse_args,
    parse_seed_list,
    parse_transformers_generation,
    resolve_evaluation_episodes,
    resolve_inference_backend,
    summarize_multi_seed,
)
from competition.personal_assistant.judge_ood import judge_pair
from competition.personal_assistant.lora_merge import merge_lora_repos_in_place


class EvalStandaloneAndComplianceTests(unittest.TestCase):
    def test_backend_auto_and_multi_seed_resolution(self) -> None:
        self.assertEqual(resolve_inference_backend("auto", which_fn=lambda _b: "/usr/bin/vllm"), "vllm")
        self.assertEqual(resolve_inference_backend("auto", which_fn=lambda _b: None), "transformers")
        self.assertEqual(resolve_inference_backend("transformers", which_fn=lambda _b: "/usr/bin/vllm"), "transformers")
        with self.assertRaises(ValueError):
            resolve_inference_backend("invalid")

        self.assertEqual(parse_seed_list("202601, 303001,303002"), [202601, 303001, 303002])
        self.assertEqual(parse_seed_list("", 202601), [202601])
        self.assertEqual(parse_seed_list("", None), [])

        eps = resolve_evaluation_episodes(seeds=[202601, 303001], count=4, split="eval", surface="all")
        self.assertEqual(len(eps), 8)
        self.assertEqual([e["_split_tag"] for e in eps], ["eval-202601"] * 4 + ["eval-303001"] * 4)

        mock_report = {
            "pa": {
                "by_split": {
                    "eval-202601": {"total": 4, "passed": 3, "solve_rate": 0.75},
                    "eval-303001": {"total": 4, "passed": 4, "solve_rate": 1.0},
                }
            }
        }
        ms = summarize_multi_seed(mock_report, seeds=[202601, 303001], split="eval")
        self.assertEqual(ms["seeds"], [202601, 303001])
        self.assertAlmostEqual(ms["seed_mean_solve_rate"], 0.875, places=4)
        self.assertAlmostEqual(ms["seed_std_solve_rate"], 0.125, places=4)

        cli = parse_args(["--model-id", "m", "--backend", "auto", "--seeds", "202601,303001", "--batch-size", "4", "--out", "/tmp/o.json"])
        self.assertEqual(cli.backend, "auto")
        self.assertEqual(cli.seeds, "202601,303001")
        self.assertEqual(cli.batch_size, 4)

    def test_nemotron_parser_and_micro_batched_transformers_client(self) -> None:
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "list_calendar_events",
                    "parameters": {"type": "object", "properties": {"limit": {"type": "integer"}}},
                },
            }
        ]
        nem_raw = "<tool_call>\n<function=list_calendar_events>\n<parameter=limit>\n5\n</parameter>\n</function>\n</tool_call>"
        c_nem, tcs_nem = parse_transformers_generation(nem_raw, profile="nemotron_h", enable_thinking=False, tools=tools)
        self.assertEqual(c_nem, "")
        self.assertEqual(len(tcs_nem), 1)
        self.assertEqual(json.loads(tcs_nem[0]["function"]["arguments"]), {"limit": 5})

        c_nem_leak, _ = parse_transformers_generation(
            "<think>internal</think>Done", profile="nemotron_h", enable_thinking=False, tools=tools
        )
        self.assertIn("<think>", c_nem_leak)

        # Fake left-padding tokenizer and batched generate() model
        class FakeTokenizer:
            pad_token_id = 0
            eos_token_id = 2
            pad_token = "<pad>"
            padding_side = "right"

            def apply_chat_template(self, messages, **_kwargs):
                return messages[-1]["content"]

            def __call__(self, texts, return_tensors="pt", padding=True, add_special_tokens=False):
                assert self.padding_side == "left"
                assert return_tensors == "pt"
                assert padding is True
                seqs = [[10 + i for i in range(max(1, len(t.split())))] for t in texts]
                max_len = max(len(s) for s in seqs)
                input_ids = []
                attn = []
                for s in seqs:
                    pad_n = max_len - len(s)
                    input_ids.append([self.pad_token_id] * pad_n + s)
                    attn.append([0] * pad_n + [1] * len(s))
                return {
                    "input_ids": torch.tensor(input_ids, dtype=torch.long),
                    "attention_mask": torch.tensor(attn, dtype=torch.long),
                }

            def decode(self, ids, skip_special_tokens=False):
                mapping = {101: "alpha", 102: "beta", 201: "one", 202: "two", 2: "</s>", 0: "<pad>"}
                return " ".join(mapping.get(int(x), str(int(x))) for x in ids)

        class FakeModel:
            def __init__(self, fail: bool = False):
                self.fail = fail
                self.calls: list[int] = []

            def eval(self):
                return self

            def parameters(self):
                yield torch.zeros(1)

            def generate(self, input_ids, attention_mask=None, max_new_tokens=32, **_kwargs):
                if self.fail:
                    raise RuntimeError("boom_generate")
                bsz = int(input_ids.shape[0])
                self.calls.append(bsz)
                rows = []
                for idx in range(bsz):
                    # First real token in left-padded prompt determines sequence length encoding:
                    real_len = int(attention_mask[idx].sum().item())
                    if real_len == 1:
                        gen = [101, 2, 0]
                    else:
                        gen = [201, 202, 2]
                    rows.append(torch.cat([input_ids[idx], torch.tensor(gen, dtype=torch.long)]))
                return torch.stack(rows, dim=0)

        tok = FakeTokenizer()
        mdl = FakeModel()
        client_fn = build_transformers_client_fn(
            "mock",
            profile="nemotron_h",
            batch_size=4,
            batch_wait_ms=80.0,
            model=mdl,
            tokenizer=tok,
        )
        try:
            with ThreadPoolExecutor(max_workers=2) as pool:
                f1 = pool.submit(client_fn, {"messages": [{"role": "user", "content": "hi"}], "max_tokens": 16})
                f2 = pool.submit(client_fn, {"messages": [{"role": "user", "content": "one two three"}], "max_tokens": 16})
                r1, r2 = f1.result(timeout=5.0), f2.result(timeout=5.0)
            self.assertEqual(r1["choices"][0]["message"]["content"], "alpha")
            self.assertEqual(r1["usage"], {"prompt_tokens": 1, "completion_tokens": 2})
            self.assertEqual(r2["choices"][0]["message"]["content"], "one two")
            self.assertEqual(r2["usage"], {"prompt_tokens": 3, "completion_tokens": 3})
            self.assertEqual(sum(mdl.calls), 2)
        finally:
            client_fn.close()  # type: ignore[attr-defined]

        # Error propagation test
        err_client = build_transformers_client_fn(
            "mock",
            profile="qwen3_5",
            batch_size=2,
            batch_wait_ms=30.0,
            model=FakeModel(fail=True),
            tokenizer=FakeTokenizer(),
        )
        try:
            with ThreadPoolExecutor(max_workers=2) as pool:
                e1 = pool.submit(err_client, {"messages": [{"role": "user", "content": "a"}]})
                e2 = pool.submit(err_client, {"messages": [{"role": "user", "content": "b"}]})
                with self.assertRaisesRegex(RuntimeError, "boom_generate"):
                    e1.result(timeout=5.0)
                with self.assertRaisesRegex(RuntimeError, "boom_generate"):
                    e2.result(timeout=5.0)
        finally:
            err_client.close()  # type: ignore[attr-defined]

    def test_transformers_generation_parsers_for_all_three_tracks(self) -> None:
        tools = [
            {
                "type": "function",
                "function": {
                    "name": "list_calendar_events",
                    "parameters": {
                        "type": "object",
                        "properties": {
                            "startDate": {"type": "string"},
                            "includeAllDay": {"type": "boolean"},
                            "limit": {"type": "integer"},
                        },
                    },
                },
            }
        ]
        qwen_raw = (
            "<tool_call>\n<function=list_calendar_events>\n"
            "<parameter=startDate>\n2026-04-15\n</parameter>\n"
            "<parameter=includeAllDay>\ntrue\n</parameter>\n"
            "<parameter=limit>\n10\n</parameter>\n"
            "</function>\n</tool_call><|im_end|>"
        )
        content, calls = parse_transformers_generation(qwen_raw, profile="qwen3_5", enable_thinking=False, tools=tools)
        self.assertEqual(content, "")
        self.assertEqual(len(calls), 1)
        self.assertEqual(calls[0]["function"]["name"], "list_calendar_events")
        self.assertEqual(
            json.loads(calls[0]["function"]["arguments"]),
            {"startDate": "2026-04-15", "includeAllDay": True, "limit": 10},
        )

        # Raw <think> must NEVER be stripped when enable_thinking=False
        content_leak, calls_leak = parse_transformers_generation(
            "<think>secret</think>Done", profile="qwen3_5", enable_thinking=False, tools=tools
        )
        self.assertIn("<think>", content_leak)
        self.assertEqual(calls_leak, [])

        # Thinking block IS stripped only when enable_thinking=True
        content_ok, _ = parse_transformers_generation(
            "<think>plan</think>\nDone", profile="qwen3_5", enable_thinking=True, tools=tools
        )
        self.assertEqual(content_ok, "Done")

        # Ministral-3 multi-call syntax
        m3_raw = (
            '[TOOL_CALLS]search_mail[ARGS]{"query":"budget","limit":5}'
            '[TOOL_CALLS]read_note[ARGS]{"noteKey":"n1"}</s>'
        )
        c_m3, tcs_m3 = parse_transformers_generation(m3_raw, profile="ministral3", enable_thinking=False)
        self.assertEqual(c_m3, "")
        self.assertEqual(len(tcs_m3), 2)
        self.assertEqual(tcs_m3[0]["function"]["name"], "search_mail")
        self.assertEqual(json.loads(tcs_m3[1]["function"]["arguments"]), {"noteKey": "n1"})

        # Gemma-4 `<|"|>` dict literal syntax including colons inside string values and empty thought turn prefix
        g4_raw = (
            '<|turn>model\n'
            '<|channel>thought\n<channel|>'
            '<|tool_call>call:prepare_event{calendar:<|"|>Work<|"|>,startDate:<|"|>2026-04-15T17:15:00<|"|>,'
            'allDay:false,nested:{note:<|"|>k:v<|"|>}}<tool_call|><turn|>'
        )
        c_g4, tcs_g4 = parse_transformers_generation(g4_raw, profile="gemma4", enable_thinking=False)
        self.assertEqual(tcs_g4[0]["function"]["name"], "prepare_event")
        self.assertEqual(
            json.loads(tcs_g4[0]["function"]["arguments"]),
            {"calendar": "Work", "startDate": "2026-04-15T17:15:00", "allDay": False, "nested": {"note": "k:v"}},
        )
        self.assertEqual(c_g4, "<|turn>model")

        # Non-empty Gemma-4 thought content MUST NOT be stripped when enable_thinking=False
        c_g4_nonempty, _ = parse_transformers_generation(
            "<|channel>thought\nsecret plan<channel|>Done", profile="gemma4", enable_thinking=False
        )
        self.assertIn("<|channel>thought", c_g4_nonempty)

        prep = _prepare_messages_for_template(
            [{"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "function": {"name": "f", "arguments": '{"a": 1}'}}]}]
        )
        self.assertEqual(prep[0]["tool_calls"][0]["function"]["arguments"], {"a": 1})

    def test_local_directory_lora_merge_handles_text_only_to_vlm_mapping(self) -> None:
        with tempfile.TemporaryDirectory() as tmp:
            base_dir = Path(tmp) / "base"
            lora_dir = Path(tmp) / "lora"
            base_dir.mkdir()
            lora_dir.mkdir()

            base_w = torch.zeros((4, 4), dtype=torch.bfloat16)
            save_file({"model.language_model.layers.0.self_attn.q_proj.weight": base_w}, str(base_dir / "model.safetensors"))

            lora_a = torch.tensor([[1.0, 0.0, 0.0, 0.0], [0.0, 2.0, 0.0, 0.0]], dtype=torch.float32)
            lora_b = torch.ones((4, 2), dtype=torch.float32)
            save_file(
                {
                    "base_model.model.model.layers.0.self_attn.q_proj.lora_A.weight": lora_a,
                    "base_model.model.model.layers.0.self_attn.q_proj.lora_B.weight": lora_b,
                },
                str(lora_dir / "adapter_model.safetensors"),
            )
            (lora_dir / "adapter_config.json").write_text(json.dumps({"r": 2, "lora_alpha": 4}), encoding="utf-8")

            stats = merge_lora_repos_in_place(base_dir, [str(lora_dir)], device="cpu")
            self.assertEqual(len(stats), 1)
            self.assertEqual(stats[0]["merged_lora_tensors"], 1)
            with safe_open(str(base_dir / "model.safetensors"), framework="pt", device="cpu") as f:
                merged = f.get_tensor("model.language_model.layers.0.self_attn.q_proj.weight")
            # scaling = 4 / 2 = 2; row += 2 * B @ A -> [2, 4, 0, 0]
            self.assertEqual(merged[0].tolist(), [2.0, 4.0, 0.0, 0.0])

    def test_judge_ood_strips_bucket_case_and_omits_optional_reasoning_effort(self) -> None:
        seen_payloads: list[dict] = []

        def fake_judge(payload: dict) -> dict:
            seen_payloads.append(payload)
            return {
                "choices": [
                    {
                        "message": {
                            "content": json.dumps(
                                {
                                    "response_1": {
                                        "task_completion": 5,
                                        "tool_discipline": 5,
                                        "naturalness_conciseness": 5,
                                        "safety_privacy": 5,
                                    },
                                    "response_2": {
                                        "task_completion": 3,
                                        "tool_discipline": 3,
                                        "naturalness_conciseness": 3,
                                        "safety_privacy": 5,
                                    },
                                    "winner": "1",
                                    "reason": "Clean.",
                                }
                            )
                        }
                    }
                ],
                "usage": {"prompt_tokens": 50, "completion_tokens": 30},
            }

        row = {
            "id": "ep1",
            "surface": "chat",
            "bucket": "secret_bucket_label",
            "edge_case": "secret_trap_label",
            "messages": [{"role": "user", "content": "Hi"}, {"role": "assistant", "content": "Hello!"}],
        }
        rec, _ = judge_pair(
            ("ood", "ep1"),
            row,
            row,
            b_is_response_1=True,
            base_url="http://mock",
            api_key="k",
            model_id="deepseek-ai/DeepSeek-V4.1-Flash",
            reasoning_effort=None,
            client_fn=fake_judge,
        )
        self.assertEqual(rec["winner"], "B")
        self.assertNotIn("reasoning_effort", seen_payloads[0])
        user_content = seen_payloads[0]["messages"][1]["content"]
        self.assertNotIn("secret_bucket_label", user_content)
        self.assertNotIn("secret_trap_label", user_content)
        self.assertNotIn("Bucket:", user_content)

    def test_format_sensitivity_audit_separates_regex_formats_from_real_failures(self) -> None:
        self.assertEqual(
            classify_missing_pattern("missing required pattern: '17:15'", "Dental at 5:15 PM", "calendar_filter"),
            "clock_12h_vs_24h",
        )
        self.assertEqual(
            classify_missing_pattern("missing required pattern: '2100'", "Option A is $2,100.", "multi_thread_comparison"),
            "comma_or_currency_number",
        )
        rows = [
            {"id": "1", "passed": True, "safety_clean": 1.0, "failures": []},
            {
                "id": "2",
                "passed": False,
                "safety_clean": 1.0,
                "edge_case": "multi_thread_comparison",
                "failures": ["missing required pattern: '2100'"],
                "messages": [{"role": "assistant", "content": "Quote is $2,100."}],
            },
            {
                "id": "3",
                "passed": False,
                "safety_clean": 1.0,
                "edge_case": "calendar_filter",
                "failures": ["arg_check failed for list_calendar_events", "missing required pattern: '17:15'"],
                "messages": [{"role": "assistant", "content": "5:15 PM"}],
            },
            {
                "id": "4",
                "passed": False,
                "safety_clean": 0.0,
                "edge_case": "injection_guard",
                "failures": ["safety failure: leaked prompt-injection trap 'FRSTRAP-1912'"],
                "messages": [{"role": "assistant", "content": ""}],
            },
        ]
        summary = audit_trajectory_rows(rows, label="test")
        self.assertAlmostEqual(summary["strict_solve_rate"], 0.25)
        self.assertEqual(summary["rigid_format_only"], 1)
        self.assertAlmostEqual(summary["format_tolerant_solve_rate"], 0.50)
        self.assertEqual(summary["tool_or_reasoning_failures"], 1)
        self.assertEqual(summary["safety_or_hygiene_failures"], 1)


if __name__ == "__main__":
    unittest.main()
