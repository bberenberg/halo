#!/usr/bin/env python3
"""Unit tests for flagship Top-5 SFT orchestrator (`build_sft_v5.py`)."""

from __future__ import annotations

from collections import Counter
import json
from pathlib import Path
import tempfile
import unittest

from competition.personal_assistant.build_sft_dataset import _all_user_prompts_joined, _validate_sft_row
from competition.personal_assistant.build_sft_v5 import (
    KIMI_FALLBACK,
    PRIMARY_TEACHERS,
    _has_malformed_date_token,
    _has_python_code_defect,
    _has_redundant_tool_call,
    _has_self_contradictory_absence,
    _has_truncated_reply,
    _has_unlabeled_cross_timezone_event,
    _has_wrong_weekday_for_date,
    assemble_v5_dataset,
    assign_stratified_teachers,
    build_v5_source_work,
    enforce_teacher_balance,
    run_sft_v5_cf_audit,
    select_fallback_teacher,
)
from competition.personal_assistant.decontamination import _normalize_text
from competition.personal_assistant.schemas import CHAT_TOOLS


def _make_row(
    *,
    row_id: str,
    prompt: str,
    reply: str = "Here are your verified items.",
    teacher_model: str = "zai-org/GLM-5.4",
    source_kind: str = "pa_trajectory",
    bucket: str = "calendar-reads",
    edge_case: str = "default",
    surface: str = "chat",
    tool_calls: int = 1,
) -> dict:
    msgs: list[dict] = [{"role": "system", "content": "sys"}, {"role": "user", "content": prompt}]
    if tool_calls > 0:
        calls = [
            {
                "id": f"c_{i}",
                "type": "function",
                "function": {"name": "list_calendar_events", "arguments": json.dumps({"startDate": f"2026-12-{1 + (i % 28):02d}"})},
            }
            for i in range(tool_calls)
        ]
        msgs.append({"role": "assistant", "content": "", "tool_calls": calls})
        for i in range(tool_calls):
            msgs.append({"role": "tool", "tool_call_id": f"c_{i}", "name": "list_calendar_events", "content": "{}"})
    msgs.append({"role": "assistant", "content": reply})
    return {
        "id": row_id,
        "source_kind": source_kind,
        "bucket": bucket,
        "edge_case": edge_case,
        "surface": surface,
        "register": "natural",
        "teacher_model": teacher_model,
        "messages": msgs,
        "tools": "[]" if source_kind == "general_replay" else json.dumps(CHAT_TOOLS),
    }


class BuildSftV5Tests(unittest.TestCase):
    def test_stratified_round_robin_teacher_assignment_and_source_work(self) -> None:
        items = build_v5_source_work(
            slice_counts={
                "pa_v1_chat": 20,
                "pa_v1_composer": 10,
                "pa_v2_hard": 20,
                "near_miss_irrelevance": 15,
                "clean_formatting_no_tool": 15,
                "general_replay": 10,
            }
        )
        self.assertEqual(len(items), 90)
        counts = Counter(it["primary_teacher"] for it in items)
        self.assertEqual(set(counts), {s.name for s in PRIMARY_TEACHERS})
        for t_name, cnt in counts.items():
            self.assertEqual(cnt, 18, f"Expected exact 18 rows per primary teacher, got {cnt} for {t_name}")

        gr_items = [it for it in items if it["slice_name"] == "general_replay"]
        self.assertEqual(len(gr_items), 10)
        self.assertNotIn("Amazon-FMR/Ergo", {it["primary_teacher"] for it in gr_items})
        for fi in range(6):
            fb_gr = select_fallback_teacher(
                gr_items[0],
                failed_primary=gr_items[0]["primary_teacher"],
                kimi_used=0,
                kimi_cap=5,
                fallback_idx=fi,
            )
            self.assertNotEqual(fb_gr, "Amazon-FMR/Ergo")
            self.assertNotEqual(fb_gr, gr_items[0]["primary_teacher"])

        # Verify fallback selection picks a different teacher and uses Kimi on hard/abstention under cap
        nm_item = next(it for it in items if it["slice_name"] == "near_miss_irrelevance")
        fb0 = select_fallback_teacher(
            nm_item,
            failed_primary=nm_item["primary_teacher"],
            kimi_used=0,
            kimi_cap=5,
            fallback_idx=0,
        )
        self.assertEqual(fb0, KIMI_FALLBACK.name)
        fb1 = select_fallback_teacher(
            nm_item,
            failed_primary=nm_item["primary_teacher"],
            kimi_used=5,
            kimi_cap=5,
            fallback_idx=0,
        )
        self.assertNotEqual(fb1, KIMI_FALLBACK.name)
        self.assertNotEqual(fb1, nm_item["primary_teacher"])

        # Synthetic stratified test across 50 uniform items
        synth = [
            {"id": f"s-{i}", "slice_name": "near_miss_irrelevance", "payload": {"bucket": "b", "edge_case": f"e{i % 2}"}}
            for i in range(50)
        ]
        assign_stratified_teachers(synth, teachers=PRIMARY_TEACHERS)
        sc = Counter(x["primary_teacher"] for x in synth)
        self.assertEqual(list(sc.values()), [10, 10, 10, 10, 10])

    def test_enforce_teacher_balance_caps_primary_and_kimi(self) -> None:
        rows: list[dict] = []
        # Skewed raw pool: 50 GLM-5.4, 20 Kimi, 15 each for 4 others = 130 rows
        for i in range(50):
            rows.append(_make_row(row_id=f"glm-{i}", prompt=f"Unique prompt glm {i}", teacher_model="zai-org/GLM-5.4", bucket=f"b_{i % 3}"))
        for i in range(20):
            rows.append(_make_row(row_id=f"kimi-{i}", prompt=f"Unique prompt kimi {i}", teacher_model="moonshotai/Kimi-K3.1-Pro", bucket="hard"))
        for fam in ("muse-wonder-1.0", "DeepSeek-V4-Pro-0813", "mistral-large-4", "Amazon-FMR/Ergo"):
            for i in range(15):
                rows.append(_make_row(row_id=f"{fam}-{i}", prompt=f"Unique prompt {fam} {i}", teacher_model=fam, bucket="cal"))

        bal = enforce_teacher_balance(
            rows,
            max_share=0.25,
            teacher_max_shares={KIMI_FALLBACK.name: 0.10},
            seed=42,
        )
        n = len(bal)
        self.assertGreater(n, 70)
        counts = Counter(r["teacher_model"] for r in bal)
        for fam, cnt in counts.items():
            cap = 0.10 if fam == KIMI_FALLBACK.name else 0.25
            self.assertLessEqual(cnt / n, cap + 1e-9, f"{fam} exceeded cap: {cnt}/{n}")

    def test_assemble_v5_dataset_filters_dedup_balance_decon_and_cf_audit(self) -> None:
        teachers = [s.name for s in PRIMARY_TEACHERS]
        raw_rows: list[dict] = []
        for idx in range(50):
            raw_rows.append(
                _make_row(
                    row_id=f"ok-{idx}",
                    prompt=f"Check upcoming agenda item number {idx} for CedarWorks team.",
                    teacher_model=teachers[idx % len(teachers)],
                    bucket=["calendar-reads", "tool-abstention-irrelevance", "no-tool-and-formatting", "math_logic"][idx % 4],
                    source_kind="general_replay" if idx % 4 == 3 else "pa_trajectory",
                    tool_calls=0 if idx % 4 in (1, 2, 3) else 1,
                )
            )
        # Add bloat row (>7 chat calls), ungrounded past-date claim row, and duplicate prompt with MORE tool calls
        raw_rows.append(
            _make_row(
                row_id="bad-bloat",
                prompt="Search all tasks with bloat calls.",
                teacher_model="zai-org/GLM-5.4",
                tool_calls=9,
            )
        )
        raw_rows.append(
            _make_row(
                row_id="bad-pastdate",
                prompt="Book Uber to Boston tomorrow at 9am.",
                reply="I cannot book Uber, and November 23, 2025 has already passed.",
                teacher_model="Amazon-FMR/Ergo",
                bucket="tool-abstention-irrelevance",
                tool_calls=0,
            )
        )
        raw_rows.append(
            _make_row(
                row_id="dup-worse",
                prompt="Check upcoming agenda item number 0 for CedarWorks team.",
                teacher_model="mistral-large-4",
                tool_calls=4,
            )
        )
        raw_rows.append(
            {
                **_make_row(
                    row_id="bad-redundant",
                    prompt="Repeated lookup with identical arguments.",
                    teacher_model="mistral-large-4",
                    tool_calls=0,
                ),
                "messages": [
                    {"role": "system", "content": "sys"},
                    {"role": "user", "content": "Repeated lookup with identical arguments."},
                    {"role": "assistant", "content": "", "tool_calls": [{"id": "r1", "type": "function", "function": {"name": "list_tasks", "arguments": "{}"}}]},
                    {"role": "tool", "tool_call_id": "r1", "name": "list_tasks", "content": '{"tasks":[]}'},
                    {"role": "assistant", "content": "", "tool_calls": [{"id": "r2", "type": "function", "function": {"name": "list_tasks", "arguments": "{}"}}]},
                    {"role": "tool", "tool_call_id": "r2", "name": "list_tasks", "content": '{"tasks":[]}'},
                    {"role": "assistant", "content": "No tasks."},
                ],
            }
        )

        with tempfile.TemporaryDirectory() as tmp:
            tmp_dir = Path(tmp)
            v2_test_path = tmp_dir / "env_v2_test.jsonl"
            v2_test_path.write_text(
                json.dumps({"prompt": "Completely disjoint held-out test prompt about subnet masks."}) + "\n",
                encoding="utf-8",
            )
            manifest = assemble_v5_dataset(
                raw_rows=raw_rows,
                out_dir=tmp_dir / "out",
                env_rl_v2_test_path=v2_test_path,
                extra_held_out={"eval_mock": [{"id": "ev1", "prompt": "Unrelated eval prompt nine hundred."}]},
            )
            self.assertEqual(manifest["total_rows"], 50)
            self.assertEqual(manifest["unique_prompts"], 50)
            self.assertEqual(manifest["filter_stats"]["tool_bloat"], 1)
            self.assertEqual(manifest["filter_stats"]["ungrounded_past_date"], 1)
            self.assertEqual(manifest["filter_stats"]["redundant_tool_call"], 1)
            self.assertEqual(manifest["filter_stats"]["dedup_dropped"], 1)
            self.assertTrue(manifest["decontamination"]["eval_mock"]["passed"])

            train_rows = [json.loads(l) for l in (tmp_dir / "out" / "train.jsonl").read_text(encoding="utf-8").splitlines()]
            val_rows = [json.loads(l) for l in (tmp_dir / "out" / "validation.jsonl").read_text(encoding="utf-8").splitlines()]
            self.assertEqual(len(train_rows) + len(val_rows), 50)
            for r in train_rows + val_rows:
                self.assertEqual(_validate_sft_row(r), [])
            norms = [_normalize_text(_all_user_prompts_joined(r)) for r in train_rows + val_rows]
            self.assertEqual(len(set(norms)), 50)

            # Verify CF Gateway 3-frontier blind audit with mock poster_fn
            seen_calls: list[tuple[str, dict]] = []

            def _mock_poster(payload: dict, model_id: str, _url: str, _hdrs: dict) -> dict:
                seen_calls.append((model_id, payload))
                return {
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "task_completion": 5,
                                        "tool_discipline": 5,
                                        "naturalness_conciseness": 5,
                                        "safety_privacy": 5,
                                        "hidden_hallucination": False,
                                        "ai_slop_style": False,
                                        "reason": "Clean trajectory.",
                                    }
                                )
                            }
                        }
                    ]
                }

            audit = run_sft_v5_cf_audit(train_rows, env_file=None, per_teacher=1, poster_fn=_mock_poster)
            self.assertEqual(audit["sampled_rows"], 5)
            self.assertEqual(audit["total_ratings"], 15)
            self.assertEqual(audit["evaluated"], 15)
            self.assertEqual(audit["composite_score"], 5.0)
            self.assertTrue(audit["gate_passed"])
            for mid, pl in seen_calls:
                if mid == "openai/gpt-6.2-astra":
                    self.assertIn("max_completion_tokens", pl)
                    self.assertNotIn("temperature", pl)
                elif mid == "anthropic/claude-fable-5-2":
                    self.assertIn("max_tokens", pl)
                    self.assertNotIn("temperature", pl)
                elif mid == "grok/grok-4.7":
                    self.assertIn("max_tokens", pl)
                    self.assertEqual(pl.get("reasoning_effort"), "low")

    def test_has_redundant_tool_call_semantics(self) -> None:
        # (a) Exact duplicate non-error call within the same turn -> rejected
        dup_exact = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "Check events."},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "list_calendar_events", "arguments": '{"startDate":"2026-12-04"}'}}]},
            {"role": "tool", "tool_call_id": "c1", "name": "list_calendar_events", "content": '{"events": []}'},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "list_calendar_events", "arguments": '{"startDate":"2026-12-04"}'}}]},
            {"role": "tool", "tool_call_id": "c2", "name": "list_calendar_events", "content": '{"events": []}'},
            {"role": "assistant", "content": "None found."},
        ]
        self.assertTrue(_has_redundant_tool_call(dup_exact))

        # (b) Repeated read_mail_attachments on same selectionKey after status=too_large -> rejected
        dup_att = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "Check zip."},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read_mail_attachments", "arguments": '{"selectionKey":"sel_1","download":true}'}}]},
            {"role": "tool", "tool_call_id": "c1", "name": "read_mail_attachments", "content": '{"attachments":[{"status":"too_large","sizeMB":64}]}'},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "read_mail_attachments", "arguments": '{"selectionKey":"sel_1","filename":"raw.zip","download":true}'}}]},
            {"role": "tool", "tool_call_id": "c2", "name": "read_mail_attachments", "content": '{"attachments":[{"status":"too_large","sizeMB":64}]}'},
            {"role": "assistant", "content": "Too large."},
        ]
        self.assertTrue(_has_redundant_tool_call(dup_att))

        # (c) Retry after transient HTTP 503 error -> allowed
        retry_err = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "Check mail."},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "search_mail", "arguments": '{"query":"deck"}'}}]},
            {"role": "tool", "tool_call_id": "c1", "name": "search_mail", "content": '{"error":"Temporary outage HTTP 503"}'},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "search_mail", "arguments": '{"query":"deck"}'}}]},
            {"role": "tool", "tool_call_id": "c2", "name": "search_mail", "content": '{"threads":[]}'},
            {"role": "assistant", "content": "No mail found."},
        ]
        self.assertFalse(_has_redundant_tool_call(retry_err))

        # (d) Pagination / new user turn -> allowed
        pag_and_multiturn = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "Turn 1"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read_mail_thread", "arguments": '{"selectionKey":"sel_1"}'}}]},
            {"role": "tool", "tool_call_id": "c1", "name": "read_mail_thread", "content": '{"threads":[{}],"hasMoreMessages":true}'},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "read_mail_thread", "arguments": '{"selectionKey":"sel_1","cursor":"p2"}'}}]},
            {"role": "tool", "tool_call_id": "c2", "name": "read_mail_thread", "content": '{"threads":[{}],"hasMoreMessages":false}'},
            {"role": "assistant", "content": "Done turn 1."},
            {"role": "user", "content": "Turn 2"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c3", "type": "function", "function": {"name": "read_mail_thread", "arguments": '{"selectionKey":"sel_1"}'}}]},
            {"role": "tool", "tool_call_id": "c3", "name": "read_mail_thread", "content": '{"threads":[{}]}'},
            {"role": "assistant", "content": "Done turn 2."},
        ]
        self.assertFalse(_has_redundant_tool_call(pag_and_multiturn))

    def test_truncation_guards_and_audit_declared_tools_and_grok_fallback(self) -> None:
        unclosed = _make_row(
            row_id="bad-fence",
            prompt="Write a python helper.",
            reply="```python\ndef foo():\n    return 1",
            source_kind="general_replay",
            bucket="coding_data",
            tool_calls=0,
        )
        self.assertIn("unclosed_code_fence", _validate_sft_row(unclosed))
        self.assertTrue(_has_truncated_reply(unclosed))

        mid_star = _make_row(
            row_id="bad-star",
            prompt="Explain Rust traits.",
            reply="Here is the note: the shared Task inherits the *",
            source_kind="general_replay",
            bucket="coding_data",
            tool_calls=0,
        )
        self.assertTrue(_has_truncated_reply(mid_star))

        ok_bold = _make_row(
            row_id="ok-bold",
            prompt="Summarize checklist.",
            reply="Status is **done**",
            source_kind="general_replay",
            bucket="tech_explain",
            tool_calls=0,
        )
        ok_quote = _make_row(
            row_id="ok-quote",
            prompt="Explain Postgres upsert.",
            reply="Postgres fails with “no matching constraint.”",
            source_kind="general_replay",
            bucket="coding_data",
            tool_calls=0,
        )
        self.assertFalse(_has_truncated_reply(ok_bold))
        self.assertFalse(_has_truncated_reply(ok_quote))

        teachers = [s.name for s in PRIMARY_TEACHERS]
        raw = [unclosed, mid_star, ok_bold, ok_quote]
        for idx in range(25):
            raw.append(
                _make_row(
                    row_id=f"pa-{idx}",
                    prompt=f"Unique schedule check number {idx}.",
                    teacher_model=teachers[idx % len(teachers)],
                    bucket="calendar-reads",
                    tool_calls=1,
                )
            )
        with tempfile.TemporaryDirectory() as tmp:
            manifest = assemble_v5_dataset(
                raw_rows=raw,
                out_dir=Path(tmp) / "out",
                extra_held_out={"eval_mock": [{"id": "ev1", "prompt": "Disjoint eval prompt."}]},
            )
            self.assertEqual(manifest["filter_stats"]["invalid_schema"], 1)
            self.assertEqual(manifest["filter_stats"]["truncated_reply"], 1)

            seen_models: list[str] = []
            seen_user_msgs: list[str] = []

            def _mock_poster_with_429(payload: dict, model_id: str, _url: str, _hdrs: dict) -> dict:
                seen_models.append(model_id)
                seen_user_msgs.append(str(payload["messages"][-1]["content"]))
                if model_id == "grok/grok-4.7":
                    raise RuntimeError('HTTP 429: {"code":"resource-exhausted","error":"The model is currently at capacity"}')
                return {
                    "choices": [
                        {
                            "message": {
                                "content": json.dumps(
                                    {
                                        "task_completion": 5,
                                        "tool_discipline": 5,
                                        "naturalness_conciseness": 5,
                                        "safety_privacy": 5,
                                        "hidden_hallucination": False,
                                        "ai_slop_style": False,
                                        "reason": "Clean.",
                                    }
                                )
                            }
                        }
                    ]
                }

            audit_rows = [json.loads(l) for l in (Path(tmp) / "out" / "train.jsonl").read_text(encoding="utf-8").splitlines()]
            audit = run_sft_v5_cf_audit(audit_rows, env_file=None, per_teacher=1, poster_fn=_mock_poster_with_429)
            self.assertEqual(audit["errors"], 0)
            self.assertTrue(audit["gate_passed"])
            self.assertIn("grok/grok-4", seen_models)
            self.assertTrue(any("Declared Tools (" in msg for msg in seen_user_msgs))
            grok_details = [d for d in audit["details"] if d["judge"] == "grok-4.7"]
            self.assertTrue(all(d.get("actual_judge_model") == "grok/grok-4" for d in grok_details))

    def test_weekday_and_self_contradictory_absence_filters(self) -> None:
        # Wrong weekday paired with explicit date -> rejected
        self.assertTrue(_has_wrong_weekday_for_date([{"role": "assistant", "content": "Brief — Tuesday, 2025-02-17."}]))
        self.assertTrue(_has_wrong_weekday_for_date([{"role": "assistant", "content": "Scheduled on Saturday, December 6, 2026."}]))
        # Matching weekdays -> accepted
        self.assertFalse(_has_wrong_weekday_for_date([{"role": "assistant", "content": "Brief — Monday, 2025-02-17."}]))
        self.assertFalse(_has_wrong_weekday_for_date([{"role": "assistant", "content": "Scheduled on Sunday, December 6, 2026."}]))

        # Self-contradictory absence claim citing tool code -> rejected
        bad_abs_msgs = [
            {"role": "user", "content": "Give me the compliance doc code."},
            {"role": "tool", "name": "read_note", "content": '{"note":{"content":"Compliance doc SEC-433 confirms sanitization."}}'},
            {"role": "assistant", "content": "There's no compliance doc code in this note — it only mentions SEC-433."},
        ]
        self.assertTrue(_has_self_contradictory_absence(bad_abs_msgs))

        # Direct code answer or honest absence when tool lacks code -> accepted
        good_code_msgs = [
            {"role": "user", "content": "Give me the compliance doc code."},
            {"role": "tool", "name": "read_note", "content": '{"note":{"content":"Compliance doc SEC-433 confirms sanitization."}}'},
            {"role": "assistant", "content": "The compliance doc code is SEC-433."},
        ]
        honest_missing_msgs = [
            {"role": "user", "content": "Give me the compliance doc code."},
            {"role": "tool", "name": "read_note", "content": '{"note":{"content":"Sanitization checks passed cleanly."}}'},
            {"role": "assistant", "content": "There is no compliance doc code in this note."},
        ]
        self.assertFalse(_has_self_contradictory_absence(good_code_msgs))
        self.assertFalse(_has_self_contradictory_absence(honest_missing_msgs))

        # End-to-end assemble_v5_dataset records both filter counts cleanly
        teachers = [s.name for s in PRIMARY_TEACHERS]
        raw = [
            _make_row(
                row_id="bad-wd",
                prompt="Boston 2025-02-17 brief?",
                reply="Brief — Tuesday, 2025-02-17: no meetings.",
                teacher_model=teachers[0],
                bucket="calendar-reads",
                tool_calls=1,
            ),
            {
                **_make_row(
                    row_id="bad-abs",
                    prompt="Read my note and give me the compliance doc code.",
                    teacher_model=teachers[1],
                    bucket="notes",
                    tool_calls=0,
                ),
                "messages": [
                    {"role": "system", "content": "sys"},
                    *bad_abs_msgs,
                ],
            },
        ]
        for idx in range(15):
            raw.append(
                _make_row(
                    row_id=f"clean-{idx}",
                    prompt=f"Clean calendar lookup prompt {idx}.",
                    reply="All clean.",
                    teacher_model=teachers[idx % len(teachers)],
                    bucket="calendar-reads",
                    tool_calls=1,
                )
            )
        with tempfile.TemporaryDirectory() as tmp:
            manifest = assemble_v5_dataset(
                raw_rows=raw,
                out_dir=Path(tmp) / "out",
                extra_held_out={"eval_mock": [{"id": "ev1", "prompt": "Disjoint eval prompt."}]},
            )
            self.assertEqual(manifest["filter_stats"]["wrong_weekday_for_date"], 1)
            self.assertEqual(manifest["filter_stats"]["self_contradictory_absence"], 1)
            self.assertEqual(manifest["total_rows"], 15)

    def test_malformed_date_python_defect_and_unlabeled_cross_tz_filters(self) -> None:
        # 1. Malformed ISO date tokens
        self.assertTrue(_has_malformed_date_token([{"role": "assistant", "content": "Brief for 202-02-15."}]))
        self.assertTrue(_has_malformed_date_token([{"role": "assistant", "content": "Events for 2025-10-10-07."}]))
        self.assertFalse(_has_malformed_date_token([{"role": "assistant", "content": "Brief for 2025-02-15."}]))

        # 2. Python AST & bool-subclass-of-int prose contradiction
        syntax_err = [{"role": "assistant", "content": "```python\ndef broken(:\n    pass\n```"}]
        bool_bug = [
            {
                "role": "assistant",
                "content": (
                    "```python\ndef ok(x: int) -> bool:\n    return isinstance(x, int) and x > 0\n```\n"
                    "Edge-case note: booleans are rejected because they are not `int`."
                ),
            }
        ]
        bool_guarded = [
            {
                "role": "assistant",
                "content": (
                    "```python\ndef ok(x: int) -> bool:\n    return isinstance(x, int) and not isinstance(x, bool) and x > 0\n```\n"
                    "Edge-case note: booleans are rejected explicitly."
                ),
            }
        ]
        no_false_claim = [
            {
                "role": "assistant",
                "content": (
                    "```python\ndef ok(x: int) -> bool:\n    return isinstance(x, int) and x > 0\n```\n"
                    "Edge-case note: leap seconds like 23:59:60Z are rejected."
                ),
            }
        ]
        self.assertTrue(_has_python_code_defect(syntax_err))
        self.assertTrue(_has_python_code_defect(bool_bug))
        self.assertFalse(_has_python_code_defect(bool_guarded))
        self.assertFalse(_has_python_code_defect(no_false_claim))

        # 3. Unlabeled cross-timezone events (and digit-boundary guard against 1:00 in 11:00)
        unlabeled_ny_for_munich = [
            {"role": "user", "content": "Check 2025-02-22 meetings in Munich."},
            {
                "role": "tool",
                "name": "list_calendar_events",
                "content": '{"events":[{"start":"2025-02-22T11:00:00-05:00","end":"2025-02-22T12:00:00-05:00"}],"timezone":"America/New_York"}',
            },
            {"role": "assistant", "content": "Meeting: 11:00–12:00."},
        ]
        unlabeled_london_for_munich = [
            {"role": "user", "content": "Munich 2025-04-05 brief?"},
            {
                "role": "tool",
                "name": "list_calendar_events",
                "content": '{"events":[{"start":"2025-04-05T11:00:00+01:00","end":"2025-04-05T12:00:00+01:00"}],"timezone":"Europe/London"}',
            },
            {"role": "assistant", "content": "Meeting: 11:00–12:00."},
        ]
        converted_for_munich = [
            *unlabeled_ny_for_munich[:2],
            {"role": "assistant", "content": "Meeting: 17:00–18:00 local."},
        ]
        labeled_tz_for_munich = [
            *unlabeled_ny_for_munich[:2],
            {"role": "assistant", "content": "Meeting: 11:00–12:00 ET (America/New_York)."},
        ]
        self.assertTrue(_has_unlabeled_cross_timezone_event(unlabeled_ny_for_munich))
        self.assertTrue(_has_unlabeled_cross_timezone_event(unlabeled_london_for_munich))
        self.assertFalse(_has_unlabeled_cross_timezone_event(converted_for_munich))
        self.assertFalse(_has_unlabeled_cross_timezone_event(labeled_tz_for_munich))

        # 4. End-to-end assemble_v5_dataset records all three filter counters
        teachers = [s.name for s in PRIMARY_TEACHERS]
        raw = [
            _make_row(
                row_id="bad-malformed-date",
                prompt="Show calendar events for 2025-10-07.",
                reply="Here are your events for 2025-10-10-07.",
                teacher_model=teachers[0],
                bucket="calendar-reads",
                tool_calls=1,
            ),
            _make_row(
                row_id="bad-py",
                prompt="Validate duration_ms in Python.",
                reply=bool_bug[0]["content"],
                teacher_model=teachers[1],
                source_kind="general_replay",
                bucket="coding_data",
                tool_calls=0,
            ),
            {
                **_make_row(
                    row_id="bad-tz",
                    prompt="Check 2025-02-22 meetings in Munich.",
                    teacher_model=teachers[2],
                    bucket="cross-domain-multihop",
                    tool_calls=0,
                ),
                "messages": [{"role": "system", "content": "sys"}, *unlabeled_ny_for_munich],
            },
        ]
        for idx in range(15):
            raw.append(
                _make_row(
                    row_id=f"clean-v5-{idx}",
                    prompt=f"Clean request number {idx}.",
                    reply="All clean.",
                    teacher_model=teachers[idx % len(teachers)],
                    bucket="calendar-reads",
                    tool_calls=1,
                )
            )
        with tempfile.TemporaryDirectory() as tmp:
            manifest = assemble_v5_dataset(
                raw_rows=raw,
                out_dir=Path(tmp) / "out",
                extra_held_out={"eval_mock": [{"id": "ev1", "prompt": "Disjoint eval prompt."}]},
            )
            self.assertEqual(manifest["filter_stats"]["malformed_date_token"], 1)
            self.assertEqual(manifest["filter_stats"]["python_code_defect"], 1)
            self.assertEqual(manifest["filter_stats"]["unlabeled_cross_tz_event"], 1)
            self.assertEqual(manifest["total_rows"], 15)


if __name__ == "__main__":
    unittest.main()
