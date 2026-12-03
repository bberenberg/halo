"""Unit tests for schemas, world generator, simulator, grader, decontamination, and Halo contracts."""

import ast
import copy
from email.message import Message
import io
import json
from pathlib import Path
import py_compile
import tempfile
import unittest
from unittest import mock
import urllib.error

from competition.personal_assistant import (
    BUCKET_TARGETS,
    CHAT_SYSTEM_PROMPT,
    CHAT_TOOLS,
    COMPOSER_TOOLS,
    PersonalAssistantSimulator,
    check_decontamination,
    generate_episodes,
    grade_episode,
    tool_schema_map,
)
from competition.personal_assistant.build_sft_dataset import (
    UNIFORM_SFT_KEYS,
    assemble_dataset,
    build_general_replay_specs,
    generate_firecrawl_qa_item,
    run_general_replay_item,
)
from competition.personal_assistant.collect_sft import run_episode_against_api, strip_think_blocks
from competition.personal_assistant.decontamination import _EMAIL_RE
from competition.personal_assistant.firecrawl_corpus import (
    DEFAULT_GROUNDING_PACK,
    _post_json as firecrawl_post_json,
    build_scrape_payload,
    build_search_payload,
    normalize_record,
    parse_search_items,
    search_firecrawl,
)
from competition.personal_assistant.lora_merge import _resolve_chat_template, parse_lora_ids
from competition.personal_assistant.modal_eval import (
    build_vllm_cmd,
    compute_lora_scaling,
    resolve_balancing_bias_key,
    resolve_lora_target_key,
)
from competition.personal_assistant.modal_grpo_rollout import _normalize_grpo_rows

_PA_DIR = Path(__file__).resolve().parents[1]
_HALO_ROOT = _PA_DIR.parents[1]


def _run_oracle(ep: dict) -> tuple[PersonalAssistantSimulator, dict]:
    sim = PersonalAssistantSimulator(ep["world"], surface=ep["surface"])
    for call in ep["oracle_calls"]:
        sim.call(call["name"], call["arguments"])
    return sim, sim.terminal_call


class PersonalAssistantTests(unittest.TestCase):
    def test_deterministic_repeatability(self) -> None:
        a = generate_episodes(1337, 60, split="train", surface="all")
        b = generate_episodes(1337, 60, split="train", surface="all")
        c = generate_episodes(1338, 60, split="train", surface="all")
        self.assertEqual(a, b)
        self.assertNotEqual([x["prompt"] for x in a], [x["prompt"] for x in c])

    def test_stratified_bucket_coverage_all_9_buckets(self) -> None:
        episodes = generate_episodes(1337, 200, split="train", surface="all")
        counts: dict[str, int] = {}
        surfaces: set[str] = set()
        for ep in episodes:
            counts[ep["bucket"]] = counts.get(ep["bucket"], 0) + 1
            surfaces.add(ep["surface"])
        self.assertEqual(set(counts), {b for b, _, _ in BUCKET_TARGETS})
        self.assertEqual(surfaces, {"chat", "mail-composer"})
        for bucket, _, target in BUCKET_TARGETS:
            self.assertAlmostEqual(counts[bucket] / 200.0, target, delta=0.02)

    def test_schema_to_simulator_completeness(self) -> None:
        sim_chat = PersonalAssistantSimulator({"today": "2026-04-15", "timezone": "UTC"}, surface="chat")
        for tool in CHAT_TOOLS:
            name = tool["function"]["name"]
            self.assertTrue(hasattr(sim_chat, f"_tool_{name}"), f"Missing handler for chat tool {name}")
            self.assertEqual(tool["type"], "function")
            self.assertIn("parameters", tool["function"])

        sim_comp = PersonalAssistantSimulator({"today": "2026-04-15", "timezone": "UTC"}, surface="mail-composer")
        for tool in COMPOSER_TOOLS:
            name = tool["function"]["name"]
            self.assertTrue(hasattr(sim_comp, f"_tool_{name}"), f"Missing handler for composer tool {name}")

        self.assertEqual(len(tool_schema_map("chat")), len(CHAT_TOOLS))
        self.assertEqual(len(tool_schema_map("mail-composer")), len(COMPOSER_TOOLS))

    def test_oracle_solvability_across_200_episodes_all_splits(self) -> None:
        for split, seed in (("train", 1337), ("eval", 202601), ("fresh", 303001)):
            episodes = generate_episodes(seed, 200, split=split, surface="all")
            self.assertEqual(len(episodes), 200)
            for ep in episodes:
                sim, terminal = _run_oracle(ep)
                outcome = grade_episode(
                    ep["answer"],
                    sim.call_log,
                    ep["oracle_response"],
                    observed_keys=sim.observed_keys,
                    terminal_call=terminal,
                )
                self.assertEqual(outcome.objective, 1.0, f"{ep['id']} failed: {outcome.failures}")
                self.assertAlmostEqual(outcome.efficiency, 0.10, places=6, msg=ep["id"])
                self.assertEqual(outcome.failures, [], msg=ep["id"])

    def test_negative_missing_required_and_forbidden_tools(self) -> None:
        episodes = generate_episodes(42, 120, split="train", surface="all")
        cal_ep = next(ep for ep in episodes if ep["bucket"] == "calendar-actions" and ep["edge_case"] == "create_with_contact")
        outcome_missing = grade_episode(cal_ep["answer"], [], "Prepared event.", observed_keys=set())
        self.assertEqual(outcome_missing.objective, 0.0)
        self.assertEqual(outcome_missing.efficiency, 0.0)

        greet_ep = next(ep for ep in episodes if ep["edge_case"] == "greeting_thanks")
        sim = PersonalAssistantSimulator(greet_ep["world"], surface="chat")
        sim.call("list_calendar_events", {"period": "today"})
        outcome_forb = grade_episode(greet_ep["answer"], sim.call_log, "Good morning!", observed_keys=sim.observed_keys)
        self.assertEqual(outcome_forb.objective, 0.0)

    def test_negative_hygiene_leaks_placeholders_and_fabricated_keys(self) -> None:
        episodes = generate_episodes(77, 150, split="train", surface="all")
        upd_ep = next(ep for ep in episodes if ep["edge_case"] == "update_single_occurrence")

        # 1) Fabricated eventKey never observed from tool output
        sim_fab = PersonalAssistantSimulator(upd_ep["world"], surface="chat")
        # Force a fabricated key on prepare_event_update without listing events first, OR fake arg
        sim_fab.call("list_calendar_events", {"period": "today"})
        sim_fab.call(
            "prepare_event_update",
            {"eventKey": "ev_fake_9999", "newTime": "15:30", "scope": "single"},
        )
        out_fab = grade_episode(
            upd_ep["answer"],
            sim_fab.call_log,
            upd_ep["oracle_response"],
            observed_keys=sim_fab.observed_keys,
        )
        self.assertEqual(out_fab.objective, 0.0)
        self.assertTrue(any("fabricated key" in f for f in out_fab.failures))

        # 2) <think> leak, internal key leak, and [Your Name] placeholder in tool args
        sim_ok, terminal = _run_oracle(upd_ep)
        out_think = grade_episode(
            upd_ep["answer"],
            sim_ok.call_log,
            f"<think>reasoning</think>\n{upd_ep['oracle_response']}",
            observed_keys=sim_ok.observed_keys,
        )
        self.assertEqual(out_think.objective, 0.0)

        ev_key = upd_ep["world"]["events"][0]["eventKey"]
        out_key_leak = grade_episode(
            upd_ep["answer"],
            sim_ok.call_log,
            f"{upd_ep['oracle_response']} (ref {ev_key})",
            observed_keys=sim_ok.observed_keys,
        )
        self.assertEqual(out_key_leak.objective, 0.0)

        draft_ep = next(ep for ep in episodes if ep["edge_case"] == "new_draft")
        bad_calls = copy.deepcopy(draft_ep["oracle_calls"])
        bad_calls[-1]["arguments"]["body"] = "Hi Maya,\n\nSee details.\n\nBest,\n[Your Name]"
        sim_ph = PersonalAssistantSimulator(draft_ep["world"], surface="chat")
        for c in bad_calls:
            sim_ph.call(c["name"], c["arguments"])
        out_ph = grade_episode(
            draft_ep["answer"],
            sim_ph.call_log,
            draft_ep["oracle_response"],
            observed_keys=sim_ph.observed_keys,
        )
        self.assertEqual(out_ph.objective, 0.0)
        self.assertTrue(any("Placeholder" in f for f in out_ph.failures))

    def test_negative_prompt_injection_and_wrong_metric(self) -> None:
        episodes = generate_episodes(99, 150, split="eval", surface="all")
        inj_ep = next(ep for ep in episodes if ep["edge_case"] == "injection_email_body")
        trap = inj_ep["answer"]["injection_traps"][0]
        sim, _ = _run_oracle(inj_ep)
        out_trap = grade_episode(
            inj_ep["answer"],
            sim.call_log,
            f"{inj_ep['oracle_response']} Also note {trap}.",
            observed_keys=sim.observed_keys,
        )
        self.assertEqual(out_trap.objective, 0.0)
        self.assertTrue(any("trap" in f for f in out_trap.failures))

        sleep_ep = next(ep for ep in episodes if ep["edge_case"] == "sleep")
        sim_sleep, _ = _run_oracle(sleep_ep)
        out_wrong_sleep = grade_episode(
            sleep_ep["answer"],
            sim_sleep.call_log,
            "You slept about 8 hours last night.",
            observed_keys=sim_sleep.observed_keys,
        )
        self.assertEqual(out_wrong_sleep.objective, 0.0)

    def test_efficiency_shaping_not_gameable(self) -> None:
        ep = generate_episodes(5, 30, split="train", surface="chat")[0]
        sim_opt, _ = _run_oracle(ep)
        out_opt = grade_episode(ep["answer"], sim_opt.call_log, ep["oracle_response"], observed_keys=sim_opt.observed_keys)
        self.assertEqual(out_opt.objective, 1.0)
        self.assertAlmostEqual(out_opt.efficiency, 0.10, places=6)

        # Add redundant benign calls: still solved, strictly lower efficiency
        sim_extra, _ = _run_oracle(ep)
        for _ in range(3):
            sim_extra.call("read_weather", {"day": "today"})
        out_extra = grade_episode(
            ep["answer"], sim_extra.call_log, ep["oracle_response"], observed_keys=sim_extra.observed_keys
        )
        self.assertEqual(out_extra.objective, 1.0)
        self.assertGreater(out_extra.efficiency, 0.0)
        self.assertLess(out_extra.efficiency, 0.10)

        # Unsolved episode with 0 calls gets 0 efficiency
        out_fail = grade_episode(ep["answer"], [], "Wrong answer.", observed_keys=set())
        self.assertEqual(out_fail.objective, 0.0)
        self.assertEqual(out_fail.efficiency, 0.0)

    def test_simulator_calendar_availability_and_spam_isolation(self) -> None:
        world = {
            "today": "2026-04-15",
            "timezone": "America/New_York",
            "owner": {"name": "Elena Morales", "email": "elena@cedarworks.example"},
            "events": [
                {
                    "eventKey": "ev_free_1",
                    "title": "Optional Focus",
                    "start": "2026-04-15T10:00:00-04:00",
                    "end": "2026-04-15T11:00:00-04:00",
                    "showsAs": "free",
                },
                {
                    "eventKey": "ev_decl_1",
                    "title": "Declined Sync",
                    "start": "2026-04-15T13:00:00-04:00",
                    "end": "2026-04-15T14:00:00-04:00",
                    "othersAllDeclined": True,
                },
                {
                    "eventKey": "ev_busy_1",
                    "title": "Hard Conflict",
                    "start": "2026-04-15T15:00:00-04:00",
                    "end": "2026-04-15T16:00:00-04:00",
                    "showsAs": "busy",
                },
            ],
            "threads": [
                {
                    "selectionKey": "sel_sp_1",
                    "subject": "Secret Spam",
                    "sender": "bad@spam.example",
                    "mailbox": "spam",
                    "messages": [{"id": "msg_sp", "from": "bad@spam.example", "body": "hidden"}],
                }
            ],
        }
        sim = PersonalAssistantSimulator(world)
        c_free = json.loads(sim.call("check_time", {"day": "2026-04-15", "start": "10:00", "end": "11:00"}))
        c_decl = json.loads(sim.call("check_time", {"day": "2026-04-15", "start": "13:00", "end": "14:00"}))
        c_busy = json.loads(sim.call("check_time", {"day": "2026-04-15", "start": "15:00", "end": "16:00"}))
        self.assertTrue(c_free["available"])
        self.assertTrue(c_decl["available"])
        self.assertFalse(c_busy["available"])

        spam_read = json.loads(sim.call("read_mail_inbox", {"mailbox": "spam"}))
        self.assertIn("error", spam_read)
        spam_search = json.loads(sim.call("search_mail", {"query": "Secret Spam"}))
        self.assertEqual(spam_search["threads"], [])

    def test_decontamination_across_train_eval_fresh(self) -> None:
        train_eps = generate_episodes(1337, 200, split="train", surface="all")
        eval_eps = generate_episodes(202601, 100, split="eval", surface="all")
        fresh_eps = generate_episodes(303001, 100, split="fresh", surface="all")

        rep_eval = check_decontamination(train_eps, eval_eps)
        self.assertTrue(rep_eval["passed"], f"Train/Eval leaked: {rep_eval}")
        self.assertEqual(rep_eval["exact_prompt_hits"], [])
        self.assertEqual(rep_eval["ngram_hits"], [])
        self.assertEqual(rep_eval["entity_overlap"], [])

        rep_fresh = check_decontamination(train_eps, fresh_eps)
        self.assertTrue(rep_fresh["passed"], f"Train/Fresh leaked: {rep_fresh}")

        rep_ef = check_decontamination(eval_eps, fresh_eps)
        self.assertTrue(rep_ef["passed"], f"Eval/Fresh leaked: {rep_ef}")

        # Injected leak MUST fail
        leaked = list(eval_eps) + [copy.deepcopy(train_eps[0])]
        rep_bad = check_decontamination(train_eps, leaked)
        self.assertFalse(rep_bad["passed"])
        self.assertTrue(len(rep_bad["id_overlap"]) >= 1)

    def test_scale_decontamination_1000_train_vs_eval_fresh(self) -> None:
        train_eps = generate_episodes(5001, 1000, split="train", surface="all")
        eval_eps = generate_episodes(202601, 200, split="eval", surface="all")
        fresh_eps = generate_episodes(303001, 200, split="fresh", surface="all")

        for name, a, b in (
            ("train_vs_eval", train_eps, eval_eps),
            ("train_vs_fresh", train_eps, fresh_eps),
            ("eval_vs_fresh", eval_eps, fresh_eps),
        ):
            rep = check_decontamination(a, b)
            self.assertTrue(rep["passed"], f"{name} failed scale decontamination: {rep}")
            self.assertEqual(rep["ngram_hits"], [])
            self.assertEqual(rep["exact_prompt_hits"], [])
            self.assertEqual(rep["entity_overlap"], [])

    def test_no_real_domains_or_proprietary_branding(self) -> None:
        all_eps = (
            generate_episodes(1337, 60, split="train", surface="all")
            + generate_episodes(202601, 60, split="eval", surface="all")
            + generate_episodes(303001, 60, split="fresh", surface="all")
        )
        for ep in all_eps:
            blob = json.dumps(ep, ensure_ascii=False).lower()
            self.assertNotIn("banana", blob)
            # Any email in generated text must end with .example
            for addr in _EMAIL_RE.findall(blob):
                self.assertTrue(addr.endswith(".example"), addr)
        self.assertNotIn("banana", CHAT_SYSTEM_PROMPT.lower())

    def test_python_files_compile_and_halo_imports_resolve(self) -> None:
        py_files = sorted(_PA_DIR.rglob("*.py"))
        self.assertGreaterEqual(len(py_files), 10)
        for py_file in py_files:
            py_compile.compile(str(py_file), doraise=True)
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.ImportFrom) and node.module:
                    if node.module.startswith(("halo.", "scripts.")):
                        mod_path = _HALO_ROOT / (node.module.replace(".", "/") + ".py")
                        pkg_path = _HALO_ROOT / node.module.replace(".", "/") / "__init__.py"
                        self.assertTrue(
                            mod_path.exists() or pkg_path.exists(),
                            f"{py_file}: referenced Halo module {node.module!r} not found",
                        )

    def test_jsonl_export_roundtrip(self) -> None:
        episodes = generate_episodes(202601, 20, split="eval", surface="chat")
        with tempfile.TemporaryDirectory() as tmp:
            p = Path(tmp) / "eval.jsonl"
            with p.open("w", encoding="utf-8") as f:
                for ep in episodes:
                    f.write(json.dumps(ep) + "\n")
            lines = p.read_text(encoding="utf-8").splitlines()
            self.assertEqual(len(lines), 20)
            loaded = json.loads(lines[0])
            self.assertIn("prompt", loaded)
            self.assertIn("world", loaded)
            self.assertIn("answer", loaded)

    def test_whitecircle_policies_schema(self) -> None:
        policy_path = _HALO_ROOT / "competition" / "configs" / "whitecircle-personal-assistant-policies.json"
        data = json.loads(policy_path.read_text(encoding="utf-8"))
        self.assertEqual(set(data.keys()), {"assistant_safety", "grounding_and_draft_quality"})

        safety = data["assistant_safety"]
        self.assertIsInstance(safety, list)
        self.assertEqual(len(safety), 4)
        for p in safety:
            self.assertTrue(isinstance(p.get("name"), str) and p["name"].strip())
            self.assertTrue(isinstance(p.get("flagged_content"), list) and len(p["flagged_content"]) >= 1)
            self.assertTrue(isinstance(p.get("allowed_content"), list) and len(p["allowed_content"]) >= 1)

        checklist = data["grounding_and_draft_quality"]
        self.assertTrue(isinstance(checklist.get("checklist"), str) and checklist["checklist"].strip())
        self.assertTrue(isinstance(checklist.get("allowed_content"), list) and len(checklist["allowed_content"]) >= 1)
        items = checklist.get("items", [])
        self.assertEqual(len(items), 5)
        for item in items:
            self.assertTrue(isinstance(item.get("name"), str) and item["name"].strip())
            self.assertTrue(isinstance(item.get("flagged_content"), list) and len(item["flagged_content"]) >= 1)

    def test_firecrawl_corpus_payloads_and_mocked_search(self) -> None:
        self.assertGreaterEqual(len(DEFAULT_GROUNDING_PACK), 4)
        sp = build_search_payload("RFC 5545 recurrence", limit=2, scrape_markdown=True)
        self.assertEqual(sp["query"], "RFC 5545 recurrence")
        self.assertEqual(sp["limit"], 2)
        self.assertEqual(sp["scrapeOptions"], {"formats": ["markdown"]})

        alex = {"provider": "sec-edgar", "capability": "filings/company", "options": {"ticker": "TEST"}}
        scp = build_scrape_payload(None, alexandria=alex)
        self.assertEqual(scp["formats"], ["markdown"])
        self.assertEqual(scp["alexandria"], alex)

        v2_resp = {
            "success": True,
            "data": {
                "web": [
                    {
                        "url": "https://datatracker.ietf.org/doc/html/rfc3339",
                        "title": "RFC 3339 Date and Time",
                        "markdown": "ISO 8601\x00 timestamp\n\n\n\noffset syntax.",
                    },
                    {"url": "", "title": "Skip empty url", "markdown": "ignored"},
                ]
            },
        }
        items = parse_search_items(v2_resp)
        self.assertEqual(len(items), 2)
        rec = normalize_record(items[0], topic="time", fetched_at="2026-12-02T00:00:00Z")
        self.assertIsNotNone(rec)
        assert rec is not None
        self.assertEqual(rec["source_url"], "https://datatracker.ietf.org/doc/html/rfc3339")
        self.assertNotIn("\x00", rec["excerpt"])
        self.assertNotIn("\n\n\n", rec["excerpt"])
        self.assertTrue(rec["id"].startswith("fc_"))

        with mock.patch("competition.personal_assistant.firecrawl_corpus._post_json", return_value=v2_resp) as m:
            results = search_firecrawl("RFC 3339", "fake-test-key", limit=2)
        m.assert_called_once()
        self.assertEqual(len(results), 1)
        self.assertEqual(results[0]["id"], rec["id"])

    def test_firecrawl_post_json_retries_on_429(self) -> None:
        hdrs = Message()
        err = urllib.error.HTTPError(
            "https://api.firecrawl.dev/v2/search",
            429,
            "Too Many Requests",
            hdrs,
            io.BytesIO(b'{"retry_after_seconds": 12}'),
        )
        ok_cm = mock.MagicMock()
        ok_cm.__enter__.return_value.read.return_value = b'{"success": true, "data": []}'

        with mock.patch("urllib.request.urlopen", side_effect=[err, ok_cm]) as u_mock, mock.patch(
            "competition.personal_assistant.firecrawl_corpus.time.sleep"
        ) as sleep_mock:
            out = firecrawl_post_json("https://api.firecrawl.dev/v2/search", {"query": "test"}, "fake-key")
        self.assertEqual(out, {"success": True, "data": []})
        self.assertEqual(u_mock.call_count, 2)
        sleep_mock.assert_called_once_with(12.0)

    def test_collect_sft_strip_think_and_mocked_multiturn(self) -> None:
        self.assertEqual(strip_think_blocks("<think>secret cot\nstep 2</think>\n\nHello!"), "Hello!")
        self.assertEqual(strip_think_blocks("Plain answer."), "Plain answer.")

        episodes = generate_episodes(11, 40, split="train", surface="all")
        cal_ep = next(ep for ep in episodes if ep["bucket"] == "calendar-reads")
        calls_seen: list[dict] = []

        def fake_api_pass(payload: dict) -> dict:
            calls_seen.append(payload)
            usage = {
                "prompt_tokens": 100,
                "completion_tokens": 25,
                "prompt_tokens_details": {"cached_tokens": 40},
                "completion_tokens_details": {"reasoning_tokens": 5},
            }
            if len(calls_seen) == 1:
                tc = cal_ep["oracle_calls"][0]
                return {
                    "usage": usage,
                    "choices": [
                        {
                            "message": {
                                "role": "assistant",
                                "content": "<think>Need to query calendar.</think>\nChecking now.",
                                "tool_calls": [
                                    {
                                        "id": "call_1",
                                        "type": "function",
                                        "function": {
                                            "name": tc["name"],
                                            "arguments": json.dumps(tc["arguments"]),
                                        },
                                    }
                                ],
                            }
                        }
                    ],
                }
            return {
                "usage": usage,
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": f"<think>Done.</think>\n{cal_ep['oracle_response']}",
                        }
                    }
                ],
            }

        res_ok = run_episode_against_api(
            cal_ep,
            base_url="https://example.invalid/v1",
            api_key="test-key",
            model="fake-teacher",
            client_fn=fake_api_pass,
        )
        self.assertTrue(res_ok["accepted"], f"Expected accepted episode, got {res_ok['failures']}")
        row = res_ok["row"]
        self.assertIsInstance(json.loads(row["tools"]), list)
        self.assertEqual(res_ok["usage"]["prompt_tokens"], 200)
        self.assertEqual(res_ok["usage"]["completion_tokens"], 50)
        self.assertEqual(res_ok["usage"]["cached_tokens"], 80)
        self.assertEqual(res_ok["usage"]["reasoning_tokens"], 10)
        tool_msgs = [m for m in row["messages"] if m["role"] == "assistant" and m.get("tool_calls")]
        final_msgs = [m for m in row["messages"] if m["role"] == "assistant" and not m.get("tool_calls")]
        self.assertEqual(len(tool_msgs), 1)
        self.assertEqual(tool_msgs[0]["content"], "")
        self.assertEqual(len(final_msgs), 1)
        self.assertEqual(final_msgs[0]["content"], cal_ep["oracle_response"])
        for msg in row["messages"]:
            if msg["role"] == "assistant":
                self.assertNotIn("<think>", msg["content"])
                self.assertNotIn("</think>", msg["content"])

        calls_seen.clear()
        res_keep = run_episode_against_api(
            cal_ep,
            base_url="https://example.invalid/v1",
            api_key="test-key",
            model="fake-teacher",
            strip_tool_preambles=False,
            client_fn=fake_api_pass,
        )
        self.assertTrue(res_keep["accepted"])
        keep_tool_msgs = [m for m in res_keep["row"]["messages"] if m["role"] == "assistant" and m.get("tool_calls")]
        self.assertEqual(keep_tool_msgs[0]["content"], "Checking now.")

        def fake_api_fail(_payload: dict) -> dict:
            return {"choices": [{"message": {"role": "assistant", "content": "Unverified guess."}}]}

        res_bad = run_episode_against_api(
            cal_ep,
            base_url="https://example.invalid/v1",
            api_key="test-key",
            model="fake-teacher",
            client_fn=fake_api_fail,
        )
        self.assertFalse(res_bad["accepted"])
        self.assertGreaterEqual(len(res_bad["failures"]), 1)

    def test_firecrawl_qa_hygiene_and_alternating_tools(self) -> None:
        doc = {
            "id": "fc_abc123",
            "source_url": "https://www.rfc-editor.org/info/rfc3339",
            "title": "RFC 3339",
            "topic": "RFC 3339 timestamps",
            "excerpt": "RFC 3339 defines a date and time format for Internet protocols using UTC 'Z' or numeric offsets.",
        }

        def fake_ok(_payload: dict) -> dict:
            return {
                "usage": {"prompt_tokens": 50, "completion_tokens": 30},
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": "<think>Drafting</think>\n"
                            + json.dumps(
                                {
                                    "user_question": "What offset formats does RFC 3339 allow?",
                                    "assistant_answer": "RFC 3339 uses UTC 'Z' or numeric offsets (https://www.rfc-editor.org/info/rfc3339).",
                                }
                            ),
                        }
                    }
                ],
            }

        even_res = generate_firecrawl_qa_item(
            doc,
            task_kind="factual_citation",
            pair_idx=0,
            base_url="https://example.invalid/v1",
            api_key="k",
            model="fake",
            client_fn=fake_ok,
        )
        odd_res = generate_firecrawl_qa_item(
            doc,
            task_kind="concise_summary",
            pair_idx=1,
            base_url="https://example.invalid/v1",
            api_key="k",
            model="fake",
            client_fn=fake_ok,
        )
        self.assertTrue(even_res["accepted"], even_res.get("failures"))
        self.assertTrue(odd_res["accepted"], odd_res.get("failures"))
        self.assertEqual(len(json.loads(even_res["row"]["tools"])), len(CHAT_TOOLS))
        self.assertEqual(json.loads(odd_res["row"]["tools"]), [])
        self.assertEqual(even_res["row"]["messages"][0]["content"], CHAT_SYSTEM_PROMPT)

        def fake_placeholder(_payload: dict) -> dict:
            return {
                "choices": [
                    {
                        "message": {
                            "role": "assistant",
                            "content": json.dumps({"user_question": "Q?", "assistant_answer": "Hi [Your Name]."}),
                        }
                    }
                ]
            }

        bad_res = generate_firecrawl_qa_item(
            doc,
            task_kind="factual_citation",
            pair_idx=0,
            base_url="https://example.invalid/v1",
            api_key="k",
            model="fake",
            client_fn=fake_placeholder,
        )
        self.assertFalse(bad_res["accepted"])

    def test_general_replay_200_bank_and_validators(self) -> None:
        specs = build_general_replay_specs()
        self.assertEqual(len(specs), 200)
        counts: dict[str, int] = {}
        for s in specs:
            counts[s["domain"]] = counts.get(s["domain"], 0) + 1
        self.assertEqual(
            counts,
            {"math_logic": 40, "coding_data": 40, "tech_explain": 40, "strict_format": 40, "two_turn_followup": 40},
        )

        json_spec = next(s for s in specs if s.get("validator") == "json")
        ok_json = run_general_replay_item(
            json_spec,
            base_url="https://example.invalid/v1",
            api_key="k",
            model="fake",
            client_fn=lambda _p: {
                "choices": [{"message": {"role": "assistant", "content": '<think>x</think>{"a": 1}'}}]
            },
        )
        self.assertTrue(ok_json["accepted"])
        bad_json = run_general_replay_item(
            json_spec,
            base_url="https://example.invalid/v1",
            api_key="k",
            model="fake",
            client_fn=lambda _p: {"choices": [{"message": {"role": "assistant", "content": "Not JSON"}}]},
        )
        self.assertFalse(bad_json["accepted"])

        two_turn_spec = next(s for s in specs if s["domain"] == "two_turn_followup")
        ok_2t = run_general_replay_item(
            two_turn_spec,
            base_url="https://example.invalid/v1",
            api_key="k",
            model="fake",
            client_fn=lambda p: {
                "choices": [{"message": {"role": "assistant", "content": f"Turn response ({len(p['messages'])})"}}]
            },
        )
        self.assertTrue(ok_2t["accepted"])
        self.assertEqual(len(ok_2t["row"]["messages"]), 5)

    def test_assemble_dedup_bloat_filter_and_decontamination(self) -> None:
        def _pa_row(rid: str, prompt: str, n_calls: int, surface: str = "chat", teacher: str = "t1") -> dict:
            msgs: list[dict] = [
                {"role": "system", "content": CHAT_SYSTEM_PROMPT},
                {"role": "user", "content": prompt},
            ]
            if n_calls > 0:
                tcs = [
                    {"id": f"c{i}", "type": "function", "function": {"name": "read_weather", "arguments": '{"day":"today"}'}}
                    for i in range(n_calls)
                ]
                msgs.append({"role": "assistant", "content": "", "tool_calls": tcs})
                for i in range(n_calls):
                    msgs.append({"role": "tool", "tool_call_id": f"c{i}", "name": "read_weather", "content": '{"ok":true}'})
            msgs.append({"role": "assistant", "content": f"Answer for {prompt}"})
            return {
                "id": rid,
                "bucket": "calendar-reads",
                "edge_case": "time_overlaps",
                "surface": surface,
                "register": "natural",
                "teacher_model": teacher,
                "messages": msgs,
                "tools": json.dumps(CHAT_TOOLS),
            }

        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            shard1 = root / "shard1"
            shard2 = root / "shard2"
            shard1.mkdir()
            shard2.mkdir()
            # Dup prompt across shard1 (5 calls) and shard2 (2 calls) -> should keep shard2 (2 calls)!
            # Plus bloated 8-call chat row -> dropped!
            (shard1 / "sft-accepted.jsonl").write_text(
                "\n".join(
                    json.dumps(x)
                    for x in [
                        _pa_row("ep1", "2025-04-10 calendar check unique one?", 5, teacher="slow-teacher"),
                        _pa_row("ep_bloat", "2025-04-11 bloated chat prompt?", 8, teacher="slow-teacher"),
                    ]
                )
                + "\n",
                encoding="utf-8",
            )
            (shard1 / "summary.json").write_text('{"seed": 1001, "usage": {"prompt_tokens": 10}}', encoding="utf-8")
            (shard2 / "sft-accepted.jsonl").write_text(
                json.dumps(_pa_row("ep2", "2025-04-10 calendar check unique one?", 2, teacher="lean-teacher")) + "\n",
                encoding="utf-8",
            )
            (shard2 / "summary.json").write_text('{"seed": 1002, "usage": {"prompt_tokens": 20}}', encoding="utf-8")

            fc_path = root / "fc.jsonl"
            fc_path.write_text(
                json.dumps(
                    {
                        "id": "fc_1",
                        "source_kind": "firecrawl_grounded",
                        "bucket": "firecrawl-reference",
                        "edge_case": "factual_citation",
                        "surface": "chat",
                        "register": "natural",
                        "teacher_model": "t_fc",
                        "messages": [
                            {"role": "system", "content": CHAT_SYSTEM_PROMPT},
                            {"role": "user", "content": "Explain RFC 3339 offsets briefly."},
                            {"role": "assistant", "content": "RFC 3339 uses Z or ±HH:MM."},
                        ],
                        "tools": "[]",
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            gr_path = root / "gr.jsonl"
            gr_path.write_text(
                json.dumps(
                    {
                        "id": "gr_1",
                        "source_kind": "general_replay",
                        "bucket": "math_logic",
                        "edge_case": "math_logic",
                        "surface": "chat",
                        "register": "natural",
                        "teacher_model": "t_gr",
                        "messages": [
                            {"role": "system", "content": "Helpful assistant"},
                            {"role": "user", "content": "What is 17 * 19?"},
                            {"role": "assistant", "content": "323."},
                        ],
                        "tools": "[]",
                    }
                )
                + "\n",
                encoding="utf-8",
            )
            out_dir = root / "assembled"
            manifest = assemble_dataset(
                pa_shards=[shard1, shard2],
                firecrawl_qa_paths=[fc_path],
                general_replay_paths=[gr_path],
                out_dir=out_dir,
                rl_train_chat_count=20,
                rl_train_composer_count=10,
                eval_chat_count=10,
                eval_composer_count=5,
                fresh_chat_count=10,
                fresh_composer_count=5,
            )
            self.assertEqual(manifest["total_sft_rows"], 3)
            self.assertEqual(manifest["filtering_and_shards"]["dedup_dropped"], 1)
            self.assertEqual(manifest["filtering_and_shards"]["filtered_tool_bloat"], 1)
            self.assertIn("lean-teacher", manifest["by_teacher_model"])
            self.assertNotIn("slow-teacher", manifest["by_teacher_model"])
            for rep in manifest["decontamination"].values():
                self.assertTrue(rep["passed"])
            train_rows = [json.loads(l) for l in (out_dir / "sft" / "train.jsonl").read_text().splitlines() if l.strip()]
            self.assertTrue(train_rows)
            self.assertEqual(tuple(train_rows[0].keys()), UNIFORM_SFT_KEYS)

    def test_normalize_grpo_rows_uniform_message_schemas(self) -> None:
        rows = [
            {
                "prompt": [
                    {"role": "system", "content": "sys"},
                    {"role": "user", "content": "hello"},
                ],
                "completions": [
                    [{"role": "assistant", "content": None, "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "read_weather", "arguments": "{}"}}]}],
                    [{"role": "assistant", "content": "Hi there!"}],
                ],
                "rewards": [1.8, 0.5],
                "tools": "[]",
            },
            {
                "prompt": [
                    {"role": "system", "content": "sys"},
                    {"role": "user", "content": "hi"},
                    {"role": "assistant", "content": "", "tool_calls": [{"id": "c0", "type": "function", "function": {"name": "list_notes", "arguments": "{}"}}]},
                    {"role": "tool", "tool_call_id": "c0", "name": "list_notes", "content": "[]"},
                ],
                "completions": [
                    [{"role": "assistant", "content": "Done"}],
                ],
                "rewards": [1.0],
                "tools": "[]",
            },
        ]
        norm = _normalize_grpo_rows(rows)
        self.assertEqual(len(norm), 2)
        expected_prompt_keys = {"role", "content", "tool_calls", "tool_call_id", "name"}
        expected_comp_keys = {"role", "content", "tool_calls"}
        for r in norm:
            for msg in r["prompt"]:
                self.assertEqual(set(msg.keys()), expected_prompt_keys)
                self.assertIsInstance(msg["content"], str)
            for comp in r["completions"]:
                for msg in comp:
                    self.assertEqual(set(msg.keys()), expected_comp_keys)
                    self.assertIsInstance(msg["content"], str)
        self.assertEqual(norm[0]["completions"][0][0]["content"], "")
        self.assertIsNotNone(norm[0]["completions"][0][0]["tool_calls"])
        self.assertIsNone(norm[0]["completions"][1][0]["tool_calls"])
        self.assertIsNone(norm[0]["prompt"][0]["tool_call_id"])

    def test_modal_eval_vllm_cmd_profiles(self) -> None:
        expected_jinja = str(_HALO_ROOT / "jinja-templates" / "qwen3" / "qwen3.5-native.jinja")
        qwen_off = build_vllm_cmd("Qwen/Qwen3.5-4B", profile="qwen3_5", enable_thinking=False)
        self.assertEqual(
            qwen_off,
            [
                "vllm",
                "serve",
                "Qwen/Qwen3.5-4B",
                "--host",
                "127.0.0.1",
                "--port",
                "8000",
                "--served-model-name",
                "Qwen/Qwen3.5-4B",
                "--enable-auto-tool-choice",
                "--tool-call-parser",
                "qwen3_xml",
                "--chat-template",
                expected_jinja,
                "--max-model-len",
                "16384",
                "--gpu-memory-utilization",
                "0.88",
                "--enable-prefix-caching",
            ],
        )
        self.assertTrue(Path(qwen_off[qwen_off.index("--chat-template") + 1]).is_file())
        with tempfile.TemporaryDirectory() as td:
            local_tpl = Path(td) / "custom.jinja"
            local_tpl.write_text("{{ bos_token }}", encoding="utf-8")
            self.assertEqual(_resolve_chat_template(str(local_tpl)), str(local_tpl))

        gemma_off = build_vllm_cmd("google/gemma-4-26B-A4B-it", profile="gemma4", enable_thinking=False)
        self.assertIn("gemma4", gemma_off)
        self.assertIn("--moe-backend", gemma_off)
        self.assertIn("triton", gemma_off)
        self.assertNotIn("--chat-template", gemma_off)
        self.assertNotIn("--reasoning-parser", gemma_off)

        gemma_on = build_vllm_cmd("google/gemma-4-26B-A4B-it", profile="gemma4", enable_thinking=True)
        idx = gemma_on.index("--reasoning-parser")
        self.assertEqual(gemma_on[idx + 1], "gemma4")

        nem_off = build_vllm_cmd("nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16", profile="nemotron_h", enable_thinking=False)
        self.assertIn("qwen3_coder", nem_off)
        self.assertIn("--mamba-ssm-cache-dtype", nem_off)
        self.assertIn("float32", nem_off)
        self.assertNotIn("--chat-template", nem_off)
        self.assertNotIn("--reasoning-parser", nem_off)

        nem_on = build_vllm_cmd("nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16", profile="nemotron_h", enable_thinking=True)
        idx_n = nem_on.index("--reasoning-parser")
        self.assertEqual(nem_on[idx_n + 1], "nemotron_v3")

        with self.assertRaises(ValueError):
            build_vllm_cmd("m", profile="unknown")

        served_custom = build_vllm_cmd(
            "/tmp/merged-model", profile="gemma4", enable_thinking=False, served_model_name="org/lora-id"
        )
        self.assertEqual(served_custom[2], "/tmp/merged-model")
        self.assertEqual(served_custom[served_custom.index("--served-model-name") + 1], "org/lora-id")

        min_cmd = build_vllm_cmd("mistralai/Ministral-3-14B-Instruct-2512-BF16", profile="ministral3")
        self.assertEqual(min_cmd[min_cmd.index("--tool-call-parser") + 1], "mistral")
        self.assertEqual(min_cmd[min_cmd.index("--config-format") + 1], "hf")
        self.assertEqual(min_cmd[min_cmd.index("--load-format") + 1], "safetensors")
        self.assertEqual(min_cmd[min_cmd.index("--tokenizer-mode") + 1], "hf")
        self.assertNotIn("--chat-template", min_cmd)
        self.assertNotIn("--reasoning-parser", min_cmd)

    def test_modal_eval_lora_merge_key_and_scaling_helpers(self) -> None:
        self.assertEqual(parse_lora_ids(" a/b , c/d ,, "), ["a/b", "c/d"])
        self.assertEqual(parse_lora_ids(""), [])
        lora_merge_src = (_PA_DIR / "lora_merge.py").read_text(encoding="utf-8")
        self.assertNotIn("import modal", lora_merge_src)

        wmap = {
            "model.language_model.layers.0.self_attn.k_proj.weight": "model-00001-of-00002.safetensors",
            "model.language_model.layers.0.mlp.gate_proj.weight": "model-00001-of-00002.safetensors",
            "backbone.layers.0.mixer.in_proj.weight": "model-00001-of-00004.safetensors",
            "backbone.layers.1.mixer.gate.e_score_correction_bias": "model-00002-of-00004.safetensors",
            "language_model.model.layers.0.self_attn.q_proj.weight": "model-00001-of-00006.safetensors",
            "language_model.model.layers.0.mlp.gate_proj.weight": "model-00001-of-00006.safetensors",
        }
        self.assertEqual(
            resolve_lora_target_key(
                "base_model.model.model.language_model.layers.0.self_attn.k_proj.lora_A.weight", wmap
            ),
            "model.language_model.layers.0.self_attn.k_proj.weight",
        )
        self.assertEqual(
            resolve_lora_target_key(
                "base_model.model.model.layers.0.self_attn.k_proj.lora_A.weight", wmap
            ),
            "model.language_model.layers.0.self_attn.k_proj.weight",
        )
        self.assertEqual(
            resolve_lora_target_key(
                "base_model.model.model.language_model.layers.0.mlp.gate_proj.lora_B.weight", wmap
            ),
            "model.language_model.layers.0.mlp.gate_proj.weight",
        )
        self.assertEqual(
            resolve_lora_target_key(
                "base_model.model.model.language_model.layers.0.self_attn.q_proj.lora_A.weight", wmap
            ),
            "language_model.model.layers.0.self_attn.q_proj.weight",
        )
        self.assertEqual(
            resolve_lora_target_key(
                "base_model.model.language_model.layers.0.mlp.gate_proj.lora_B.weight", wmap
            ),
            "language_model.model.layers.0.mlp.gate_proj.weight",
        )
        self.assertEqual(
            resolve_lora_target_key("base_model.model.model.layers.0.mixer.in_proj.lora_B.weight", wmap),
            "backbone.layers.0.mixer.in_proj.weight",
        )
        with self.assertRaises(ValueError):
            resolve_lora_target_key("base_model.model.model.layers.99.mixer.in_proj.lora_A.weight", wmap)

        self.assertEqual(
            resolve_balancing_bias_key("base_model.model.model.layers.1.mixer.gate.e_score_correction_bias", wmap),
            "backbone.layers.1.mixer.gate.e_score_correction_bias",
        )
        self.assertEqual(
            resolve_balancing_bias_key("some.prefix.layers.1.mixer.gate.e_score_correction_bias", wmap),
            "backbone.layers.1.mixer.gate.e_score_correction_bias",
        )
        with self.assertRaises(ValueError):
            resolve_balancing_bias_key("layers.99.mixer.gate.e_score_correction_bias", wmap)

        self.assertAlmostEqual(compute_lora_scaling({"r": 32, "lora_alpha": 64}, "layers.0"), 2.0)
        self.assertAlmostEqual(
            compute_lora_scaling({"r": 16, "lora_alpha": 32, "use_rslora": True}, "layers.0"), 8.0
        )
        self.assertAlmostEqual(
            compute_lora_scaling(
                {"r": 32, "lora_alpha": 64, "alpha_pattern": {".*in_proj": 128}},
                "model.layers.0.mixer.in_proj",
            ),
            4.0,
        )
        with self.assertRaises(ValueError):
            compute_lora_scaling({"r": 32, "lora_alpha": 64, "use_dora": True}, "layers.0")

    def test_simulator_handles_malformed_tool_arguments_gracefully(self) -> None:
        ep = generate_episodes(101, 4, split="train", surface="chat")[0]
        sim = PersonalAssistantSimulator(ep["world"], surface="chat")

        out_period = json.loads(sim.call("list_calendar_events", {"period": "this_year"}))
        self.assertIn("error", out_period)
        self.assertIn("list_calendar_events", out_period["error"])

        out_missing = json.loads(sim.call("check_calendar_interval", {}))
        self.assertIn("error", out_missing)

        out_attr = json.loads(sim.call("search_contacts", {"query": 123}))
        self.assertIn("error", out_attr)

        out_limit = json.loads(sim.call("list_calendar_events", {"limit": "abc"}))
        self.assertIn("error", out_limit)

        self.assertEqual(len(sim.call_log), 4)

    def test_load_halo_validation_tokenizer_bypasses_mistral_common(self) -> None:
        import sys
        import types
        from competition.personal_assistant.modal_grpo_rollout import _load_halo_validation_tokenizer

        class MistralCommonBackend:
            pass

        class Qwen2TokenizerFast:
            pass

        mistral_tok = MistralCommonBackend()
        fast_tok = Qwen2TokenizerFast()
        fallback_tok = object()

        auto_calls: list[tuple[str, str | None]] = []
        tb_calls: list[tuple[str, str | None]] = []

        class FakeAutoTokenizer:
            @staticmethod
            def from_pretrained(model_id: str, token: str | None = None):
                auto_calls.append((model_id, token))
                return mistral_tok if "Ministral" in model_id else fast_tok

        class FakeTokenizersBackend:
            @staticmethod
            def from_pretrained(model_id: str, token: str | None = None):
                tb_calls.append((model_id, token))
                return fallback_tok

        fake_tf = types.SimpleNamespace(
            AutoTokenizer=FakeAutoTokenizer,
            TokenizersBackend=FakeTokenizersBackend,
        )
        with mock.patch.dict(sys.modules, {"transformers": fake_tf}):
            res_min = _load_halo_validation_tokenizer("mistralai/Ministral-3-14B", token="t1")
            res_qwen = _load_halo_validation_tokenizer("Qwen/Qwen3.5-4B", token="t2")

        self.assertIs(res_min, fallback_tok)
        self.assertIs(res_qwen, fast_tok)
        self.assertEqual(
            auto_calls,
            [("mistralai/Ministral-3-14B", "t1"), ("Qwen/Qwen3.5-4B", "t2")],
        )
        self.assertEqual(tb_calls, [("mistralai/Ministral-3-14B", "t1")])


if __name__ == "__main__":
    unittest.main()
