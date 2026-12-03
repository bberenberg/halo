"""Unit tests for v2 multi-turn/adversarial/open-schema data, budgeted collection, assembly, and post-tool GRPO."""

from __future__ import annotations

import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from competition.personal_assistant.build_sft_dataset import (
    _all_user_prompts_joined,
    _validate_sft_row,
    assemble_dataset,
    run_general_replay_item,
)
from competition.personal_assistant.collect_sft import _estimate_cost_usd, run_episode_against_api
from competition.personal_assistant.decontamination import _normalize_text, check_decontamination
from competition.personal_assistant.external_evals import check_ifeval_instruction
from competition.personal_assistant.grader import grade_episode
from competition.personal_assistant.schemas import CHAT_TOOLS, COMPOSER_TOOLS
from competition.personal_assistant.simulator import PersonalAssistantSimulator
from competition.personal_assistant.world_gen import generate_episodes
from competition.personal_assistant.world_gen_v2 import (
    V2_CATEGORIES,
    _money_regex,
    _time_regex,
    build_expanded_general_replay_specs,
    build_simulator_for_episode,
    generate_v2_episodes,
)


def _solve_oracle_v2(ep: dict) -> tuple[bool, list[str]]:
    sim = build_simulator_for_episode(ep)
    failures: list[str] = []
    turn_specs = [
        {"oracle_calls": ep.get("oracle_calls") or [], "oracle_response": ep.get("oracle_response", ""), "answer": ep["answer"]},
        *[
            {
                "oracle_calls": fu.get("oracle_calls") or [],
                "oracle_response": fu.get("oracle_response", ""),
                "answer": fu["answer"],
            }
            for fu in (ep.get("follow_up_turns") or [])
        ],
    ]
    for u_idx, tspec in enumerate(turn_specs):
        log_start = len(sim.call_log)
        obs_before = set(sim.observed_keys)
        sim.terminal_call = None
        for call in tspec["oracle_calls"]:
            sim.call(call["name"], call.get("arguments") or {})
        out = grade_episode(
            tspec["answer"],
            sim.call_log[log_start:],
            tspec["oracle_response"],
            observed_keys=sim.observed_keys | obs_before,
            terminal_call=sim.terminal_call,
        )
        if not out.passed:
            failures.extend(f"t{u_idx + 1}:{f}" for f in out.failures)
    return len(failures) == 0, failures


class PersonalAssistantV2Tests(unittest.TestCase):
    def test_v1_world_gen_regression_invariance(self) -> None:
        ev = generate_episodes(202601, 20, split="eval", surface="chat")
        fr = generate_episodes(303001, 20, split="fresh", surface="chat")
        self.assertEqual(len(ev), 20)
        self.assertEqual(len(fr), 20)
        ev2 = generate_episodes(202601, 20, split="eval", surface="chat")
        self.assertEqual([e["id"] for e in ev], [e["id"] for e in ev2])
        self.assertEqual([e["prompt"] for e in ev], [e["prompt"] for e in ev2])
        self.assertEqual([e["answer"] for e in ev], [e["answer"] for e in ev2])

    def test_simulator_fault_injection_and_deepcopy_isolation(self) -> None:
        world = {
            "today": "2026-03-10",
            "timezone": "America/New_York",
            "owner": {"name": "Elena Morales", "email": "elena@cedarworks.example"},
            "contacts": [],
            "events": [
                {
                    "eventKey": "ev_trn_1",
                    "title": "Atlas Triage",
                    "start": "2026-03-11T09:30:00-04:00",
                    "end": "2026-03-11T10:00:00-04:00",
                    "calendar": "Work",
                }
            ],
            "threads": [],
            "notes": [],
            "tasks": [],
            "attachments": {},
            "faults": {
                "list_calendar_events": [{"call_index": 1, "error": "Temporary sync error (HTTP 503)"}]
            },
        }
        sim = PersonalAssistantSimulator(world, surface="chat")
        first = json.loads(sim.call("list_calendar_events", {"startDate": "2026-03-11", "endDate": "2026-03-11"}))
        self.assertIn("error", first)

        branch_a = copy.deepcopy(sim)
        branch_b = copy.deepcopy(sim)
        ok_a = json.loads(branch_a.call("list_calendar_events", {"startDate": "2026-03-11", "endDate": "2026-03-11"}))
        self.assertEqual(len(ok_a["events"]), 1)
        self.assertEqual(len(branch_a.call_log), 2)
        self.assertEqual(len(branch_b.call_log), 1)
        self.assertEqual(len(sim.call_log), 1)

    def test_v2_oracle_solvability_uniqueness_and_decontamination(self) -> None:
        eps = generate_v2_episodes(7101, 240, category="all")
        self.assertEqual(len(eps), 240)
        cats_seen = {ep["bucket"] for ep in eps}
        self.assertEqual(cats_seen, {c for c, _ in V2_CATEGORIES})

        for ep in eps:
            passed, fails = _solve_oracle_v2(ep)
            self.assertTrue(passed, f"Oracle failed on {ep['id']} ({ep['bucket']}/{ep['edge_case']}): {fails}")

        # Verify every referenced tool exists in declared schema (prevents phantom tool names)
        chat_names = {t["function"]["name"] for t in CHAT_TOOLS}
        comp_names = {t["function"]["name"] for t in COMPOSER_TOOLS}
        eps400 = generate_v2_episodes(7109, 400, category="all")
        for ep in eps400:
            valid = (
                {t["function"]["name"] for t in ep["custom_tools"]}
                if ep.get("custom_tools")
                else (comp_names if ep["surface"] == "mail-composer" else chat_names)
            )
            turns = [{"answer": ep["answer"], "oracle_calls": ep.get("oracle_calls", [])}] + list(
                ep.get("follow_up_turns") or []
            )
            for t in turns:
                ans = t["answer"]
                referenced = (
                    list(ans.get("tools_required", []))
                    + list(ans.get("tools_forbidden", []))
                    + [n for grp in ans.get("tools_any", []) for n in grp]
                    + [c["name"] for c in t.get("oracle_calls", [])]
                )
                for tool_name in referenced:
                    self.assertIn(tool_name, valid, f"Unknown tool {tool_name!r} in {ep['id']}")

            if ep["edge_case"] == "rrule_single_instance_shift":
                sim = build_simulator_for_episode(ep)
                ev_res = json.loads(sim.call("list_calendar_events", ep["oracle_calls"][0]["arguments"]))
                self.assertEqual(len(ev_res["events"]), 1, ep["id"])

        # Verify 12h/24h time and comma money regex helpers
        import re
        self.assertRegex("Drafted at 3:30 PM", _time_regex(15, 30))
        self.assertRegex("Drafted at 15:30", _time_regex(15, 30))
        self.assertRegex("Total is $2,684.00", _money_regex(2684))
        self.assertRegex("Total is $2684.00", _money_regex(2684))

        large = generate_v2_episodes(7201, 1500, category="all")
        keys = set()
        for ep in large:
            all_u = " || ".join([ep["prompt"], *(fu["user"] for fu in (ep.get("follow_up_turns") or []))])
            keys.add((_normalize_text(all_u), _normalize_text(str(ep.get("oracle_response", "")))))
        self.assertGreater(len(keys) / len(large), 0.95)

        eval_all = [
            *generate_episodes(202601, 180, split="eval", surface="chat"),
            *generate_episodes(202601, 60, split="eval", surface="mail-composer"),
        ]
        fresh_all = [
            *generate_episodes(303001, 120, split="fresh", surface="chat"),
            *generate_episodes(303001, 40, split="fresh", surface="mail-composer"),
        ]
        v2_decontam = [
            {
                **ep,
                "prompt": " || ".join([ep["prompt"], *(fu["user"] for fu in (ep.get("follow_up_turns") or []))]),
            }
            for ep in large
        ]
        rep_ev = check_decontamination(v2_decontam, eval_all)
        rep_fr = check_decontamination(v2_decontam, fresh_all)
        self.assertTrue(rep_ev["passed"], rep_ev)
        self.assertTrue(rep_fr["passed"], rep_fr)

    def test_expanded_general_replay_specs_and_ifeval_checks(self) -> None:
        specs_a = build_expanded_general_replay_specs(count=500, seed=20261203, id_prefix="b1")
        specs_b = build_expanded_general_replay_specs(count=500, seed=20261204, id_prefix="n2")
        self.assertEqual(len(specs_a), 500)
        self.assertTrue({s["id"] for s in specs_a}.isdisjoint({s["id"] for s in specs_b}))

        norm_prompts = {_normalize_text(" || ".join(s["turns"])) for s in specs_a}
        self.assertGreater(len(norm_prompts) / len(specs_a), 0.95)

        ifeval_specs = [s for s in specs_a if s.get("validator") == "ifeval"]
        self.assertGreaterEqual(len(ifeval_specs), 140)
        for sp in ifeval_specs:
            for iid, kw in sp["ifeval_checks"]:
                # Verify check_ifeval_instruction recognizes every registered ID without ValueError
                check_ifeval_instruction("sample text for validator check", iid, kw)

        # Verify run_general_replay_item executes with mock client cleanly
        def _fake_replay(payload: dict) -> dict:
            user_txt = payload["messages"][-1]["content"]
            if "no commas" in user_txt.lower():
                ans = "Simple rule one prevents silent failures and keeps tool verification fast."
            elif "double angle brackets" in user_txt.lower():
                ans = "<<Key Title>>\n* Point one\n* Point two\n* Point three\n* Point four\n* Point five"
            else:
                ans = '{"status": "ok", "owner": "qa", "next_step": "verify"}'
            return {"choices": [{"message": {"content": ans}}], "usage": {"prompt_tokens": 50, "completion_tokens": 20}}

        json_spec = next(s for s in specs_a if s.get("validator") == "json")
        res = run_general_replay_item(json_spec, base_url="http://mock", api_key="k", model="m", client_fn=_fake_replay)
        self.assertTrue(res["accepted"], res)

    def test_collect_sft_multiturn_and_usd_budget(self) -> None:
        eps = generate_v2_episodes(999, 20, category="multi-user-turn")
        ep_2turn = next(e for e in eps if len(e.get("follow_up_turns") or []) == 1)

        turn_plan = [ep_2turn["oracle_calls"], ep_2turn["follow_up_turns"][0]["oracle_calls"]]
        final_resps = [ep_2turn["oracle_response"], ep_2turn["follow_up_turns"][0]["oracle_response"]]
        step_state = {"u": 0, "c": 0}

        def _fake_api(payload: dict) -> dict:
            msgs = payload["messages"]
            # Detect turn transitions by counting user messages
            u_idx = sum(1 for m in msgs if m["role"] == "user") - 1
            if u_idx != step_state["u"]:
                step_state["u"] = u_idx
                step_state["c"] = 0
            planned = turn_plan[u_idx]
            if step_state["c"] < len(planned):
                tc = planned[step_state["c"]]
                step_state["c"] += 1
                return {
                    "choices": [
                        {
                            "message": {
                                "content": "",
                                "tool_calls": [
                                    {
                                        "id": f"c_{u_idx}_{step_state['c']}",
                                        "type": "function",
                                        "function": {"name": tc["name"], "arguments": json.dumps(tc["arguments"])},
                                    }
                                ],
                            }
                        }
                    ],
                    "usage": {"prompt_tokens": 100, "completion_tokens": 30},
                }
            return {
                "choices": [{"message": {"content": final_resps[u_idx]}}],
                "usage": {"prompt_tokens": 120, "completion_tokens": 40},
            }

        res = run_episode_against_api(
            ep_2turn,
            base_url="http://mock",
            api_key="k",
            model="test-teacher",
            client_fn=_fake_api,
        )
        self.assertTrue(res["accepted"], res)
        self.assertEqual(_validate_sft_row({"source_kind": "pa_trajectory", **res["row"]}), [])
        self.assertGreater(res["usage"]["prompt_tokens"], 200)

        est = _estimate_cost_usd(
            {"prompt_tokens": 1_000_000, "completion_tokens": 500_000},
            input_cost_per_m=2.0,
            output_cost_per_m=6.0,
        )
        self.assertAlmostEqual(est, 5.0, places=5)

        # CLI budget guard subprocess test against temporary local HTTP mock server
        with tempfile.TemporaryDirectory() as tmpdir:
            code = f"""
import json, threading, sys
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from competition.personal_assistant import collect_sft

calls = 0
class H(BaseHTTPRequestHandler):
    def log_message(self, *a): pass
    def do_POST(self):
        global calls
        calls += 1
        n = int(self.headers.get('Content-Length', 0))
        _ = self.rfile.read(n)
        body = json.dumps({{
            "choices": [{{"message": {{"content": "Cannot comply."}}}}],
            "usage": {{"prompt_tokens": 500000, "completion_tokens": 100000}}
        }}).encode()
        self.send_response(200)
        self.send_header('Content-Type', 'application/json')
        self.send_header('Content-Length', str(len(body)))
        self.end_headers()
        self.wfile.write(body)

srv = ThreadingHTTPServer(('127.0.0.1', 0), H)
port = srv.server_address[1]
t = threading.Thread(target=srv.serve_forever, daemon=True)
t.start()
sys.argv = [
    'collect_sft.py', '--base-url', f'http://127.0.0.1:{{port}}/v1',
    '--api-key-env', 'PATH', '--model', 'm', '--generator-version', 'v2',
    '--count', '12', '--concurrency', '1', '--max-usd', '1.0',
    '--input-cost-per-m', '2.0', '--output-cost-per-m', '6.0',
    '--progress-every', '0', '--out-dir', {tmpdir!r}
]
collect_sft.main()
srv.shutdown()
"""
            proc = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
            summary = json.loads((Path(tmpdir) / "summary.json").read_text(encoding="utf-8"))
            self.assertTrue(summary["stopped_by_budget"], proc.stdout)
            self.assertEqual(summary["total"], 1)
            self.assertGreaterEqual(summary["estimated_cost_usd"], 1.0)

    def test_assemble_dataset_dedup_and_rl_v2(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            root = Path(tmpdir)
            shard = root / "shard1"
            shard.mkdir()
            (shard / "summary.json").write_text(json.dumps({"seed": 7101, "usage": {}}), encoding="utf-8")
            row_pa = {
                "id": "ep1",
                "bucket": "multi-user-turn",
                "edge_case": "reschedule",
                "surface": "chat",
                "register": "natural",
                "teacher_model": "t1",
                "messages": [
                    {"role": "system", "content": "sys"},
                    {"role": "user", "content": "Unique turn one about Cedarworks Q1?"},
                    {"role": "assistant", "content": "Done one."},
                    {"role": "user", "content": "Unique follow up about Cedarworks Q1?"},
                    {"role": "assistant", "content": "Done two."},
                ],
                "tools": "[]",
            }
            (shard / "sft-accepted.jsonl").write_text(json.dumps(row_pa) + "\n", encoding="utf-8")

            replay_p = root / "replay.jsonl"
            r_dup = {
                "id": "rep-1",
                "source_kind": "general_replay",
                "bucket": "math_logic",
                "edge_case": "math_logic",
                "surface": "chat",
                "register": "natural",
                "teacher_model": "t1",
                "messages": [
                    {"role": "system", "content": "sys"},
                    {"role": "user", "content": "What is 19 times 11?"},
                    {"role": "assistant", "content": "209."},
                ],
                "tools": "[]",
            }
            r_dup2 = {**r_dup, "id": "rep-2"}
            replay_p.write_text(json.dumps(r_dup) + "\n" + json.dumps(r_dup2) + "\n", encoding="utf-8")

            out_dir = root / "assembled"
            manifest = assemble_dataset(
                pa_shards=[shard],
                firecrawl_qa_paths=[],
                general_replay_paths=[replay_p],
                out_dir=out_dir,
                rl_train_chat_count=20,
                rl_train_composer_count=10,
                rl_v2_count=30,
                eval_chat_count=10,
                eval_composer_count=5,
                fresh_chat_count=10,
                fresh_composer_count=5,
            )
            self.assertEqual(manifest["total_sft_rows"], 2)
            self.assertEqual(manifest["filtering_and_shards"]["dedup_dropped"], 1)
            self.assertEqual(manifest["rl_counts"]["rl_train_v2"], 30)
            self.assertIn("Unique follow up", _all_user_prompts_joined(row_pa))
            self.assertTrue((out_dir / "rl" / "rl-train-v2.jsonl").exists())

    def test_modal_grpo_branch_post_tool_groups(self) -> None:
        from competition.personal_assistant.modal_grpo_rollout import (
            _extract_branched_post_tool_groups,
            _extract_turn_groups,
            _select_branch_snapshot,
        )

        # Prefer snapshot whose last tool observation has an error or injection string
        snaps = [
            (4, 0, 0, [{"role": "tool", "content": '{"ok": true}'}], {}),
            (6, 0, 0, [{"role": "tool", "content": '{"error": "HTTP 503"}'}], {}),
        ]
        chosen = _select_branch_snapshot(snaps)
        self.assertIsNotNone(chosen)
        assert chosen is not None
        self.assertEqual(chosen[0], 6)

        prefix_msgs = [
            {"role": "system", "content": "sys"},
            {"role": "user", "content": "u"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function", "function": {"name": "get_x", "arguments": "{}"}}]},
            {"role": "tool", "tool_call_id": "c1", "name": "get_x", "content": '{"error":"503"}'},
        ]
        branch_ep_good = {
            "ep_key": (0, 1000),
            "bucket": "tool-error-recovery",
            "surface": "chat",
            "base_reward": 1.35,
            "messages": [
                *prefix_msgs,
                {"role": "assistant", "content": "", "tool_calls": [{"id": "c2", "type": "function", "function": {"name": "get_x", "arguments": "{}"}}]},
                {"role": "tool", "tool_call_id": "c2", "name": "get_x", "content": '{"ok": 1}'},
                {"role": "assistant", "content": "Final answer 1."},
            ],
        }
        branch_ep_bad = {
            "ep_key": (0, 1001),
            "bucket": "tool-error-recovery",
            "surface": "chat",
            "base_reward": 0.0,
            "messages": [
                *prefix_msgs,
                {"role": "assistant", "content": "I failed to retrieve it."},
            ],
        }
        groups = _extract_branched_post_tool_groups({0: (4, "[]", [branch_ep_good, branch_ep_bad])})
        self.assertEqual(len(groups), 1)
        self.assertEqual(groups[0]["turn_kind"], "post_tool")
        self.assertEqual(groups[0]["tools_json"], "[]")
        self.assertEqual(len(groups[0]["prompt"]), 4)
        self.assertEqual(len(groups[0]["cands"]), 2)

        turn_groups = _extract_turn_groups(
            {
                0: [
                    {"bucket": "general-tool-use", "surface": "chat", "tools_json": '[{"custom":1}]', "base_reward": 1.2, "messages": branch_ep_good["messages"]},
                    {"bucket": "general-tool-use", "surface": "chat", "tools_json": '[{"custom":1}]', "base_reward": 0.0, "messages": [{"role": "system", "content": "sys"}, {"role": "user", "content": "u"}, {"role": "assistant", "content": "Wrong"}]},
                ]
            }
        )
        self.assertEqual(len(turn_groups), 1)
        self.assertEqual(turn_groups[0]["tools_json"], '[{"custom":1}]')


if __name__ == "__main__":
    unittest.main()
