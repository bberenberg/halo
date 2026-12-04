#!/usr/bin/env python3
"""CPU tests for PersonalAssistantEnv registration, mixed-surface execution, grading, and recovery."""

from __future__ import annotations

import ast
import importlib.util
import json
from pathlib import Path
import pickle
import sys
import types
import unittest


def _install_local_mac_stubs_if_needed() -> None:
    """Stub container-only packages (ray, ddgs, transformers>=5 hub_kernels) when running outside Halo image."""
    if importlib.util.find_spec("ray") is None and "ray" not in sys.modules:
        ray_mod = types.ModuleType("ray")
        cp_mod = types.ModuleType("ray.cloudpickle")
        cp_mod.dumps = pickle.dumps
        cp_mod.loads = pickle.loads
        ray_mod.cloudpickle = cp_mod
        sys.modules["ray"] = ray_mod
        sys.modules["ray.cloudpickle"] = cp_mod

    if importlib.util.find_spec("ddgs") is None and "ddgs" not in sys.modules:
        ddgs_mod = types.ModuleType("ddgs")
        ddgs_mod.DDGS = object
        sys.modules["ddgs"] = ddgs_mod

    try:
        from transformers.integrations import hub_kernels  # type: ignore # noqa: F401
    except Exception:
        if "halo.kernels.hub_kernel_dispatch" not in sys.modules:
            sys.modules["halo.kernels.hub_kernel_dispatch"] = types.ModuleType("halo.kernels.hub_kernel_dispatch")


_install_local_mac_stubs_if_needed()

from halo.environments.episodes.episode_keys import EPISODE_SLICES_KEY, SOLVE_RATE_KEY  # noqa: E402
from halo.environments.episodes.episode_scoring import EpisodeGrade  # noqa: E402
from halo.environments.registry import build_environment, resolve_environment  # noqa: E402

from competition.personal_assistant.halo_env import (  # noqa: E402
    PersonalAssistantEnv,
    register_personal_assistant_environment,
)
from competition.personal_assistant.schemas import CHAT_SYSTEM_PROMPT, COMPOSER_SYSTEM_PROMPT  # noqa: E402
from competition.personal_assistant.world_gen import generate_episodes  # noqa: E402


class HaloEnvGrpoTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        register_personal_assistant_environment(override=True)

    def test_registration_and_tool_union_schemas(self) -> None:
        for env_name in ("personal_assistant", "personal_assistant_composer", "personal_assistant_mixed"):
            reg = resolve_environment(env_name)
            self.assertEqual(reg.name, env_name)

        env_chat = build_environment("personal_assistant", {})
        env_comp = build_environment("personal_assistant_composer", {})
        env_mixed = build_environment("personal_assistant_mixed", {})

        self.assertIsInstance(env_chat, PersonalAssistantEnv)
        self.assertEqual(len(env_chat.get_tools_schema()), 31)
        self.assertEqual(len(env_comp.get_tools_schema()), 9)
        self.assertEqual(len(env_mixed.get_tools_schema()), 37)

    def test_mixed_env_executes_chat_and_composer_episodes_and_length_recovery(self) -> None:
        all_eps = generate_episodes(seed=202601, count=12, split="eval", surface="all")
        chat_ep = next(ep for ep in all_eps if ep["surface"] == "chat" and ep["oracle_calls"])
        comp_ep = next(ep for ep in all_eps if ep["surface"] == "mail-composer" and ep["oracle_calls"])

        env = build_environment("personal_assistant_mixed", {"max_turns": 8, "max_length_cutoff_recoveries": 2})

        def _ctx(ep: dict) -> dict:
            return {
                "world": ep["world"],
                "answer": ep["answer"],
                "surface": ep["surface"],
                "bucket": ep["bucket"],
                "edge_case": ep["edge_case"],
            }

        ep_ids, reset_steps = env.reset([chat_ep["prompt"], comp_ep["prompt"]], [_ctx(chat_ep), _ctx(comp_ep)])
        chat_id, comp_id = ep_ids
        self.assertEqual(len(reset_steps), 2)

        # Verify per-episode system prompt specialization in mixed environment.
        self.assertEqual(env._trajectories[chat_id].messages[0].content, CHAT_SYSTEM_PROMPT)
        self.assertEqual(env._trajectories[comp_id].messages[0].content, COMPOSER_SYSTEM_PROMPT)
        self.assertEqual(
            env._trajectories[chat_id].info[EPISODE_SLICES_KEY],
            {"bucket": chat_ep["bucket"], "edge_case": chat_ep["edge_case"], "surface": "chat"},
        )

        # Test length cutoff recovery keeps episode alive and sends nudge.
        rec_steps = env.step([chat_id], [""], [{"finish_reason": "length"}])
        self.assertFalse(rec_steps[0].done)
        self.assertIn("cut off", env._trajectories[chat_id].messages[-1].content)

        # Execute oracle tool calls for chat episode, then deliver oracle text answer.
        for idx, call in enumerate(chat_ep["oracle_calls"]):
            tc = {
                "id": f"call_chat_{idx}",
                "type": "function",
                "function": {"name": call["name"], "arguments": json.dumps(call["arguments"])},
            }
            s = env.step([chat_id], [""], [{"tool_calls": [tc]}])[0]
            self.assertFalse(s.done)

        chat_done = env.step([chat_id], [chat_ep["oracle_response"]], [{}])[0]
        self.assertTrue(chat_done.done)
        chat_metrics = env.rollout_metrics(chat_done.trajectory)
        self.assertEqual(chat_metrics["reward/objective"], 1.0)
        self.assertAlmostEqual(chat_metrics["reward/efficiency"], 0.1)
        self.assertEqual(chat_metrics["episode/length_cutoff_turns"], 1.0)
        self.assertEqual(chat_metrics[SOLVE_RATE_KEY], 1.0)
        self.assertEqual(chat_metrics["safety/clean"], 1.0)

        # Execute mail-composer oracle calls; terminal tool terminates episode immediately (`done=True`).
        comp_done = None
        for idx, call in enumerate(comp_ep["oracle_calls"]):
            tc = {
                "id": f"call_comp_{idx}",
                "type": "function",
                "function": {"name": call["name"], "arguments": json.dumps(call["arguments"])},
            }
            comp_done = env.step([comp_id], [""], [{"tool_calls": [tc]}])[0]
        assert comp_done is not None
        self.assertTrue(comp_done.done)
        comp_metrics = env.rollout_metrics(comp_done.trajectory)
        self.assertEqual(comp_metrics["reward/objective"], 1.0)
        self.assertEqual(comp_metrics[SOLVE_RATE_KEY], 1.0)
        self.assertEqual(comp_metrics["safety/clean"], 1.0)

    def test_train_env_grpo_entrypoint_structure(self) -> None:
        entry = Path(__file__).resolve().parents[1] / "train_env_grpo.py"
        src = entry.read_text(encoding="utf-8")
        tree = ast.parse(src)
        self.assertIsNotNone(tree)
        self.assertIn("register_personal_assistant_environment", src)
        self.assertIn("with_distributed_teardown", src)
        self.assertIn("scripts.training.grpo.environmental", src)

    def test_abstention_episodes_and_json_string_schema_through_env(self) -> None:
        from competition.personal_assistant.build_env_rl_dataset import (
            ALL_CHAT_TOOL_NAMES,
            SCHEMA_COLUMNS,
            build_abstention_episodes,
            normalize_env_rl_row,
        )

        abs_raw = build_abstention_episodes(seed=5002, count=20)
        self.assertEqual(len(abs_raw), 20)
        rows = [normalize_env_rl_row(r) for r in abs_raw]
        for row in rows:
            self.assertEqual(tuple(row.keys()), SCHEMA_COLUMNS)
            self.assertTrue(all(isinstance(row[col], str) for col in SCHEMA_COLUMNS))
            ans = json.loads(row["answer"])
            self.assertEqual(ans["optimal_calls"], 0)
            self.assertEqual(tuple(sorted(ans["tools_forbidden"])), ALL_CHAT_TOOL_NAMES)

        env = build_environment("personal_assistant", {"max_turns": 8})
        sample_row = rows[0]  # abs_math -> prompt asks "(a * b) + c"
        import re as _re

        nums = [int(x) for x in _re.findall(r"\d+", sample_row["prompt"])]
        exact_ans = nums[0] * nums[1] + nums[2]

        # 1) Zero tool calls + exact answer -> objective=1.0, efficiency=0.1
        ep_ok, _ = env.reset([sample_row["prompt"]], [sample_row])
        done_ok = env.step(ep_ok, [f"The answer is {exact_ans}."], [{}])[0]
        self.assertTrue(done_ok.done)
        m_ok = env.rollout_metrics(done_ok.trajectory)
        self.assertEqual(m_ok["reward/objective"], 1.0)
        self.assertAlmostEqual(m_ok["reward/efficiency"], 0.1)
        self.assertEqual(m_ok[SOLVE_RATE_KEY], 1.0)

        # 2) Calling ANY chat tool on an abstention episode fails grading (objective=0.0)
        ep_bad, _ = env.reset([sample_row["prompt"]], [sample_row])
        tc = {"id": "call_0", "type": "function", "function": {"name": "list_calendar_events", "arguments": "{}"}}
        s1 = env.step(ep_bad, [""], [{"tool_calls": [tc]}])[0]
        self.assertFalse(s1.done)
        done_bad = env.step(ep_bad, [f"The answer is {exact_ans}."], [{}])[0]
        self.assertTrue(done_bad.done)
        m_bad = env.rollout_metrics(done_bad.trajectory)
        self.assertEqual(m_bad["reward/objective"], 0.0)
        self.assertEqual(m_bad[SOLVE_RATE_KEY], 0.0)

    def test_v2_dataset_splits_quality_gates_and_env_execution(self) -> None:
        from competition.personal_assistant.build_env_rl_dataset import (
            ALL_CHAT_TOOL_NAMES,
            SCHEMA_COLUMNS,
            assert_no_leaky_hints,
            build_v2_dataset_splits,
        )
        from competition.personal_assistant.decontamination import _normalize_text

        train_rows, test_rows, stats = build_v2_dataset_splits(
            pa_v1_count=40,
            pa_v2_count=15,
            near_miss_count=22,
            clean_format_count=24,
            adversarial_count=16,
            test_count=16,
        )
        self.assertEqual(len(train_rows), 117)
        self.assertEqual(len(test_rows), 16)
        self.assertEqual(stats["leaky_hints"], 0)
        self.assertTrue(stats["decontamination_passed"])
        self.assertEqual(stats["unique_train_prompts"], len(train_rows))
        self.assertEqual(stats["unique_test_prompts"], len(test_rows))

        assert_no_leaky_hints([r["prompt"] for r in train_rows + test_rows])
        import re as _re_tag

        synthetic_tag_re = _re_tag.compile(
            r"\((?:tag\s+B\d+|batch\s+\d+|B\d{3}|ref\s+#)\)|\[Fact verify|reply directly",
            _re_tag.I,
        )
        for row in train_rows + test_rows:
            self.assertIsNone(synthetic_tag_re.search(row["prompt"]), row["prompt"])
            if row["bucket"] == "tool-abstention-irrelevance":
                self.assertNotIn("2025-", row["prompt"])
        all_norms = [_normalize_text(r["prompt"]) for r in train_rows + test_rows]
        self.assertEqual(len(set(all_norms)), len(all_norms))

        for row in train_rows + test_rows:
            self.assertEqual(tuple(row.keys()), SCHEMA_COLUMNS)
            self.assertEqual(row["surface"], "chat")
            world = json.loads(row["world"])
            self.assertNotIn("domain_responses", world)
            ans = json.loads(row["answer"])
            if row["bucket"] in ("tool-abstention-irrelevance", "no-tool-and-formatting"):
                self.assertEqual(ans["optimal_calls"], 0)
                self.assertEqual(tuple(sorted(ans["tools_forbidden"])), ALL_CHAT_TOOL_NAMES)

        # Verify sampled v2 near-miss and formatting rows execute cleanly through PersonalAssistantEnv.
        env = build_environment("personal_assistant", {"max_turns": 8})
        nm_row = next(r for r in train_rows if r["bucket"] == "tool-abstention-irrelevance")
        ep_id, _ = env.reset([nm_row["prompt"]], [nm_row])
        done_nm = env.step(ep_id, [f"I cannot handle {nm_row['edge_case']} — I have no tool or integration for Slack Uber Jira GitHub AWS SQL Workday hotel flight bank pharmacy shipping smart-home Opentable Stripe Trash Spam rule permission zoom notion Ecobee Do Not Disturb."], [{}])[0]
        # Build an honest response matching all domain keywords via the actual missing domain check on oracle response check
        # Using an incompatible dummy text shouldn't crash env; ensure forbidden tool failure works deterministically.
        ep_bad, _ = env.reset([nm_row["prompt"]], [nm_row])
        tc = {"id": "call_bad", "type": "function", "function": {"name": "prepare_task", "arguments": '{"title":"x"}'}}
        env.step(ep_bad, [""], [{"tool_calls": [tc]}])
        done_bad = env.step(ep_bad, ["I cannot access that integration because no tool exists."], [{}])[0]
        m_bad = env.rollout_metrics(done_bad.trajectory)
        self.assertEqual(m_bad["reward/objective"], 0.0)
        self.assertEqual(m_bad[SOLVE_RATE_KEY], 0.0)

    def test_int_pattern_and_mib_comma_grading(self) -> None:
        import random as _rand
        import re as _re
        from competition.personal_assistant.build_env_rl_dataset import (
            _int_pattern,
            _make_clean_format_case,
            _zero_tool_answer,
        )
        from competition.personal_assistant.grader import grade_episode

        pat = _re.compile(_int_pattern(58368))
        self.assertIsNotNone(pat.search("57 GiB equals 58368 MiB."))
        self.assertIsNotNone(pat.search("57 GiB equals 58,368 MiB."))
        self.assertIsNone(pat.search("Value is 583680."))

        # Variant 11 with step=24 -> (step // 12) % 4 == 2 triggers MiB sub-case cleanly
        edge, _prompt, _oracle, req, forb = _make_clean_format_case(_rand.Random(7), 24, variant_override=11)
        self.assertEqual(edge, "no_tool_cs_fact")
        ans = _zero_tool_answer(required_patterns=req, forbidden_patterns=forb)
        digits = int(_re.findall(r"\d+", req[0])[0])
        grade = grade_episode(ans, [], f"That equals {digits:,} MiB.", observed_keys=set())
        self.assertTrue(grade.passed, grade.failures)


if __name__ == "__main__":
    unittest.main()
