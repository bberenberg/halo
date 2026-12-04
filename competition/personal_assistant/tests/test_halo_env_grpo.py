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


if __name__ == "__main__":
    unittest.main()
