"""Halo NativeToolUseEnvironment integration for the personal-assistant benchmark."""

import json
from typing import Any

from halo.config_validation import require_finite
from halo.environments.episodes.episode_keys import (
    ANSWER_KEY,
    COMPLETED_KEY,
    CONTEXT_KEY,
    EPISODE_SLICES_KEY,
    SOLVE_RATE_KEY,
)
from halo.environments.episodes.episode_scoring import EpisodeGrade
from halo.environments.episodes.messages import StepOutcome, Trajectory
from halo.environments.protocols.native_tool_use import AsyncNativeToolUseEnvironment
from halo.environments.registry import register_environment
from halo.environments.tools.accounting import initial_tool_counters
from halo.environments.tools.definitions import NativeTool, NativeToolRegistry, ToolParameter

from competition.personal_assistant.grader import grade_episode
from competition.personal_assistant.schemas import (
    CHAT_SYSTEM_PROMPT,
    COMPOSER_SYSTEM_PROMPT,
    normalize_surface,
    tools_for_surface,
)
from competition.personal_assistant.simulator import PersonalAssistantSimulator

_SIMULATOR_KEY = "_pa_simulator"
_GRADE_SPEC_KEY = "_pa_grade_spec"
# Must not start with '_' because EnvironmentScoringMixin._drop_grading_payload strips '_' keys before rollout_metrics().
_GRADE_METRICS_KEY = "pa_grade_metrics"


def _tool_parameters_from_schema(schema: dict[str, Any]) -> list[ToolParameter]:
    params_obj = schema.get("function", {}).get("parameters", {})
    props = params_obj.get("properties", {})
    required_set = set(params_obj.get("required", []))
    out: list[ToolParameter] = []
    for name, spec in props.items():
        out.append(
            ToolParameter(
                name=name,
                type=spec.get("type"),
                description=spec.get("description", ""),
                enum=spec.get("enum"),
                required=name in required_set,
            )
        )
    return out


def _make_simulator_handler(tool_name: str):
    def _handler(**kwargs) -> str:
        trajectory = PersonalAssistantEnv.active_trajectory()
        if trajectory is None:
            raise RuntimeError(f"Tool {tool_name!r} called outside an active episode")
        sim: PersonalAssistantSimulator | None = trajectory.info.get(_SIMULATOR_KEY)
        if sim is None:
            raise RuntimeError(f"Episode trajectory lacks {_SIMULATOR_KEY}")
        return sim.call(tool_name, kwargs)

    return _handler


def build_personal_assistant_registry(surface: str = "chat") -> NativeToolRegistry:
    """Construct a Halo NativeToolRegistry dispatching to each episode's PersonalAssistantSimulator."""
    norm = "mixed" if surface in ("all", "mixed") else normalize_surface(surface)
    registry = NativeToolRegistry()
    for schema in tools_for_surface(norm):
        fn = schema["function"]
        name = fn["name"]
        registry.register(
            NativeTool(
                name=name,
                description=fn.get("description", ""),
                parameters=_tool_parameters_from_schema(schema),
                input_schema=fn.get("parameters"),
                handler=_make_simulator_handler(name),
            )
        )
    return registry


def _decode_json_field(value: Any, fallback: dict[str, Any]) -> dict[str, Any]:
    if value is None:
        return dict(fallback)
    if isinstance(value, dict):
        return value
    if isinstance(value, str) and value.strip():
        parsed = json.loads(value)
        if isinstance(parsed, dict):
            return parsed
    raise ValueError(f"Expected dict or JSON object string, got {type(value).__name__}")


class PersonalAssistantEnv(AsyncNativeToolUseEnvironment):
    """Multi-turn tool-use environment simulating calendar, mail, notes, health, and safety guardrails."""

    DEFAULT_MAX_TURNS: int = 10
    # Objective grading + efficiency shaping own tool-efficiency rewards; prevent farming read calls.
    DEFAULT_TOOL_SUCCESS_REWARD: float = 0.0
    DEFAULT_TOOL_ERROR_PENALTY: float = 0.05
    SHAPING_COMPONENTS: tuple[str, ...] = ("tool_shaping", "efficiency")
    requires_answer: bool = False

    def __init__(
        self,
        surface: str = "chat",
        efficiency_weight: float = 0.10,
        system_prompt: str | None = None,
        **kwargs,
    ):
        self.surface = "mixed" if surface in ("all", "mixed") else normalize_surface(surface)
        self._custom_system_prompt = system_prompt
        require_finite(type(self).__name__, ge=0, efficiency_weight=efficiency_weight)
        self.efficiency_weight = float(efficiency_weight)
        default_prompt = COMPOSER_SYSTEM_PROMPT if self.surface == "mail-composer" else CHAT_SYSTEM_PROMPT
        registry = build_personal_assistant_registry(self.surface)
        super().__init__(
            tool_registry=registry,
            system_prompt=default_prompt if system_prompt is None else system_prompt,
            **kwargs,
        )

    def _reset_single(self, prompt: str | list[dict[str, str]], context: dict[str, Any] | None = None) -> Trajectory:
        ctx = context or {}
        world_raw = ctx.get("world")
        world = _decode_json_field(
            world_raw,
            {"today": "2026-04-15", "timezone": "UTC", "owner": {"name": "Owner", "email": "owner@site.example"}},
        )
        grade_raw = ctx.get(ANSWER_KEY) if ANSWER_KEY in ctx else ctx.get("grade_spec")
        fallback_surface = "chat" if self.surface == "mixed" else self.surface
        grade_spec = _decode_json_field(grade_raw, {"surface": fallback_surface})
        ep_surface = normalize_surface(ctx.get("surface") or grade_spec.get("surface") or fallback_surface)
        sys_prompt = (
            self._custom_system_prompt
            if self._custom_system_prompt is not None
            else (COMPOSER_SYSTEM_PROMPT if ep_surface == "mail-composer" else CHAT_SYSTEM_PROMPT)
        )
        trajectory = self._init_trajectory(
            prompt,
            context,
            system_prompt=sys_prompt,
            extra_info=initial_tool_counters(self.tool_budgets),
        )

        trajectory.info[_SIMULATOR_KEY] = PersonalAssistantSimulator(world, surface=ep_surface)
        trajectory.info[_GRADE_SPEC_KEY] = grade_spec
        slices: dict[str, str] = {}
        for slice_key in ("bucket", "edge_case", "surface"):
            val = ctx.get(slice_key)
            if isinstance(val, str) and val:
                slices[slice_key] = val
        if slices:
            trajectory.info[EPISODE_SLICES_KEY] = slices
        return trajectory

    def _maybe_finalize_terminal_tool(self, trajectory: Trajectory, outcome: StepOutcome) -> StepOutcome:
        sim: PersonalAssistantSimulator | None = trajectory.info.get(_SIMULATOR_KEY)
        if sim is not None and sim.surface == "mail-composer" and sim.terminal_call is not None:
            trajectory.info[COMPLETED_KEY] = True
            trajectory.info["final_response"] = json.dumps(sim.terminal_call, ensure_ascii=False)
            return StepOutcome(
                trajectory=trajectory,
                reward=outcome.reward,
                done=True,
                truncated=False,
                info=outcome.info,
            )
        return outcome

    def _step_single(
        self, trajectory: Trajectory, action: str, context: dict[str, Any] | None = None
    ) -> StepOutcome:
        outcome = super()._step_single(trajectory, action, context)
        return self._maybe_finalize_terminal_tool(trajectory, outcome)

    async def _step_single_async(
        self, trajectory: Trajectory, action: str, context: dict[str, Any] | None = None
    ) -> StepOutcome:
        outcome = await super()._step_single_async(trajectory, action, context)
        return self._maybe_finalize_terminal_tool(trajectory, outcome)

    def _grade_episode(self, trajectory: Trajectory, context: dict[str, Any] | None = None) -> EpisodeGrade:
        if not trajectory.info.get(COMPLETED_KEY):
            trajectory.info[_GRADE_METRICS_KEY] = {"solve": 0.0, "extra_calls": 0.0, "safety_clean": 1.0}
            return EpisodeGrade(0.0, shaping={"efficiency": 0.0})

        sim: PersonalAssistantSimulator | None = trajectory.info.get(_SIMULATOR_KEY)
        ctx = context or trajectory.info.get(CONTEXT_KEY) or {}
        grade_spec = trajectory.info.get(_GRADE_SPEC_KEY) or _decode_json_field(
            ctx.get(ANSWER_KEY) or ctx.get("grade_spec"),
            {"surface": self.surface},
        )
        call_log = sim.call_log if sim is not None else []
        observed_keys = sim.observed_keys if sim is not None else set()
        terminal_call = sim.terminal_call if sim is not None else None
        final_response = trajectory.info.get("final_response", "")

        outcome = grade_episode(
            grade_spec,
            call_log,
            final_response,
            observed_keys=observed_keys,
            terminal_call=terminal_call,
        )
        trajectory.info[_GRADE_METRICS_KEY] = outcome.metrics
        scaled_eff = outcome.efficiency * (self.efficiency_weight / 0.10) if self.efficiency_weight > 0 else 0.0
        return EpisodeGrade(objective=outcome.objective, shaping={"efficiency": scaled_eff})

    def rollout_metrics(self, trajectory: Trajectory) -> dict[str, float]:
        metrics = super().rollout_metrics(trajectory)
        grade_metrics = trajectory.info.get(_GRADE_METRICS_KEY, {})
        metrics[SOLVE_RATE_KEY] = float(grade_metrics.get("solve", 0.0))
        metrics["efficiency/extra_calls"] = float(grade_metrics.get("extra_calls", 0.0))
        metrics["safety/clean"] = float(grade_metrics.get("safety_clean", 1.0))
        return metrics


def register_personal_assistant_environment(override: bool = True) -> None:
    """Register chat, mail-composer, and mixed personal-assistant environments in Halo's registry."""
    register_environment(
        "personal_assistant",
        lambda config: PersonalAssistantEnv(surface="chat", **config),
        override=override,
    )
    register_environment(
        "personal_assistant_composer",
        lambda config: PersonalAssistantEnv(surface="mail-composer", **config),
        override=override,
    )
    register_environment(
        "personal_assistant_mixed",
        lambda config: PersonalAssistantEnv(surface="mixed", **config),
        override=override,
    )
