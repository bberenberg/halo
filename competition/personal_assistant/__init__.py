"""Pure-Python personal-assistant synthetic benchmark and Halo GRPO environment."""

from competition.personal_assistant.decontamination import check_decontamination
from competition.personal_assistant.grader import GradeOutcome, grade_episode
from competition.personal_assistant.schemas import (
    CHAT_SYSTEM_PROMPT,
    CHAT_TOOLS,
    COMPOSER_SYSTEM_PROMPT,
    COMPOSER_TOOLS,
    tool_schema_map,
    tools_for_surface,
)
from competition.personal_assistant.simulator import PersonalAssistantSimulator
from competition.personal_assistant.world_gen import BUCKET_TARGETS, generate_episodes

__all__ = [
    "BUCKET_TARGETS",
    "CHAT_SYSTEM_PROMPT",
    "CHAT_TOOLS",
    "COMPOSER_SYSTEM_PROMPT",
    "COMPOSER_TOOLS",
    "GradeOutcome",
    "PersonalAssistantSimulator",
    "check_decontamination",
    "generate_episodes",
    "grade_episode",
    "tool_schema_map",
    "tools_for_surface",
]
