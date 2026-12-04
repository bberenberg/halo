#!/usr/bin/env python3
"""Environmental GRPO launcher registering PersonalAssistantEnv flavors before running Halo's trainer."""

from __future__ import annotations

from pathlib import Path
import sys

_REPO_ROOT = Path(__file__).resolve().parents[2]
if str(_REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(_REPO_ROOT))

from competition.personal_assistant.halo_env import register_personal_assistant_environment
from halo.entrypoints.script import with_distributed_teardown
from scripts.training.grpo.environmental import main

register_personal_assistant_environment(override=True)

if __name__ == "__main__":
    with_distributed_teardown(main)()
