#!/usr/bin/env python3
"""Launch Halo Async Environmental GRPO with personal_assistant environments registered."""

from halo.entrypoints.script import with_distributed_teardown
from scripts.training.grpo.environmental import main as halo_environmental_main

from competition.personal_assistant.halo_env import register_personal_assistant_environment


def main() -> None:
    register_personal_assistant_environment()
    with_distributed_teardown(halo_environmental_main)()


if __name__ == "__main__":
    main()
