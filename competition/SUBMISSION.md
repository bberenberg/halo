# Nemotron personal assistant

## Track

- `ft-nemotron` with `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`
- Team lead: `@bberenberg`
- Public submission branch `ft-nemotron`
- Best-use tracks include modal, baseten, nebius, white-circle, firecrawl

## What changed and why

As Banana’s 32 GB+ hybrid workstation tier (30B total, 3B active), Nemotron was trained with supervised examples across calendar, mail, contacts, notes and tasks to teach the schemas, followed by offline GRPO on good and failed rollouts. The scored checkpoint is `bberenberg/nemotron35-lightning-pa-grpo-v8-lora`.

## Result

Under the original grader, Nemotron scored **41.81% stock and 93.19% tuned**, solving 306, 300 and 297 of 720 tasks stock versus 672, 671 and 670 tuned across three passes. Checking tool arguments, action targets and email drafts retained 40.46% stock and 90.83% tuned.

All three passes per side ran in a single job on one RTX 6000 PRO GPU across the same four splits, with temperature 0, thinking off, context 16384 and concurrency 24. Training used seed 42 on up to two RTX 6000 PRO GPUs for 722 minutes.

## How to reproduce

```bash
bash -lc 'set -euo pipefail; halo launch sft competition/configs/nemotron-3.5-lightning-pa-sft-v7-lora.yaml --nproc 2 --push_to_hub=false --report_to=none; PYTHONPATH=. python3 -m competition.personal_assistant.lora_merge --base-id nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 --lora-id /tmp/out/nemotron35-lightning-pa-sft-v7-lora --out-dir /tmp/sft-merged; halo launch grpo/offline competition/configs/nemotron-3.5-lightning-pa-offline-grpo-v8-lora.yaml --nproc 2 --model_name_or_path=/tmp/sft-merged --push_to_hub=false --report_to=none'
```

Score the pinned checkpoints with the command below. Both commands require access to the model and data repositories.

```bash
PYTHONPATH=. python3 -m competition.personal_assistant.matched_runs --manifest competition/tracks/ft-nemotron/submission.yaml --out /tmp/halo-matched-ft-nemotron --repeats 3 --fresh-run
```

## What it builds on

<https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16> and <https://github.com/whitecircle/halo>

## Limits

Formatting, general knowledge and utility on benign controls remain weak. The data share simulator templates. External scores and policy checks are historical. The post hoc checks are heuristic. Per-run counts, data exclusions and hashes are in `competition/tracks/ft-nemotron/artifacts/trace-audit-v2.json`.

[Interactive writeup](https://huggingface.co/spaces/bberenberg/banana-halo-post-training) · [Walkthrough](https://bberenberg-banana-halo-post-training.static.hf.space/demo.mp4)

## Acknowledgment

- Rules read and accepted by: @bberenberg, 2026-12-02
