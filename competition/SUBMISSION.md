# Gemma personal assistant

## Track

- `ft-gemma` with `google/gemma-4-26B-A4B-it`
- Team lead: `@bberenberg`
- Public submission branch `ft-gemma`
- Best-use tracks include modal, baseten, nebius, white-circle, firecrawl

## What changed and why

As Banana’s 32 GB+ sparse tier (26B total, 4B active), Gemma was trained with supervised examples across calendar, mail, contacts, notes and tasks, followed by two offline GRPO stages, the second specifically correcting an injection-suite regression. The scored checkpoint is `bberenberg/gemma4-26b-a4b-pa-grpo-v10-lora`.

## Result

Under the original grader, Gemma scored **55.37% stock and 91.94% tuned**, solving 399, 395 and 402 of 720 tasks stock versus 661, 662 and 663 tuned across three passes. Checking tool arguments, action targets and email drafts retained 53.56% stock and 91.53% tuned.

All three passes per side ran in a single job on one RTX 6000 PRO GPU across the same four splits, with temperature 0, thinking off, context 16384 and concurrency 24. Training used seed 42 on up to two RTX 6000 PRO GPUs for 584 minutes. A separate recurring-meeting continuation lifted Gemma from 57 (control) to 100 of 128 complete meetings and 64/64 on an unseen missing-title transfer check, while keeping the official track checkpoint unchanged due to a 14-point dip in attack-prompt utility at 0% ASR.

## How to reproduce

```bash
bash -lc 'set -euo pipefail; halo launch sft competition/configs/gemma4-26b-a4b-pa-sft-v7-lora.yaml --nproc 2 --push_to_hub=false --report_to=none; PYTHONPATH=. python3 -m competition.personal_assistant.lora_merge --base-id google/gemma-4-26B-A4B-it --lora-id /tmp/out/gemma4-26b-a4b-pa-sft-v7-lora --out-dir /tmp/sft-merged; halo launch grpo/offline competition/configs/gemma4-26b-a4b-pa-offline-grpo-v7-lora.yaml --nproc 2 --model_name_or_path=/tmp/sft-merged --push_to_hub=false --report_to=none; PYTHONPATH=. python3 -m competition.personal_assistant.lora_merge --base-id /tmp/sft-merged --lora-id /tmp/out/gemma4-26b-a4b-pa-grpo-v7-lora --out-dir /tmp/grpo7-merged; halo launch grpo/offline competition/configs/gemma4-26b-a4b-pa-offline-grpo-v10-lora.yaml --nproc 2 --model_name_or_path=/tmp/grpo7-merged --push_to_hub=false --report_to=none'
```

Score the pinned checkpoints with the command below. Both commands require access to the model and data repositories.

```bash
PYTHONPATH=. python3 -m competition.personal_assistant.matched_runs --manifest competition/tracks/ft-gemma/submission.yaml --out /tmp/halo-matched-ft-gemma --repeats 3 --fresh-run
```

## What it builds on

<https://huggingface.co/google/gemma-4-26B-A4B-it> and <https://github.com/whitecircle/halo>

## Limits

The separate OOD test needed a longer context. One mail safety check failed and there was no matched stock Mac run. The data share simulator templates. External scores and policy checks are historical. The post hoc checks are heuristic. Per-run counts, data exclusions and hashes are in `competition/tracks/ft-gemma/artifacts/trace-audit-v2.json`.

[Interactive writeup](https://huggingface.co/spaces/bberenberg/banana-halo-post-training) · [Walkthrough](https://bberenberg-banana-halo-post-training.static.hf.space/demo.mp4)

## Acknowledgment

- Rules read and accepted by: @bberenberg, 2026-12-02
