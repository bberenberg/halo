# Ministral personal assistant

## Track

- `ft-mistral` with `mistralai/Ministral-3-14B-Instruct-2512-BF16`
- Team lead: `@bberenberg`
- Public submission branch `ft-mistral`
- Best-use tracks include modal, baseten, nebius, white-circle, firecrawl

## What changed and why

As with the other Banana local tiers, we started with supervised tool-use examples across calendar, mail, contacts, notes and tasks to teach the schemas, then ran offline GRPO on good and failed rollouts to sharpen action selection. The scored checkpoint is `bberenberg/ministral3-14b-pa-grpo-v8-lora`.

## Result

Under the original grader, Ministral scored **40.79% stock and 97.73% tuned**, solving 297, 291 and 293 of 720 tasks stock versus 704, 705 and 702 tuned across three passes. Checking tool arguments, action targets and email draft bodies retained 40.23% stock and 97.08% tuned.

All three passes per side ran in a single job on one RTX 6000 PRO GPU across the same four splits, with temperature 0, thinking off, context 16384 and concurrency 24 to measure consistency on fixed tasks. Training used seed 42 on up to two RTX 6000 PRO GPUs for 504 minutes.

### Supplemental tests

We also ran paired free-and-busy calendar checks on one RTX 6000 PRO where both replies had to pass: the original scored 116/144 and the paired continuation 109/144, while moving the only open slot lifted scores from 71/96 to 88/96 and fresh chat dipped from 462/475 to 457/475. Audited majority scores on PA-720 were 699 original versus 691 continuation; a follow-up check found 29 direct disclosures of busy hours that left the strict score unchanged. Checking explicit weekdays against dates left Original at 683 and Paired at 680 of 720. Separately, a recurring-meeting continuation lifted complete meetings from 58 to 79 of 128 but dropped OOD-160 by 9 points, so the original checkpoint stands.

## How to reproduce

```bash
bash -lc 'set -euo pipefail; halo launch sft competition/configs/ministral3-14b-pa-sft-v7-lora.yaml --nproc 1 --push_to_hub=false --report_to=none; PYTHONPATH=. python3 -m competition.personal_assistant.lora_merge --base-id mistralai/Ministral-3-14B-Instruct-2512-BF16 --lora-id /tmp/out/ministral3-14b-pa-sft-v7-lora --out-dir /tmp/sft-merged; halo launch grpo/offline competition/configs/ministral3-14b-pa-offline-grpo-v8-lora.yaml --nproc 2 --model_name_or_path=/tmp/sft-merged --push_to_hub=false --report_to=none'
```

Score the pinned checkpoints with the command below. Both commands require access to the model and data repositories.

```bash
PYTHONPATH=. python3 -m competition.personal_assistant.matched_runs --manifest competition/tracks/ft-mistral/submission.yaml --out /tmp/halo-matched-ft-mistral --repeats 3 --fresh-run
```

See `competition/tracks/ft-mistral/artifacts/calendar-study.json` for all variants and limitations.

## What it builds on

<https://huggingface.co/mistralai/Ministral-3-14B-Instruct-2512-BF16> and <https://github.com/whitecircle/halo>

## Limits

Scores on both general knowledge benchmarks dropped relative to stock. Nine stock episodes lost their original malformed argument text; six recovered under the original grader, whereas the stricter audit flags all nine. Training and test splits share simulator templates, external scores and policy checks are historical, and the post hoc checks are heuristic. Per-run counts, exclusions and hashes live in `competition/tracks/ft-mistral/artifacts/trace-audit-v2.json`.

[Interactive writeup](https://huggingface.co/spaces/bberenberg/banana-halo-post-training) · [Walkthrough](https://bberenberg-banana-halo-post-training.static.hf.space/demo.mp4)

## Acknowledgment

- Rules read and accepted by: @bberenberg, 2026-12-02
