# Ministral personal assistant

## Track

- `ft-mistral` with `mistralai/Ministral-3-14B-Instruct-2512-BF16`
- Team lead: `@bberenberg`
- Public submission branch `ft-mistral`
- Best-use tracks include modal, baseten, nebius, white-circle, firecrawl

## What changed and why

We trained Ministral to use calendar, mail, contacts, notes and task tools in a simulator. Supervised examples taught the tool schemas. Offline GRPO used successful and failed rollouts to refine action choices. The scored checkpoint is `bberenberg/ministral3-14b-pa-grpo-v8-lora`.

## Result

The original grader scored **40.79% stock and 97.73% tuned**. Counts out of 720 were 297, 291, 293 stock and 704, 705, 702 tuned. Reviewing tool arguments, action targets and drafts retained 40.23% and 97.08% respectively.

We ran three passes per side in one job on one RTX 6000 PRO GPU, with the same four splits per pass, temperature 0, thinking off, context 16384 and concurrency 24. These measure repeatability on fixed tasks. Training used seed 42 and up to 2 RTX 6000 PRO GPUs for 504 minutes.

### Supplemental tests

On one RTX 6000 PRO we tested identical requests on free and busy calendars. Both replies had to pass. The original scored 116/144 and the paired model 109/144. When the only opening moved, scores rose from 71/96 to 88/96. Fresh chat fell from 462/475 to 457/475. At least two audited passes per task on PA-720 gave 699 for the original and 691 for the paired continuation. A follow-up check identified 29 direct disclosures of busy hours. Reclassifying these replies left the strict result unchanged. We kept the original checkpoint. After a Mac failure we checked explicit weekdays against dates. Excluding conflicts left Original and Paired at 683, 680 of 720 by majority. The original scores stand.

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

Performance on both general knowledge tests declined. Nine stock episodes lost the original malformed argument text. Six recovered and passed the original grader. The stricter review flags all nine. The data share simulator templates. External scores and policy checks are historical. The post hoc checks are heuristic. Per-run counts, data exclusions and hashes are in `competition/tracks/ft-mistral/artifacts/trace-audit-v2.json`.

[Interactive writeup](https://huggingface.co/spaces/bberenberg/banana-halo-post-training) · [Walkthrough](https://bberenberg-banana-halo-post-training.static.hf.space/demo.mp4)

## Acknowledgment

- Rules read and accepted by: @bberenberg, 2026-12-02
