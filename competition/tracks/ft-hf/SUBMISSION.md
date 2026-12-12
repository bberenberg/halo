# Qwen personal assistant

## Track

- `ft-hf` with `Qwen/Qwen3.5-4B`
- Team lead: `@bberenberg`
- Planned public branch `ft-hf` (private draft)
- Best-use tracks include modal, baseten, nebius, white-circle, firecrawl

## What changed and why

We trained Qwen to use calendar, mail, contacts, notes and task tools in a simulator. Supervised examples taught the tool schemas. Offline GRPO used successful and failed rollouts to refine action choices. The scored checkpoint is `bberenberg/qwen35-4b-pa-grpo-v7-lora`.

## Result

The original grader scored **50.69% stock and 96.44% tuned**. Counts out of 720 were 366, 367, 362 stock and 695, 694, 694 tuned. Reviewing tool arguments, action targets and drafts retained 50.05% and 92.92% respectively.

We timed three passes per side on one RTX 6000 PRO using the unmodified competition image. The same 720 tasks ran at temperature 0, thinking off, context 16384 and concurrency 24. The comparison took 16 minutes and 2 seconds with pinned adapter and dataset files staged locally. Training used seed 42 and up to 4 L40S GPUs for 206 minutes.

### Supplemental tests

We asked the same question with a free calendar and a busy one. Both answers had to be correct. A separate Qwen model trained on more verified examples improved from 73 to 142 of 144 pairs versus the scored model. When the only opening moved, it passed 95 of 96 pairs versus 52. Across 720 assistant tasks the stricter majority rose from 666 to 694. But the original grader barely changed and instruction-following fell from 118 to 112 of 150.

That model passed 58 of 64 new agenda requests when naming the weekday was optional. It omitted the weekday 59 times. When the user explicitly asked for it, the model gave the wrong day in 51 of 64 replies. We kept the original checkpoint for scoring. See `artifacts/calendar-facts.json`.

In a separate product test, returning weekdays with retrieved events raised complete agendas from 72/128 to 125/128. Broader chat fell by two. See `artifacts/calendar-context.json`.

## How to reproduce

```bash
bash -lc 'set -euo pipefail; halo launch sft competition/configs/qwen3.5-4b-pa-sft-v7-lora.yaml --nproc 4 --gradient_accumulation_steps=2 --push_to_hub=false --report_to=none; PYTHONPATH=. python3 -m competition.personal_assistant.lora_merge --base-id Qwen/Qwen3.5-4B --lora-id /tmp/out/qwen35-4b-pa-sft-v7-lora --out-dir /tmp/sft-merged; halo launch grpo/offline competition/configs/qwen3.5-4b-pa-offline-grpo-v7-lora.yaml --nproc 4 --gradient_accumulation_steps=2 --model_name_or_path=/tmp/sft-merged --push_to_hub=false --report_to=none'
```

Run this comparison from the submission checkout. It downloads the pinned files. The timing and per-task outcomes are in artifacts/rtx-comparison.json.

```bash
PYTHONPATH=. python3 -m competition.personal_assistant.matched_runs --manifest competition/tracks/ft-hf/submission.yaml --out /tmp/halo-matched-ft-hf --repeats 3 --fresh-run
```

See `artifacts/calendar-study.json` for earlier variants.

## What it builds on

<https://huggingface.co/Qwen/Qwen3.5-4B> and <https://github.com/whitecircle/halo>

## Limits

IFEval and tool selection slipped on the original external tests. The Qwen training jobs used L40S hardware, which is outside the template list. The data share simulator templates. External scores and policy checks are historical. The post hoc checks are heuristic. Per-run counts, data exclusions and hashes are in `competition/tracks/ft-hf/artifacts/trace-audit-v2.json`.

## Acknowledgment

- Rules read and accepted by: @bberenberg, 2026-12-02
