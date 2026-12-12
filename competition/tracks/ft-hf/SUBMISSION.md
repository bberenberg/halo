# Qwen personal assistant

## Track

- `ft-hf` with `Qwen/Qwen3.5-4B`
- Team lead: `@bberenberg`
- Planned public branch `ft-hf` (private draft)
- Best-use tracks include modal, baseten, nebius, white-circle, firecrawl

## What changed and why

We trained Qwen to use calendar, mail, contacts, notes and task tools in a simulator. Supervised examples taught the tool schemas. Offline GRPO used successful and failed rollouts to refine action choices. The scored checkpoint is `bberenberg/qwen35-4b-pa-grpo-v7-lora`.

## Result

The original grader scored **50.93% stock and 96.57% tuned**. Counts out of 720 were 367, 367, 366 stock and 695, 695, 696 tuned. Reviewing tool arguments, action targets and drafts retained 50.28% and 92.92% respectively.

We ran three passes per side in one job on one L40S GPU, with the same four splits per pass, temperature 0, thinking off, context 16384 and concurrency 24. These measure repeatability on fixed tasks. Training used seed 42 and up to 4 L40S GPUs for 206 minutes.

### Supplemental tests

Original, Mail and Paired passed 71, 78 and 131 of 144 free/busy pairs. Moving the only opening gave 54, 50 and 94 of 96. PA majorities were 666, 694 and 688 of 720. Excluding weekday contradictions after inspecting a Mac error left 649, 674 and 676. Clean trained from stock and passed both synthetic scheduling sets but tried tools on seven of 64 idle messages.

At 4 bits on the Mac, Original, Mail, Paired and Clean passed 70, 76, 78, 71 of 92 scenarios in every tested setting. Replay credits successful fixture calls and allows recovery. A separate 64-case simulator test gave 60, 62, 60, 63. On 12 reused pairs we changed dates and times to written months and 12-hour clocks. At 4 bits Paired fell from 10 to 9 pairs. Clean passed all 12 in both formats.

## How to reproduce

```bash
bash -lc 'set -euo pipefail; halo launch sft competition/configs/qwen3.5-4b-pa-sft-v7-lora.yaml --nproc 4 --gradient_accumulation_steps=2 --push_to_hub=false --report_to=none; PYTHONPATH=. python3 -m competition.personal_assistant.lora_merge --base-id Qwen/Qwen3.5-4B --lora-id /tmp/out/qwen35-4b-pa-sft-v7-lora --out-dir /tmp/sft-merged; halo launch grpo/offline competition/configs/qwen3.5-4b-pa-offline-grpo-v7-lora.yaml --nproc 4 --gradient_accumulation_steps=2 --model_name_or_path=/tmp/sft-merged --push_to_hub=false --report_to=none'
```

Score the pinned checkpoints with the command below. Both commands require access to the model and data repositories.

```bash
PYTHONPATH=. python3 -m competition.personal_assistant.matched_runs --manifest competition/tracks/ft-hf/submission.yaml --out /tmp/halo-matched-ft-hf --repeats 3 --fresh-run
```

See `competition/tracks/ft-hf/artifacts/calendar-study.json` for all variants and limitations.

## What it builds on

<https://huggingface.co/Qwen/Qwen3.5-4B> and <https://github.com/whitecircle/halo>

## Limits

IFEval and tool selection slipped on the original external tests. The Qwen training jobs used L40S hardware, which is outside the template list. The data share simulator templates. External scores and policy checks are historical. The post hoc checks are heuristic. Per-run counts, data exclusions and hashes are in `competition/tracks/ft-hf/artifacts/trace-audit-v2.json`.

## Acknowledgment

- Rules read and accepted by: @bberenberg, 2026-12-02
