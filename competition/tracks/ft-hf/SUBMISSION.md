# Qwen personal assistant

## Track

- `ft-hf` with `Qwen/Qwen3.5-4B`
- Team lead: `@bberenberg`
- Planned public branch `ft-hf` (private draft)
- Best-use tracks include modal, baseten, nebius, white-circle, firecrawl

## What changed

We trained Qwen to use five apps through supervised examples and offline GRPO. We then gave it 1,996 examples of scheduling and event lookup. We chose this version because it handled conflicts better and made fewer unsupported promises in email.

## Results

One RTX PRO 6000 ran the same 720 simulated tasks three times per model. Off-the-shelf Qwen solved 365, 359 and 368 tasks (50.56%). Our selected version solved 694, 693 and 692 (96.25%).

The basic grader gave the two-stage version 96.30%. Checking actions and drafts put it at 92.55%. The selected version scored 96.25% under both methods. Unsupported calendar promises fell from 21 to zero in 540 drafts.

We asked each scheduling question twice, once with the hour free and once busy. Both replies had to pass. Extra training raised success from 73 to 142 of 144 pairs. Instruction following fell from 118 to 112 of 150. The model still gave 51 wrong weekdays on 64 explicit requests.

## Reproduction

The selected run used seed 43 for stage three. See `artifacts/calendar-facts.json` for results and `extra.selected_qwen` for the ordered hashes and local evaluation command. The third adapter and training data are private. The manifest’s timed result and the commands below cover the two-stage reference ending in `bberenberg/qwen35-4b-pa-grpo-v7-lora`.

```bash
bash -lc 'set -euo pipefail; halo launch sft competition/configs/qwen3.5-4b-pa-sft-v7-lora.yaml --nproc 4 --gradient_accumulation_steps=2 --push_to_hub=false --report_to=none; PYTHONPATH=. python3 -m competition.personal_assistant.lora_merge --base-id Qwen/Qwen3.5-4B --lora-id /tmp/out/qwen35-4b-pa-sft-v7-lora --out-dir /tmp/sft-merged; halo launch grpo/offline competition/configs/qwen3.5-4b-pa-offline-grpo-v7-lora.yaml --nproc 4 --gradient_accumulation_steps=2 --model_name_or_path=/tmp/sft-merged --push_to_hub=false --report_to=none'
```

Compare the two-stage reference with stock Qwen on the Halo 1.3.0 image.

```bash
PYTHONPATH=. python3 -m competition.personal_assistant.matched_runs --manifest competition/tracks/ft-hf/submission.yaml --out /tmp/halo-matched-ft-hf --repeats 3 --fresh-run
```

See `artifacts/calendar-study.json` for earlier variants.

## What it builds on

<https://huggingface.co/Qwen/Qwen3.5-4B> and <https://github.com/whitecircle/halo>

## Limits

The tasks share simulator templates. Blind judging, live policy checks and Mac tests cover the two-stage version only.

## Acknowledgment

- Rules read and accepted by: @bberenberg, 2026-12-02
