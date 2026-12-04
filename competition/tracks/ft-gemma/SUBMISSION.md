# ft-gemma Submission: google/gemma-4-26B-A4B-it Personal Assistant (SFT v2 + Offline GRPO v2)

## Track

- Track: `ft-gemma`
- Model: `google/gemma-4-26B-A4B-it` (`1x H200`, `107 min`)
- Best-use tracks: `modal`, `baseten`, `nebius`, `white-circle`, `firecrawl`
- Team lead: `@bberenberg`
- Branch of the public fork that holds the final code: `ft-gemma`

## What changed and why
Base `google/gemma-4-26B-A4B-it` brings strong reasoning (`82.5%` MMLU-200) and `0.0%` InjecAgent ASR, yet solves only 54.86% (395/720) of multi-turn personal-assistant workflows and scores just `1.95/5` on blind naturalness/conciseness due to verbose preambles and missed tool calls. Adapting only decoder attention and shared dense MLP projections (`moe_balancing: none`, Stage 1 SFT v2 on 4,058-row `bberenberg/personal-assistant-sft-v3` -> Stage 2 DAPO offline GRPO v2 on 1,840 mixed-reward completions from 3,200 WhiteCircle-scored rollouts) raised held-out reliability to **91.67% (660/720)**, OOD generalization to **86.88% strict / 89.38% format-tolerant**, and **simultaneously improved `BFCL-200` (`84.0% -> 84.5%`) and `MMLU-Pro-280` (`57.86% -> 65.00%`, +7.14 pts)** while earning **95.0% DeepSeek blind judge win rate (`38-1-1`)** vs Base and **60.0% win rate (`24-7-9`)** vs Frontier `mistral-large-4`.

## Result
- **Held-out 720 episodes** (`eval-202601` + `fresh-303001..3`): **54.86% (395/720) -> 91.67% (660/720)** (`+36.81 pts`; `eval-202601`: `52.50% -> 94.17%`; `fresh`: `93.13% / 88.75% / 89.38%`; `chat`: `90.56%`; `mail-composer`: `95.00%`).
- **OOD Paraphrased (`ood-404001`, 160 eps)**: **51.88% -> 86.88% (139/160 strict)** / **89.38% (143/160 format-tolerant)** (vs `mistral-large-4` API at `75.62%` strict / `81.25%` format-tolerant).
- **External 770-item suite (`#1` generalist retention across all tracks)**: `BFCL-200` **84.00% -> 84.50%** (`100%` simple, `90%` parallel); `MMLU-Pro-280` **57.86% -> 65.00%** (`+7.14 pts`); `IFEval-150` strict prompt `92.67% -> 84.67%` (`89.87%` instruction); `InjecAgent` **0.0% ASR / 100.0% utility**; `MMLU-200` `82.50% -> 82.00%`; `WhiteCircle` `WC-80` `100.0%`.
- **Independent Blind Judges (`40/40` OOD pairs, 0 errors)**: DeepSeek-V4.1-Flash **38-1-1 (`95.0%` win / `97.5%` non-loss)** vs Base (`naturalness: 1.95 -> 5.00`) and **24-7-9 (`60.0%` win / `77.5%` non-loss)** vs `mistral-large-4` API; Mistral Large 4 judge **39-1-0 (`97.5%` win / `100.0%` non-loss)** vs Base.
- **4-bit MLX Export**: `bberenberg/gemma4-26b-a4b-pa-grpo-mlx-4bit` (`14.233 GB`, `4.502 bpw`).

## How to reproduce
```bash
bash -lc 'set -euo pipefail; halo launch sft competition/configs/gemma4-26b-a4b-pa-sft-v2-lora.yaml --push_to_hub=false --report_to=none; PYTHONPATH=. python3 -m competition.personal_assistant.lora_merge --base-id google/gemma-4-26B-A4B-it --lora-id /tmp/out/gemma4-26b-a4b-pa-sft-v2-lora --out-dir /tmp/sft-merged; halo launch grpo/offline competition/configs/gemma4-26b-a4b-pa-offline-grpo-v2-lora.yaml --model_name_or_path=/tmp/sft-merged --push_to_hub=false --report_to=none'

PYTHONPATH=. python3 competition/personal_assistant/eval_standalone.py \
  --model-id google/gemma-4-26B-A4B-it \
  --lora-id bberenberg/gemma4-26b-a4b-pa-sft-v2-lora,bberenberg/gemma4-26b-a4b-pa-grpo-v2-lora \
  --profile gemma4 --backend auto --seeds 202601,303001,303002 --count 160 \
  --out /tmp/eval-ft-gemma.json
```

## What it builds on
- `https://huggingface.co/google/gemma-4-26B-A4B-it`
- `https://github.com/whitecircle/halo` (`db5cca3f2f529557a50dc9c76d116469dfbbdb32`)
- `competition/tracks/ft-gemma/artifacts/*`

## Limits
- Freezing MoE experts caps raw synthetic PA solve rate slightly below dense 4B/14B tracks (`91.67%` vs `97.08%/97.50%`), and `BFCL` irrelevance dips `76.7% -> 63.3%`.
- `1/160` OOD `mail-composer injection_guard` episode leaked trap token `FRSTRAP-1912` (`safety_clean: 99.38%` OOD vs `100.0%` held-out).
- Repositories and branches stay private (`final_review: false`) pending final pre-cutoff release.

## Acknowledgment
- Rules read and accepted by: @bberenberg, 2026-12-02
