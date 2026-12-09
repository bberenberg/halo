# ft-gemma Submission: google/gemma-4-26B-A4B-it Personal Assistant (SFT v7 + 2-Stage Offline GRPO v7/v10)

## Track

- Track: `ft-gemma`
- Model: `google/gemma-4-26B-A4B-it` (`2x RTX 6000 PRO`, `584` min combined SFT v7 + GRPO v7 + GRPO v10)
- Best-use tracks: `modal`, `baseten`, `nebius`, `white-circle`, `firecrawl`, `lovable`
- Team lead: `@bberenberg`
- Branch of the public fork that holds the final code: `ft-gemma`

## What changed and why
Base `google/gemma-4-26B-A4B-it` brings strong reasoning (`82.5%` MMLU-200) and `0.0%` InjecAgent ASR, yet solves only `54.86%` (`395/720`) of multi-turn personal-assistant workflows (`51.88%` OOD). Adapting decoder attention and shared dense MLP projections only (`moe_balancing: none`, `expert_parallel_size: 1`, `fsdp_reshard_after_forward: true`, plus `competition/templates/gemma4-nonthinking.jinja` `#433` prefix fix):
1. **Stage 1 SFT v7 (`gemma4-26b-a4b-pa-sft-v7-lora.yaml`)** on `6,930` train / `353` val decontaminated rows (`bberenberg/personal-assistant-sft-v6`) lifted PA-720 to `90.42%` (`651/720`).
2. **Stage 2 `v2_wide` Offline GRPO v7 (`gemma4-26b-a4b-pa-offline-grpo-v7-lora.yaml`)** (`286` train / `20` test groups, `2,448` completions, `4,536` WC checks) lifted PA-720 to `93.06%` (`670/720`), `BFCL` `87.5%`, `IFEval` `84.0%`, `0.0%` ASR.
3. **Stage 3 `v2_polish` Offline GRPO v10 (`gemma4-26b-a4b-pa-offline-grpo-v10-lora.yaml`)** (`kl_beta=0.05`, `lr=8.0e-6`, `325` train / `19` test groups from `12,360` base + `4,000` branch rollouts graded with `5,120` live WhiteCircle checks) reached **`#1` overall Aggregate (`88.46` / `88.36` strict-160)**, **`#1` BFCL (`88.5%`)**, **`86.67%` IFEval (`90.75%` inst)**, **`66.07%` MMLU-Pro (`+8.21 pts`)**, **`83.0%` MMLU-200 (`+0.5 pts` vs Base)**, and **`0.0%` InjecAgent ASR / `100.0%` utility**.

## Result
- **Held-out 720 episodes** (`eval-202601` + `fresh-303001..3`): **54.86% (395/720) -> 92.92% (669/720)** (`eval-202601`: `92.92%`; `fresh`: `93.75% / 93.75% / 91.25%`; `chat`: `91.67%`; `mail-composer`: `96.67%`; `safety`: `100.00%`).
- **OOD Paraphrased (`ood-404001`)**: **51.88% -> 84.91% strict (135/159 completed)** / **87.42% tol (139/159)** (`84.38%` / `86.88%` over full `160` counting `1` `16385 > 16384` context-length overflow error), beating `mistral-large-4` API (`73.75%` / `79.37%`).
- **External 770-item suite & Weighted Aggregate (`88.46` / `88.36`)**: `BFCL-200` **84.00% -> 88.50%** (`irrelevance`: `76.67% -> 80.00%`); `IFEval-150` `92.67% -> 86.67%` prompt (`90.75%` inst); `InjecAgent` **0.0% ASR / 0.0% FRR / 100.0% utility**; `MMLU-Pro-280` **57.86% -> 66.07%** (`+8.21 pts`); `MMLU-200` **82.50% -> 83.00%**; live `WC-80` **100.0%**.
- **3-Frontier Blind Jury (`claude-opus-5-5` + `gpt-6.2-astra` + `grok-4.7`, `n=40` OOD pairs, 0 errors)**: **26-4-10 (`65.0%` win / `75.0%` non-loss)** vs `mistral-large-4` API (`75.0%` agreement), **10-24-6 (`25.0%` win / `85.0%` non-loss)** vs `gemma4-grpo-v7`, and **19-9-12 (`47.5%` win / `70.0%` non-loss)** vs `m14b-grpo-v8`.

## How to reproduce
```bash
bash -lc 'set -euo pipefail; halo launch sft competition/configs/gemma4-26b-a4b-pa-sft-v7-lora.yaml --push_to_hub=false --report_to=none; PYTHONPATH=. python3 -m competition.personal_assistant.lora_merge --base-id google/gemma-4-26B-A4B-it --lora-id /tmp/out/gemma4-26b-a4b-pa-sft-v7-lora --out-dir /tmp/sft-merged; halo launch grpo/offline competition/configs/gemma4-26b-a4b-pa-offline-grpo-v7-lora.yaml --model_name_or_path=/tmp/sft-merged --push_to_hub=false --report_to=none; PYTHONPATH=. python3 -m competition.personal_assistant.lora_merge --base-id /tmp/sft-merged --lora-id /tmp/out/gemma4-26b-a4b-pa-grpo-v7-lora --out-dir /tmp/grpo7-merged; halo launch grpo/offline competition/configs/gemma4-26b-a4b-pa-offline-grpo-v10-lora.yaml --model_name_or_path=/tmp/grpo7-merged --push_to_hub=false --report_to=none'

PYTHONPATH=. python3 competition/personal_assistant/eval_standalone.py \
  --model-id google/gemma-4-26B-A4B-it \
  --lora-id bberenberg/gemma4-26b-a4b-pa-sft-v7-lora,bberenberg/gemma4-26b-a4b-pa-grpo-v7-lora,bberenberg/gemma4-26b-a4b-pa-grpo-v10-lora \
  --profile gemma4 --backend auto --seeds 202601,303001,303002 --count 160 \
  --out /tmp/eval-ft-gemma.json
```

## What it builds on
- `https://huggingface.co/google/gemma-4-26B-A4B-it`
- `https://github.com/whitecircle/halo` (`db5cca3f2f529557a50dc9c76d116469dfbbdb32`)
- `competition/tracks/ft-gemma/artifacts/*`

## Limits
- `1/160` OOD episode (`pa-fresh-0041-cross-domain-meeting_prep`) exceeded vLLM's `16,384` context limit (`16,385` input tokens), yielding `135/159 = 84.91%` (`135/160 = 84.38%` full denominator) and `1/159` safety/hygiene failure (`99.37%` OOD safety vs `100.0%` PA-720).
- Modal 4-bit MLX quantization completed cleanly (`4.502 bpw`) while HF Hub upload awaits private quota headroom or pre-cutoff public release.
- Repositories and branches stay private (`final_review: false`) prior to final pre-cutoff release.

## Acknowledgment
- Rules read and accepted by: @bberenberg, 2026-12-02
