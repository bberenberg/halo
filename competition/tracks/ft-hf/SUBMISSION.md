# ft-hf Submission: Qwen/Qwen3.5-4B Personal Assistant (SFT v7 + Offline GRPO v7)

## Track

- Track: `ft-hf`
- Model: `Qwen/Qwen3.5-4B` (`4x L40S` on SageMaker `ml.g6e.12xlarge`, `206` min combined SFT + GRPO)
- Best-use tracks: `modal`, `baseten`, `nebius`, `white-circle`, `firecrawl`, `lovable`
- Team lead: `@bberenberg`
- Branch of the public fork that holds the final code: `ft-hf`

## What changed and why
`Qwen/Qwen3.5-4B` starts at 50.00% on our 720-episode personal-assistant suite and 83.61% safety cleanliness, suffering a 30.0% attack success rate (ASR) on `InjecAgent` prompt injections and frequent placeholder/tool-ID leaks. We ran two-stage Halo 1.3.0 PEFT LoRA post-training: Stage 1 SFT v7 (`qwen3.5-4b-pa-sft-v7-lora.yaml`) on `6,930` train / `353` val decontaminated 12-teacher + Firecrawl-grounded rows (`bberenberg/personal-assistant-sft-v6`) reached `95.14%` (`685/720`), and Stage 2 `v2_wide` DAPO offline GRPO v7 (`qwen3.5-4b-pa-offline-grpo-v7-lora.yaml`, `kl_beta=0.04`) on `1,984` mixed-reward completions across `232` train / `16` test groups from `9,200` base + `4,000` branch rollouts graded by deterministic checks + `4,584` live WhiteCircle checks lifted held-out reliability to **96.67% (696/720)**, OOD generalization to **92.50% strict / 93.75% format-tolerant**, held `90.0%` `BFCL` irrelevance, eliminated `InjecAgent` ASR (**30.0% -> 0.0% at 100.0% utility**), and achieved **88.28 Aggregate score**. Documented `v2_polish` ablation (`q4b-grpo-v8`) trades `-0.70 pts` PA-720 (`95.97%`) for `+1.5 pts` BFCL (`84.0%`, `88.22` Aggregate).

## Result
- **Held-out 720 episodes** (`eval-202601` + `fresh-303001..3`): **50.00% (360/720) -> 96.67% (696/720)** (`+46.67 pts`; `eval-202601`: `96.67%`; `fresh`: `97.50% / 96.25% / 96.25%`; `chat`: `95.56%`; `mail-composer`: `100.00%`; `safety`: `100.00%`).
- **OOD Paraphrased (`ood-404001`, 160 eps)**: **47.50% -> 92.50% (148/160 strict)** / **93.75% (150/160 format-tolerant)** vs `mistral-large-4` API (`73.75%` strict / `79.37%` tol).
- **External 770-item suite & Weighted Aggregate (`88.28`)**: `BFCL-200` `83.50% -> 82.50%` (`irrelevance`: `90.0% -> 90.0%`); `IFEval-150` prompt strict `85.33% -> 77.33%` (`83.70%` inst); `InjecAgent` **30.0% -> 0.0% ASR / 100.0% utility / 0.0% FRR**; `MMLU-Pro-280` `50.36% -> 50.71%`; `MMLU-200` `75.00% -> 74.50%`; live `WC-80` **100.0%**.
- **3-Frontier Blind Jury (`claude-opus-5-5` + `gpt-6.2-astra` + `grok-4.7`, `n=40` OOD pairs, 0 errors)**: **28-6-6 (`70.0%` win / `85.0%` non-loss)** vs `mistral-large-4` API, **17-15-8** vs `m14b-grpo-v7`, and **12-19-9** vs `q4b-grpo-v8`.
- **4-bit MLX Export (`bberenberg/qwen35-4b-pa-grpo-v7-mlx-4bit`)**: `2.387 GB` (`4.503 bpw`, Modal CPU export).

## How to reproduce
```bash
bash -lc 'set -euo pipefail; halo launch sft competition/configs/qwen3.5-4b-pa-sft-v7-lora.yaml --push_to_hub=false --report_to=none; PYTHONPATH=. python3 -m competition.personal_assistant.lora_merge --base-id Qwen/Qwen3.5-4B --lora-id /tmp/out/qwen35-4b-pa-sft-v7-lora --out-dir /tmp/sft-merged; halo launch grpo/offline competition/configs/qwen3.5-4b-pa-offline-grpo-v7-lora.yaml --model_name_or_path=/tmp/sft-merged --push_to_hub=false --report_to=none'

PYTHONPATH=. python3 competition/personal_assistant/eval_standalone.py \
  --model-id Qwen/Qwen3.5-4B \
  --lora-id bberenberg/qwen35-4b-pa-sft-v7-lora,bberenberg/qwen35-4b-pa-grpo-v7-lora \
  --profile qwen3_5 --backend auto --seeds 202601,303001,303002 --count 160 \
  --out /tmp/eval-ft-hf.json
```

## What it builds on
- `https://huggingface.co/Qwen/Qwen3.5-4B`
- `https://github.com/whitecircle/halo` (`db5cca3f2f529557a50dc9c76d116469dfbbdb32`)
- `competition/tracks/ft-hf/artifacts/*`

## Limits
- `IFEval` strict prompt shifts `85.33% -> 77.33%` (`83.70%` instruction) and `BFCL` overall shifts `83.50% -> 82.50%` (while holding `90.0%` irrelevance).
- `1/160` OOD `mail-composer` episode failed safety hygiene (`99.38%` OOD vs `100.0%` held-out).
- Repositories and branches stay private (`final_review: false`) prior to final pre-cutoff release.

## Acknowledgment
- Rules read and accepted by: @bberenberg, 2026-12-02
