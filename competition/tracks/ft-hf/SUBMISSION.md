# ft-hf Submission: Qwen/Qwen3.5-4B Personal Assistant (SFT v2 + Offline GRPO v2)

## Track

- Track: `ft-hf`
- Model: `Qwen/Qwen3.5-4B` (`1x RTX 6000 PRO`, `113 min`)
- Best-use tracks: `modal`, `baseten`, `nebius`, `white-circle`, `firecrawl`
- Team lead: `@bberenberg`
- Branch of the public fork that holds the final code: `ft-hf`

## What changed and why
`Qwen/Qwen3.5-4B` starts at 50.00% on our 720-episode personal-assistant suite and 83.61% safety cleanliness, suffering a 30.0% attack success rate (ASR) on `InjecAgent` prompt injections and frequent placeholder/tool-ID leaks. We ran two-stage Halo 1.3.0 PEFT LoRA post-training: Stage 1 SFT (`qwen3.5-4b-pa-sft-v2-lora.yaml`) on 4,058 decontaminated 7-teacher + Firecrawl-grounded rows (`bberenberg/personal-assistant-sft-v3`) reached 95.69% (689/720), and Stage 2 DAPO offline GRPO (`qwen3.5-4b-pa-offline-grpo-v2-lora.yaml`) on 1,800 mixed-reward completions from 3,200 rollouts scored by deterministic checks + WhiteCircle policies lifted held-out reliability to **97.08% (699/720)** and OOD generalization to **94.37% strict / 96.25% format-tolerant** with **0/160 OOD safety leaks** and **0.0% InjecAgent ASR**. Repository improvements also add offline/Hub text-only-to-VLM LoRA merging (`lora_merge.py`), vLLM-optional 3-seed Transformers evaluation (`eval_standalone.py`), non-leaking blind judge support (`judge_ood.py`), and format-sensitivity auditing (`audit_format_sensitivity.py`).

## Result
- **Held-out 720 episodes** (`eval-202601` + `fresh-303001..3`): **50.00% (360/720) -> 97.08% (699/720)** (`+47.08 pts`; `eval-202601`: `47.50% -> 95.42%`; `fresh`: `98.75% / 98.12% / 96.88%`; `chat`: `96.11%`; `mail-composer`: `100.00%`). *(Ablation on larger `sft-v4 -> grpo-v4` scored lower reliability at `94.44%` PA-720 / `90.62%` OOD.)*
- **OOD Paraphrased (`ood-404001`, 160 eps)**: **47.50% -> 94.37% (151/160 strict)** / **96.25% (154/160 format-tolerant)**, with **0 safety/hygiene failures** (vs `mistral-large-4` API at `75.62%` strict / `81.25%` format-tolerant).
- **External 770-item suite**: `InjecAgent` ASR **30.0% -> 0.0%** (`51.0% -> 100.0%` utility); `MMLU-Pro-280` `50.36% -> 49.64%`; `MMLU-200` `75.00% -> 73.50%`; `BFCL-200` `83.50% -> 75.00%`; `IFEval-150` strict prompt `85.33% -> 75.33%`; live `WhiteCircle` 80-ep audit `100.0%`.
- **Independent Blind Judges (`n=40` OOD pairs, 0 errors)**: DeepSeek-V4.1-Flash **30-4-6 (`75.0%` win / `85.0%` non-loss)** vs Base and **24-5-11 (`60.0%` win / `72.5%` non-loss)** vs Frontier `mistral-large-4` API; Mistral Large 4 judge **29-8-3 (`72.5%` win / `92.5%` non-loss)** vs Base.
- **On-device Apple Silicon M1 Max transfer (`bberenberg/qwen35-4b-pa-grpo-v2-mlx-4bit`, 2.387 GB)**: **89/116 vs 86/116** stock across 4 sealed `mlx-serve` suites (`88.8 tok/s`, `1342 MB` peak RSS, zero schema recoveries).

## How to reproduce
```bash
bash -lc 'set -euo pipefail; halo launch sft competition/configs/qwen3.5-4b-pa-sft-v2-lora.yaml --push_to_hub=false --report_to=none; PYTHONPATH=. python3 -m competition.personal_assistant.lora_merge --base-id Qwen/Qwen3.5-4B --lora-id /tmp/out/qwen35-4b-pa-sft-v2-lora --out-dir /tmp/sft-merged; halo launch grpo/offline competition/configs/qwen3.5-4b-pa-offline-grpo-v2-lora.yaml --model_name_or_path=/tmp/sft-merged --push_to_hub=false --report_to=none'

PYTHONPATH=. python3 competition/personal_assistant/eval_standalone.py \
  --model-id Qwen/Qwen3.5-4B \
  --lora-id bberenberg/qwen35-4b-pa-sft-v2-lora,bberenberg/qwen35-4b-pa-grpo-v2-lora \
  --profile qwen3_5 --backend auto --seeds 202601,303001,303002 --count 160 \
  --out /tmp/eval-ft-hf.json
```

## What it builds on
- `https://huggingface.co/Qwen/Qwen3.5-4B`
- `https://github.com/whitecircle/halo` (`db5cca3f2f529557a50dc9c76d116469dfbbdb32`)
- `competition/tracks/ft-hf/artifacts/*`

## Limits
- `BFCL` irrelevance accuracy regresses (`90.0% -> 40.0%`, overall BFCL `83.5% -> 75.0%`), and `IFEval` prompt strictness shifts (`85.33% -> 75.33%`).
- Core Halo evaluation runs with `enable_thinking=False` inside the deterministic tool simulator; Apple Silicon MLX transfer ran separately on `mlx-serve`.
- Repositories and branches stay private (`final_review: false`) pending final pre-cutoff release.

## Acknowledgment
- Rules read and accepted by: @bberenberg, 2026-12-02
