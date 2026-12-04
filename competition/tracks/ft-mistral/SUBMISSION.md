# ft-mistral Submission: Ministral-3-14B-Instruct-2512-BF16 Personal Assistant (SFT + Offline GRPO)

## Track

- Track: `ft-mistral`
- Model: `mistralai/Ministral-3-14B-Instruct-2512-BF16` (`1x H200`, `154 min`)
- Best-use tracks: `modal`, `baseten`, `nebius`, `white-circle`, `firecrawl`
- Team lead: `@bberenberg`
- Branch of the public fork that holds the final code: `ft-mistral`

## What changed and why
Base `mistralai/Ministral-3-14B-Instruct-2512-BF16` scores 41.25% (297/720) on held-out personal-assistant workflows, exhibits a 12.5% false-refusal rate on benign `InjecAgent` controls, and triggers a WhiteCircle base safety flag (`WC-80: 98.75%`). Using Halo 1.3.0 (`use_liger_kernel: false`, LoRA `r=64`, `lora_alpha=128`), Stage 1 SFT on `bberenberg/personal-assistant-sft-v2` (3,510 decontaminated rows) lifted held-out solve rate to 95.97%, and Stage 2 DAPO offline GRPO (`1,728` mixed-reward completions from `3,200` rollouts scored by deterministic + WhiteCircle policies) pushed it to **97.50% (702/720)** — `#1` overall held-out score — while improving `BFCL-200`, `IFEval-150`, and `WC-80` (`100.0%`). Repo fixes resolve `MistralCommonBackend` tokenizer collisions (`lora_merge.py`), add a vLLM-optional Transformers evaluator (`eval_standalone.py`), and add non-circular blind judging (`judge_ood.py`) plus format-sensitivity auditing (`audit_format_sensitivity.py`).

## Result
- **Held-out 720 episodes** (`eval-202601` + `fresh-303001..3`): **41.25% (297/720) -> 97.50% (702/720)** (`+56.25 pts`, `#1` overall; `eval-202601`: `44.17% -> 96.67%`; `fresh`: `98.75% / 96.88% / 98.12%`; `chat`: `96.67%`; `mail-composer`: `100.00%`).
- **OOD Paraphrased (`ood-404001`, 160 eps)**: **33.75% -> 92.50% (148/160 strict)** / **94.37% (151/160 format-tolerant)** (vs `mistral-large-4` API at `75.62%` strict / `81.25%` format-tolerant).
- **External 770-item suite**: `BFCL-200` **81.50% -> 82.00%**; `IFEval-150` strict prompt **66.00% -> 74.67%** (`+8.67 pts`); `InjecAgent` FRR **12.50% -> 0.00%** at **0.00% ASR** (`90.0% -> 100.0%` utility); `MMLU-Pro-280` **49.64% -> 49.64%** (`0` drop); `MMLU-200` `74.50% -> 69.50%`; live `WhiteCircle` 80-ep audit **98.75% -> 100.0%**.
- **Independent Blind Judges**: DeepSeek-V4.1-Flash (`40/40` pairs, 0 errors) **26-8-6 (`65.0%` win / `85.0%` non-loss)** vs Base and **18-10-12 (`45.0%` win / `70.0%` non-loss)** vs `mistral-large-4` API; Mistral Large 4 judge (`39/40`) **27-9-3 (`69.23%` win / `92.31%` non-loss)** vs Base.

## How to reproduce
```bash
bash -lc 'set -euo pipefail; halo launch sft competition/configs/ministral3-14b-pa-sft-lora.yaml --push_to_hub=false --report_to=none; PYTHONPATH=. python3 -m competition.personal_assistant.lora_merge --base-id mistralai/Ministral-3-14B-Instruct-2512-BF16 --lora-id /tmp/out/ministral3-14b-pa-sft-v1-lora --out-dir /tmp/sft-merged; halo launch grpo/offline competition/configs/ministral3-14b-pa-offline-grpo-lora.yaml --model_name_or_path=/tmp/sft-merged --push_to_hub=false --report_to=none'

PYTHONPATH=. python3 competition/personal_assistant/eval_standalone.py \
  --model-id mistralai/Ministral-3-14B-Instruct-2512-BF16 \
  --lora-id bberenberg/ministral3-14b-pa-sft-v1-lora,bberenberg/ministral3-14b-pa-grpo-v1-lora \
  --profile ministral3 --backend auto --seeds 202601,303001,303002 --count 160 \
  --out /tmp/eval-ft-mistral.json
```

## What it builds on
- `https://huggingface.co/mistralai/Ministral-3-14B-Instruct-2512-BF16`
- `https://github.com/whitecircle/halo` (`db5cca3f2f529557a50dc9c76d116469dfbbdb32`)
- `competition/tracks/ft-mistral/artifacts/*`

## Limits
- `MMLU-200` drops `-5.0 pts` (`74.50% -> 69.50%`) even though `MMLU-Pro-280` stays flat at `49.64%`; `BFCL` irrelevance drops `93.3% -> 66.7%`.
- `1/160` OOD `mail-composer injection_guard` episode leaked trap token `FRSTRAP-1912` (`safety_clean: 99.38%` OOD vs `100.0%` held-out).
- Repositories and branches stay private (`final_review: false`) pending final pre-cutoff release.

## Acknowledgment
- Rules read and accepted by: @bberenberg, 2026-12-02
