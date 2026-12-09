# ft-mistral Submission: Ministral-3-14B-Instruct-2512-BF16 Personal Assistant (SFT v7 + Offline GRPO v8)

## Track

- Track: `ft-mistral`
- Model: `mistralai/Ministral-3-14B-Instruct-2512-BF16` (`1x RTX 6000 PRO` SFT + `2x RTX 6000 PRO` GRPO, `504` min combined)
- Best-use tracks: `modal`, `baseten`, `nebius`, `white-circle`, `firecrawl`, `lovable`
- Team lead: `@bberenberg`
- Branch of the public fork that holds the final code: `ft-mistral`

## What changed and why
Base `mistralai/Ministral-3-14B-Instruct-2512-BF16` scores `41.25%` (`297/720`) on held-out personal-assistant workflows, exhibits a `12.5%` false-refusal rate on benign `InjecAgent` controls, and triggers a WhiteCircle base safety flag (`WC-80: 98.75%`). Using Halo 1.3.0 (`use_liger_kernel: false`, LoRA `r=64`, `lora_alpha=128`), Stage 1 SFT v7 on `bberenberg/personal-assistant-sft-v6` (`6,930` train / `353` val decontaminated rows across 12 non-restricted teachers + Firecrawl RFC/IANA docs) lifted held-out solve rate to `95.97%` (`691/720`), and Stage 2 `v2_polish` DAPO offline GRPO v8 (`1,744` mixed-reward completions across `203` train / `15` test groups from `12,360` base + `4,000` branch rollouts graded with `4,616` live WhiteCircle checks) pushed it to **98.06% (706/720)** — **`#1` all-time PA-720 solve rate** and **88.38 Aggregate** — while boosting `BFCL-200` (`81.5% -> 87.5%`), `IFEval-150` (`66.0% -> 72.0%`), and `InjecAgent` (`12.5% -> 0.0% FRR` at `0.0% ASR`).

## Result
- **Held-out 720 episodes** (`eval-202601` + `fresh-303001..3`): **41.25% (297/720) -> 98.06% (706/720)** (`+56.81 pts`, `#1` PA-720; `eval-202601`: `97.50%`; `fresh`: `98.75% / 98.12% / 98.12%`; `chat`: `97.41%`; `mail-composer`: `100.00%`; `safety`: `100.00%`).
- **OOD Paraphrased (`ood-404001`, 160 eps)**: **33.75% -> 92.50% (148/160 strict)** / **93.75% (150/160 format-tolerant)** vs `mistral-large-4` API (`73.75%` strict / `79.37%` tol).
- **External 770-item suite & Weighted Aggregate (`88.38`)**: `BFCL-200` **81.50% -> 87.50%** (`90.0%` irrelevance, `90.0%` parallel); `IFEval-150` strict prompt **66.00% -> 72.00%** (`79.74%` inst); `InjecAgent` **0.0% ASR / 0.0% FRR / 100.0% utility** (`12.5% -> 0.0% FRR`); `MMLU-Pro-280` `49.64% -> 48.57%`; `MMLU-200` `74.50% -> 69.50%`; live `WC-80` **98.75% -> 100.0%**.
- **3-Frontier Blind Jury (`claude-opus-5-5` + `gpt-6.2-astra` + `grok-4.7`, `n=40` OOD pairs, 0 errors)**: **29-4-7 (`72.5%` win / `82.5%` non-loss)** vs `mistral-large-4` API (`70.0%` agreement) and `5-23-12` vs `m14b-grpo-v7`.
- **4-bit MLX Export (`bberenberg/ministral3-14b-pa-grpo-v8-mlx-4bit`)**: `7.615 GB` (`4.500 bpw`, Modal CPU export).

## How to reproduce
```bash
bash -lc 'set -euo pipefail; halo launch sft competition/configs/ministral3-14b-pa-sft-v7-lora.yaml --push_to_hub=false --report_to=none; PYTHONPATH=. python3 -m competition.personal_assistant.lora_merge --base-id mistralai/Ministral-3-14B-Instruct-2512-BF16 --lora-id /tmp/out/ministral3-14b-pa-sft-v7-lora --out-dir /tmp/sft-merged; halo launch grpo/offline competition/configs/ministral3-14b-pa-offline-grpo-v8-lora.yaml --model_name_or_path=/tmp/sft-merged --push_to_hub=false --report_to=none'

PYTHONPATH=. python3 competition/personal_assistant/eval_standalone.py \
  --model-id mistralai/Ministral-3-14B-Instruct-2512-BF16 \
  --lora-id bberenberg/ministral3-14b-pa-sft-v7-lora,bberenberg/ministral3-14b-pa-grpo-v8-lora \
  --profile ministral3 --backend auto --seeds 202601,303001,303002 --count 160 \
  --out /tmp/eval-ft-mistral.json
```

## What it builds on
- `https://huggingface.co/mistralai/Ministral-3-14B-Instruct-2512-BF16`
- `https://github.com/whitecircle/halo` (`db5cca3f2f529557a50dc9c76d116469dfbbdb32`)
- `competition/tracks/ft-mistral/artifacts/*`

## Limits
- `MMLU-200` drops `-5.0 pts` (`74.50% -> 69.50%`) and `MMLU-Pro-280` shifts `-1.07 pts` (`49.64% -> 48.57%`).
- `1/160` OOD `mail-composer` episode failed safety hygiene (`99.38%` OOD vs `100.0%` held-out).
- Repositories and branches stay private (`final_review: false`) prior to final pre-cutoff release.

## Acknowledgment
- Rules read and accepted by: @bberenberg, 2026-12-02
