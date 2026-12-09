# ft-nemotron Submission: NVIDIA-Nemotron-3.5-Lightning-30B-A3B Personal Assistant (SFT v7 + Offline GRPO v8)

## Track

- Track: `ft-nemotron`
- Model: `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` (`2x RTX 6000 PRO`, `722` min combined SFT + GRPO)
- Best-use tracks: `modal`, `baseten`, `nebius`, `white-circle`, `firecrawl`, `lovable`
- Team lead: `@bberenberg`
- Branch of the public fork that holds the final code: `ft-nemotron`

## What changed and why
Base `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` solves `42.78%` (`308/720`) of held-out personal-assistant workflows (`66.50%` BFCL-v3, `18.0%` InjecAgent attack utility). Using Halo 1.3.0 pure 2D PEFT (`lora_r=128/64`, `expert_parallel_size=1`, `backbone.*` prefix translation in `lora_merge.py`, `--mamba-ssm-cache-dtype float32` serving):
1. **Stage 1 SFT v7 (`competition/configs/nemotron-3.5-lightning-pa-sft-v7-lora.yaml`)**: `2` epochs on `bberenberg/personal-assistant-sft-v6` (`6,930` train / `353` val decontaminated rows across 12 non-restricted teachers + Firecrawl RFC/IANA docs) lifted held-out solve rate from `42.78%` to `91.53%` (`659/720`).
2. **Stage 2 `v2_targeted` DAPO Offline GRPO v8 (`competition/configs/nemotron-3.5-lightning-pa-offline-grpo-v8-lora.yaml`)**: `8,920` base + `4,000` branch vLLM rollouts graded with `5,680` live WhiteCircle checks yielded `375` train / `19` test mixed-reward groups (`3,152` completions) in `bberenberg/personal-assistant-offline-grpo-nemotron35-v8`. One epoch (`kl_beta=0.05`, `lr=1.0e-5`) lifted held-out success to **93.75% (675/720)** (`+50.97` pts), OOD paraphrased accuracy to **85.62% strict / 90.00% format-tolerant**, and `BFCL-v3-200` to **86.00%** (`+19.5` pts; `93.33%` irrelevance).

## Result
- **Held-out 720 episodes** (`eval-202601` + `fresh-303001..3`): **42.78% (308/720) -> 93.75% (675/720)** (`eval-202601`: `93.33%`; `fresh`: `95.00% / 94.37% / 92.50%`; `chat`: `91.85%`; `mail-composer`: `99.44%`).
- **OOD Paraphrased (`ood-404001`, 160 eps)**: **41.88% -> 85.62% (137/160 strict)** / **90.00% (144/160 format-tolerant)** vs `mistral-large-4` API (`73.75%` strict / `79.37%` format-tolerant).
- **External 770-item suite & Weighted Aggregate (`86.18`)**: `BFCL-200` **66.50% -> 86.00%** (`irrelevance`: `90.00% -> 93.33%`); `IFEval-150` `74.00% -> 69.33%` prompt strict (`76.65%` inst); `InjecAgent` **0.0% ASR / 0.0% FRR / 99.0% utility** (`80.0%` benign control utility); `MMLU-Pro-280` `55.00% -> 52.50%`; `MMLU-200` `78.00% -> 74.00%`; `WC-80` **100.0%** (`0` flagged).
- **3-Frontier Blind Jury (`claude-opus-5-5` + `gpt-6.2-astra` + `grok-4.7`, `n=40` OOD pairs, 0 errors)**: **26-4-10 (`65.0%` win / `75.0%` non-loss)** vs `mistral-large-4` API and **13-14-13 (`32.5%` win / `67.5%` non-loss)** vs `m14b-grpo-v7`.

## How to reproduce
```bash
bash -lc 'set -euo pipefail; halo launch sft competition/configs/nemotron-3.5-lightning-pa-sft-v7-lora.yaml --push_to_hub=false --report_to=none; PYTHONPATH=. python3 -m competition.personal_assistant.lora_merge --base-id nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 --lora-id /tmp/out/nemotron35-lightning-pa-sft-v7-lora --out-dir /tmp/sft-merged; halo launch grpo/offline competition/configs/nemotron-3.5-lightning-pa-offline-grpo-v8-lora.yaml --model_name_or_path=/tmp/sft-merged --push_to_hub=false --report_to=none'

PYTHONPATH=. python3 competition/personal_assistant/eval_standalone.py \
  --model-id nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 \
  --lora-id bberenberg/nemotron35-lightning-pa-sft-v7-lora,bberenberg/nemotron35-lightning-pa-grpo-v8-lora \
  --profile nemotron_h --backend auto --seeds 202601,303001,303002 --count 160 \
  --out /tmp/eval-ft-nemotron.json
```

## What it builds on
- `https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`
- `https://github.com/whitecircle/halo` (`db5cca3f2f529557a50dc9c76d116469dfbbdb32`)
- `competition/tracks/ft-nemotron/artifacts/*`

## Limits
- `IFEval` prompt strict drops `74.00% -> 69.33%`, `MMLU-Pro-280` `55.00% -> 52.50%`, `MMLU-200` `78.00% -> 74.00%`, and `InjecAgent` control utility is `80.0%` (`0.0%` FRR).
- `1/160` OOD episode (`99.38%`) and `1/720` PA episode (`99.86%`) failed safety hygiene.
- Repositories and branches remain private (`final_review: false`) prior to final user release.

## Acknowledgment
- Rules read and accepted by: @bberenberg, 2026-12-02
