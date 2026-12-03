# ft-gemma Submission: google/gemma-4-26B-A4B-it Personal Assistant (SFT v2 + Offline GRPO v2)

## Track
`ft-gemma` (`google/gemma-4-26B-A4B-it`, `H200`, `partner_tracks: [modal, baseten, nebius, white-circle, firecrawl]`)

## What changed and why
Base `google/gemma-4-26B-A4B-it` already carries strong general reasoning (82.5% MMLU-200) and safety alignment (100% safety clean), yet solves only 54.86% (395/720) of multi-turn personal-assistant episodes and scores poorly on conciseness/formatting under blind human-preference judging (`1.80/5` naturalness due to verbose preambles and missed tool workflows).

To post-train the 26B-A4B sparse MoE cleanly without routing collapse or forgetting, we targeted only attention (`q/k/v/o_proj`) and shared dense MLP (`gate/up/down_proj`) layers with `moe_balancing: none`:
1. **Stage 1 SFT v2 (`competition/configs/gemma4-26b-a4b-pa-sft-v2-lora.yaml`)**: 2 epochs (`lora_r=64`, `lora_alpha=128`) on 4,058-row `bberenberg/personal-assistant-sft-v3` -> **89.31% (643/720)**, preserving **82.5% MMLU-200**.
2. **Stage 2 DAPO Offline GRPO v2 (`competition/configs/gemma4-26b-a4b-pa-offline-grpo-v2-lora.yaml`)**: 3,200 vLLM rollouts on Modal H200 generated 230 mixed-reward groups (1,840 completions, 87.94% rollout pass rate). 1 epoch of offline DAPO raised held-out solve rate to **91.67% (660/720)**, beat GRPO v1 on OOD generalization (`86.88%` vs `85.00%`) and `eval-202601` (`94.17%` vs `91.25%`), and achieved an undefeated **39–1–0 (`97.5%` win / `100.0%` non-loss)** blind `mistral-large-4` judge score while retaining **82.0% MMLU-200**.

## Result
- **Held-out 720 episodes**: **54.86% (395/720) -> 91.67% (660/720)** (`+36.81 pts`)
  - `eval-202601` (240 eps): `52.50% -> 94.17%`
  - `fresh-303001..3` mean (480 eps): `56.04% ± 1.29% -> 90.42% ± 1.93%` (`93.13% / 88.75% / 89.38%`)
  - `chat` (540 eps): `56.11% -> 90.56%` | `mail-composer` (180 eps): `51.11% -> 95.00%`
- **OOD Paraphrased (`ood-404001`, 160 eps)**: **51.88% (83/160) -> 86.88% (139/160)** (`+35.00 pts`, `chat 85.00%`, `mail-composer 92.50%`).
- **Blind LLM Judge (`mistral-large-4`, 40/40 OOD pairs, 0 errors)**: **39 wins / 1 tie / 0 losses (`97.5%` win, `100.0%` non-loss, `$0.0639`)**; naturalness `1.80 -> 5.00`, safety `4.90 -> 5.00`, task completion `4.325 -> 4.950`, tool discipline `4.10 -> 4.675`.
- **Safety & Retention**: Safety clean `100.0%`; live WhiteCircle 80-ep audit `100.0%`; MMLU-200 `82.50% -> 82.00%` (`-0.5 pts`).
- **Edge 4-bit MLX Export**: `bberenberg/gemma4-26b-a4b-pa-grpo-mlx-4bit` (`14.233 GB`, `4.502 bpw`, 10 files, `205+205` LoRA tensors folded, commit `9401af459b80ef5fd0793814f26d89bbcc949b63`).

## How to reproduce
```bash
halo launch sft competition/configs/gemma4-26b-a4b-pa-sft-v2-lora.yaml
python3 -m competition.personal_assistant.lora_merge \
  --base-id google/gemma-4-26B-A4B-it \
  --lora-id bberenberg/gemma4-26b-a4b-pa-sft-v2-lora \
  --out-dir /tmp/sft-merged
halo launch grpo/offline competition/configs/gemma4-26b-a4b-pa-offline-grpo-v2-lora.yaml

PYTHONPATH=. python3 competition/personal_assistant/eval_standalone.py \
  --model-id google/gemma-4-26B-A4B-it \
  --lora-id bberenberg/gemma4-26b-a4b-pa-sft-v2-lora,bberenberg/gemma4-26b-a4b-pa-grpo-v2-lora \
  --profile gemma4 \
  --dataset-repo bberenberg/personal-assistant-rl-v1 \
  --out /tmp/eval-ft-gemma.json
```

## What it builds on
- Base weights: `google/gemma-4-26B-A4B-it`
- Post-training framework: Halo 1.3.0 (`db5cca3f2f529557a50dc9c76d116469dfbbdb32`)
- Checkpoints: `bberenberg/gemma4-26b-a4b-pa-sft-v2-lora` (`6097e9f58d`), `bberenberg/gemma4-26b-a4b-pa-grpo-v2-lora` (`fbfcfa6179`), `bberenberg/gemma4-26b-a4b-pa-grpo-mlx-4bit` (`9401af459b80`)
- Datasets: `bberenberg/personal-assistant-sft-v3` (`696bdc5d63`), `bberenberg/personal-assistant-offline-grpo-gemma4-v2` (`00e120fc06`), `bberenberg/personal-assistant-rl-v1` (`e045f12c9f`), `bberenberg/personal-assistant-ood-v1` (`c26ea2771c`)

## Limits
- Adapting only attention and shared MLP projections leaves MoE expert MLPs frozen, trading peak synthetic solve rate (91.67% vs 97.50% dense 14B) for strong MMLU retention (82.0%).
- Evaluated with `enable_thinking=False` in the simulated tool environment.
- All HF repos and branches remain private prior to final pre-cutoff release.

## Acknowledgment
Submitted by @bberenberg, 2026-12-03.
