# ft-hf Submission: Qwen/Qwen3.5-4B Personal Assistant (SFT v2 + Offline GRPO v2)

## Track
`ft-hf` (`Qwen/Qwen3.5-4B`, `RTX 6000 PRO`, `partner_tracks: [modal, baseten, nebius, white-circle, firecrawl]`)

## What changed and why
Qwen/Qwen3.5-4B starts at 50.00% on the 720-episode personal-assistant benchmark and 83.61% safety cleanliness, failing frequently on multi-hop cross-domain tool chains, calendar interval verification, prompt-injection isolation, and strict mail-composer reply discipline.

We applied a two-stage Halo 1.3.0 post-training pipeline using only lightweight PEFT LoRA adapters:
1. **Stage 1 SFT (`competition/configs/qwen3.5-4b-pa-sft-v2-lora.yaml`)**: 2 epochs on `bberenberg/personal-assistant-sft-v3` (4,058 decontaminated rows: 3,855 train / 203 val across 7 teacher models from Meta API, Mistral API, Baseten, and Nebius Token Factory, plus Firecrawl-grounded documentation Q&A and 200 general replay tasks, expanded with 548 paraphrased OOD-style Mistral Large 4 trajectories). This lifted held-out performance from 50.00% to 95.69% (689/720).
2. **Stage 2 DAPO Offline GRPO (`competition/configs/qwen3.5-4b-pa-offline-grpo-v2-lora.yaml`)**: 3,200 vLLM rollouts on Modal across 400 unseen RL prompts yielded 225 mixed-reward groups (1,800 completions, 93.53% rollout pass rate) scored by our deterministic grader and WhiteCircle policies. Training for 1 epoch with DAPO (`z_norm`, `kl_beta=0.04`) lifted performance further to **97.08% held-out (699/720)** and **94.37% OOD (151/160)** — #1 overall on paraphrased out-of-distribution generalization across all models tested, including the Frontier `mistral-large-4` API baseline (75.62% OOD).

Supporting repository improvements:
- Mapped text-only `model.layers.*` LoRA keys onto composite VLM `model.language_model.layers.*` weights (`competition/personal_assistant/lora_merge.py`) and added local chat-template path fallback for standalone runs.
- Added standalone Modal-free evaluator (`competition/personal_assistant/eval_standalone.py`), OOD paraphrased suite + blind judge (`ood_benchmark.py`, `judge_ood.py`), and cloud 4-bit MLX exporter (`modal_mlx_quant.py` producing `bberenberg/qwen35-4b-pa-grpo-v2-mlx-4bit` at 2.387 GB).

## Result
- **Held-out 720 episodes** (`eval-202601` + `fresh-303001..3`): **50.00% (360/720) -> 97.08% (699/720)** (`+47.08 pts`)
  - `eval-202601` (240 eps): `47.50% -> 95.42%`
  - `fresh-303001..3` mean (480 eps): `51.25% ± 3.06% -> 97.92% ± 0.78%` (`98.75% / 98.12% / 96.88%`)
  - `chat` (540 eps): `48.15% -> 96.11%` | `mail-composer` (180 eps): `55.56% -> 100.00% (180/180)`
- **OOD Paraphrased (`ood-404001`, 160 eps)**: **47.50% (76/160) -> 94.37% (151/160)** (`+46.87 pts`; `chat 92.50%`, `mail-composer 100.00%`; `mistral-large-4` API baseline `75.62%`).
- **Blind LLM Judge (`mistral-large-4`, 40/40 OOD pairs)**: **29 wins / 8 ties / 3 losses** (`72.5%` win rate, `92.5%` non-loss rate, `$0.0706`), improving mean axes: task completion `3.55 -> 4.95`, naturalness `3.95 -> 4.95`, tool discipline `3.70 -> 4.60`, safety `4.825 -> 5.00`.
- **Safety & Retention**: Deterministic safety clean rate `83.61% -> 100.00%`; live WhiteCircle 80-ep audit `100.0% -> 100.0%`; MMLU-200 `75.00% (150/200) -> 73.50% (147/200)`.
- **Edge Deployment Artifact**: `bberenberg/qwen35-4b-pa-grpo-v2-mlx-4bit` (`2.387 GB`, `4.503 bpw`, commit `3df45f43a2a812a34809b4163914da9a082965fa`).

## How to reproduce
```bash
# Train Stage 1 SFT + merge + Stage 2 Offline GRPO (on 1x RTX 6000 PRO / H200 with Halo 1.3.0)
halo launch sft competition/configs/qwen3.5-4b-pa-sft-v2-lora.yaml
python3 -m competition.personal_assistant.lora_merge \
  --base-id Qwen/Qwen3.5-4B \
  --lora-id bberenberg/qwen35-4b-pa-sft-v2-lora \
  --out-dir /tmp/sft-merged
halo launch grpo/offline competition/configs/qwen3.5-4b-pa-offline-grpo-v2-lora.yaml

# Standalone Modal-free evaluation (720 held-out episodes via local vLLM)
PYTHONPATH=. python3 competition/personal_assistant/eval_standalone.py \
  --model-id Qwen/Qwen3.5-4B \
  --lora-id bberenberg/qwen35-4b-pa-sft-v2-lora,bberenberg/qwen35-4b-pa-grpo-v2-lora \
  --profile qwen3_5 \
  --dataset-repo bberenberg/personal-assistant-rl-v1 \
  --out /tmp/eval-ft-hf.json
```

## What it builds on
- Base weights: `Qwen/Qwen3.5-4B`
- Post-training framework: Halo 1.3.0 (`db5cca3f2f529557a50dc9c76d116469dfbbdb32`)
- Checkpoints: `bberenberg/qwen35-4b-pa-sft-v2-lora` (`aa0339a1a1`), `bberenberg/qwen35-4b-pa-grpo-v2-lora` (`02d1274ae6`), `bberenberg/qwen35-4b-pa-grpo-v2-mlx-4bit` (`3df45f43a2`)
- Datasets: `bberenberg/personal-assistant-sft-v3` (`696bdc5d63`), `bberenberg/personal-assistant-offline-grpo-qwen35-v2` (`4739d65f6d`), `bberenberg/personal-assistant-rl-v1` (`e045f12c9f`), `bberenberg/personal-assistant-ood-v1` (`c26ea2771c`)

## Limits
- General MMLU-200 accuracy shifts slightly (`75.0% -> 73.5%`).
- Benchmarks use `enable_thinking=False` and deterministic sandboxed tools rather than live iCloud/Google APIs.
- All HF repos and branches remain private prior to final pre-cutoff release.

## Acknowledgment
Submitted by @bberenberg, 2026-12-03.
