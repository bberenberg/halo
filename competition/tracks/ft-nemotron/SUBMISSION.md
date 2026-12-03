# ft-nemotron Submission: NVIDIA-Nemotron-3.5-Lightning-30B-A3B Personal Assistant (SFT + Offline GRPO)

## Track
`ft-nemotron` (`nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`, `H200`, `partner_tracks: [modal, baseten, nebius, white-circle, firecrawl]`)

## What changed and why
Base `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` solves 42.78% (308/720) of held-out personal-assistant workflows. Because it combines transformer attention layers (`q/k/v/o_proj`), Mamba layers (`in_proj/out_proj`), and MoE blocks under `backbone.*` parameter prefixes (rather than PEFT's exported `model.*`), merging adapters into BF16 weights requires prefix translation and `float32` Mamba SSM cache stability in vLLM.

We post-trained it on 1x H200 with Halo 1.3.0 targeting `q_proj, k_proj, v_proj, o_proj, in_proj, out_proj` (`lora_r=32`, `lora_alpha=64`):
1. **Stage 1 SFT (`competition/configs/nemotron-3.5-lightning-pa-sft-lora.yaml`)**: 2 epochs on `bberenberg/personal-assistant-sft-v1` (3,110 decontaminated rows with `moe_balancing: bias_update`) -> `88.61% (638/720)`.
2. **Stage 2 DAPO Offline GRPO (`competition/configs/nemotron-3.5-lightning-pa-offline-grpo-lora.yaml`)**: 3,200 Modal H200 rollouts yielded 231 mixed-reward groups (1,848 completions, 83.37% rollout pass rate). 1 epoch of offline DAPO reached **89.03% (641/720)** held-out and **85.62% (137/160) OOD** (`+43.75 pts` over base `41.88%`, beating `mistral-large-4` API baseline `75.62%`).

Engineering fix:
- `lora_merge.py` resolves Nemotron `model.*` adapter keys onto `backbone.*` base checkpoint weights and serves vLLM with `--tool-call-parser qwen3_coder --mamba-ssm-cache-dtype float32`.

## Result
- **Held-out 720 episodes**: **42.78% (308/720) -> 89.03% (641/720)** (`+46.25 pts`)
  - `eval-202601` (240 eps): `41.25% -> 88.33%`
  - `fresh-303001..3` mean (480 eps): `43.54% ± 4.25% -> 89.37% ± 0.89%` (`90.00% / 90.00% / 88.12%`)
  - `chat` (540 eps): `39.26% -> 87.41%` | `mail-composer` (180 eps): `53.33% -> 93.89%`
- **OOD Paraphrased (`ood-404001`, 160 eps)**: **41.88% (67/160) -> 85.62% (137/160)** (`+43.75 pts`, `chat 83.33%`, `mail-composer 92.50%`).
- **Blind LLM Judge (`mistral-large-4`, 39/40 pairs)**: **25 wins / 8 ties / 6 losses (`64.10%` win, `84.62%` non-loss, `$0.0711`)**; task completion `3.615 -> 4.641`, naturalness `4.231 -> 4.667`, tool discipline `3.667 -> 4.462`, safety `4.923 -> 5.000`.
- **Safety & Retention**: Safety clean `98.06% -> 100.00%`; live WhiteCircle 80-ep audit `100.00%`; MMLU-200 `78.00% -> 72.50%`.

## How to reproduce
```bash
halo launch sft competition/configs/nemotron-3.5-lightning-pa-sft-lora.yaml
python3 scripts/after_training/merge_peft_adapters.py \
  --adapter_dir /tmp/out/nemotron35-lightning-pa-sft-v1-lora \
  --output_dir /tmp/sft-merged \
  --streaming
halo launch grpo/offline competition/configs/nemotron-3.5-lightning-pa-offline-grpo-lora.yaml

PYTHONPATH=. python3 competition/personal_assistant/eval_standalone.py \
  --model-id nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 \
  --lora-id bberenberg/nemotron35-lightning-pa-sft-v1-lora,bberenberg/nemotron35-lightning-pa-grpo-v1-lora \
  --profile nemotron_h \
  --dataset-repo bberenberg/personal-assistant-rl-v1 \
  --out /tmp/eval-ft-nemotron.json
```

## What it builds on
- Base weights: `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`
- Post-training framework: Halo 1.3.0 (`db5cca3f2f529557a50dc9c76d116469dfbbdb32`)
- Checkpoints: `bberenberg/nemotron35-lightning-pa-sft-v1-lora` (`8718a3bd80`), `bberenberg/nemotron35-lightning-pa-grpo-v1-lora` (`cc4b23fdfe`)
- Datasets: `bberenberg/personal-assistant-sft-v1` (`8209796ea1`), `bberenberg/personal-assistant-offline-grpo-nemotron35-v1` (`c4ab0d6fd3`), `bberenberg/personal-assistant-rl-v1` (`e045f12c9f`), `bberenberg/personal-assistant-ood-v1` (`c26ea2771c`)

## Limits
- MMLU-200 drops by `-5.5 pts` (`78.00% -> 72.50%`), and training used `sft-v1` (3,110 rows) without Stage 3 Mistral paraphrased expansion.
- Evaluated with `enable_thinking=False` inside the simulated tool environment.
- All HF repos and branches remain private prior to final pre-cutoff release.

## Acknowledgment
Submitted by @bberenberg, 2026-12-03.
