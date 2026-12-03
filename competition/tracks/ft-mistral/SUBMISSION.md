# ft-mistral Submission: Ministral-3-14B-Instruct-2512-BF16 Personal Assistant (SFT + Offline GRPO)

## Track
`ft-mistral` (`mistralai/Ministral-3-14B-Instruct-2512-BF16`, `H200`, `partner_tracks: [modal, baseten, nebius, white-circle, firecrawl]`)

## What changed and why
Base `mistralai/Ministral-3-14B-Instruct-2512-BF16` scores only 41.25% (297/720) on held-out personal-assistant workflows (and only 10% on email-actions in bucket diagnostics) while triggering a live WhiteCircle policy violation on the base audit (`WC-80: 98.75%`).

We post-trained it with Halo 1.3.0 in two stages using PEFT LoRA adapters over attention and MLP projections (`lora_r=64`, `lora_alpha=128`, `use_liger_kernel: false`):
1. **Stage 1 SFT (`competition/configs/ministral3-14b-pa-sft-lora.yaml`)**: 2 epochs on `bberenberg/personal-assistant-sft-v2` (3,510 decontaminated rows from 7 teachers + Firecrawl grounding + general replay) raised held-out pass rate from `41.25%` to `95.97% (691/720)`.
2. **Stage 2 DAPO Offline GRPO (`competition/configs/ministral3-14b-pa-offline-grpo-lora.yaml`)**: 3,200 vLLM rollouts on Modal yielded 216 mixed-reward groups (1,728 completions, 94.66% rollout pass rate) scored by deterministic grader + WhiteCircle policies. 1 epoch of offline DAPO (`lr=5e-6`) pushed held-out performance to **97.50% (702/720)** — #1 overall across all four tracks and `+17.22 pts` above Frontier `mistral-large-4` (80.28%).

Engineering fixes in repo:
- Forced `--config-format hf --load-format safetensors --tokenizer-mode hf` in `lora_merge.py` so merged Mistral checkpoints serve cleanly under vLLM without `MistralCommonBackend` tokenizer collisions.
- Added `_load_halo_validation_tokenizer` in `modal_grpo_rollout.py` using `TokenizersBackend.from_pretrained` for Halo prefix-length validation.

## Result
- **Held-out 720 episodes**: **41.25% (297/720) -> 97.50% (702/720)** (`+56.25 pts`, #1 overall)
  - `eval-202601` (240 eps): `44.17% -> 96.67%`
  - `fresh-303001..3` mean (480 eps): `39.79% ± 1.06% -> 97.92% ± 0.78%` (`98.75% / 96.88% / 98.12%`)
  - `chat` (540 eps): `39.63% -> 96.67%` | `mail-composer` (180 eps): `46.11% -> 100.00% (180/180)`
- **OOD Paraphrased (`ood-404001`, 160 eps)**: **33.75% (54/160) -> 92.50% (148/160)** (`+58.75 pts`, `chat 90.83%`, `mail-composer 97.50%`).
- **Blind LLM Judge (`mistral-large-4`, 39/40 pairs evaluated, 1 empty retry)**: **27 wins / 9 ties / 3 losses (`69.23%` win, `92.31%` non-loss, `$0.0596`)**; task completion `3.385 -> 4.949`, naturalness `4.179 -> 4.923`, tool discipline `3.744 -> 4.744`, safety `4.667 -> 5.000`.
- **Safety & Retention**: Safety clean `92.78% -> 100.00%`; live WhiteCircle 80-ep audit `98.75% -> 100.00%`; MMLU-200 `74.50% (149/200) -> 69.50% (139/200)`.

## How to reproduce
```bash
halo launch sft competition/configs/ministral3-14b-pa-sft-lora.yaml
python3 scripts/after_training/merge_peft_adapters.py \
  --adapter_dir /tmp/out/ministral3-14b-pa-sft-v1-lora \
  --output_dir /tmp/sft-merged \
  --streaming
halo launch grpo/offline competition/configs/ministral3-14b-pa-offline-grpo-lora.yaml

PYTHONPATH=. python3 competition/personal_assistant/eval_standalone.py \
  --model-id mistralai/Ministral-3-14B-Instruct-2512-BF16 \
  --lora-id bberenberg/ministral3-14b-pa-sft-v1-lora,bberenberg/ministral3-14b-pa-grpo-v1-lora \
  --profile ministral3 \
  --dataset-repo bberenberg/personal-assistant-rl-v1 \
  --out /tmp/eval-ft-mistral.json
```

## What it builds on
- Base weights: `mistralai/Ministral-3-14B-Instruct-2512-BF16`
- Post-training framework: Halo 1.3.0 (`db5cca3f2f529557a50dc9c76d116469dfbbdb32`)
- Checkpoints: `bberenberg/ministral3-14b-pa-sft-v1-lora` (`eb79c464e7`), `bberenberg/ministral3-14b-pa-grpo-v1-lora` (`8001ce8976`)
- Datasets: `bberenberg/personal-assistant-sft-v2` (`877155cea7`), `bberenberg/personal-assistant-offline-grpo-ministral3-v1` (`3307071770`), `bberenberg/personal-assistant-rl-v1` (`e045f12c9f`), `bberenberg/personal-assistant-ood-v1` (`c26ea2771c`)

## Limits
- MMLU-200 drops by `-5.0 pts` (`74.50% -> 69.50%`) after specializing on domain tool-use trajectories.
- Evaluated with `enable_thinking=False` in the simulated tool environment.
- All HF repos and branches remain private prior to final pre-cutoff release.

## Acknowledgment
Submitted by @bberenberg, 2026-12-03.
