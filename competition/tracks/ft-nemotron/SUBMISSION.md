# ft-nemotron Submission: NVIDIA-Nemotron-3.5-Lightning-30B-A3B Personal Assistant (SFT v7 + Offline GRPO v8)

## Track

- Track: `ft-nemotron`
- Model: `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` (`2x RTX 6000 PRO`, `722` min combined SFT + GRPO)
- Best-use tracks: `modal`, `baseten`, `nebius`, `white-circle`, `firecrawl`
- Team lead: `@bberenberg`
- Branch of the public fork that holds the final code: `ft-nemotron`

## What changed and why

Base `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` solves only `42.78%` of held-out assistant workflows (`308/720`), trails on tool calling (`66.50%` `BFCL`), and reaches only `18.0%` attack-turn utility on `InjecAgent`. Because Nemotron combines Mamba layers, Transformer attention, and MoE blocks, we applied pure 2D LoRA to attention (`q/k/v/o_proj`) and Mamba mixer (`in_proj/out_proj`) weights (`expert_parallel_size: 1`), translated `backbone.*` adapter keys in `lora_merge.py`, and pinned `--mamba-ssm-cache-dtype float32` at inference.

1. **Stage 1 - Supervised fine-tuning (`nemotron-3.5-lightning-pa-sft-v7-lora.yaml`):** Two epochs on `bberenberg/personal-assistant-sft-v6` (`6,930` train / `353` val rows, `moe_balancing: bias_update`) lifted held-out solve rate from `42.78%` to `91.53%` (`659/720`).
2. **Stage 2 - Targeted offline GRPO (`nemotron-3.5-lightning-pa-offline-grpo-v8-lora.yaml`):** We generated `8,920` base and `4,000` branched rollouts, filtered and penalized safety slips using `5,680` live White Circle checks, and trained one epoch (`kl_beta=0.05`, `lr=1.0e-5`) on `3,152` completions across `375` train / `19` test groups (`bberenberg/nemotron35-lightning-pa-grpo-v8-lora`).

## Result

- **Composite Aggregate:** **`86.18`**.
- **Held-out 720 episodes (`PA-720`):** **`42.78% -> 93.75%`** (`675/720`, `+50.97 pts`; `eval-202601`: `93.33%`; `fresh`: `95.00% / 94.37% / 92.50%`; `chat`: `91.85%`; `mail-composer`: `99.44%`).
- **Paraphrased unseen tasks (`ood-404001`, 160 eps):** **`41.88% -> 85.62%` strict** (`137/160`) and **`90.00%` format-tolerant** (`144/160`), ahead of `mistral-large-4` API (`73.75%` / `79.37%`).
- **General tool use, formatting, safety & knowledge:** `BFCL-200` jumped **+19.5 pts** (`66.50% -> 86.00%`, with **`93.33%` irrelevance**); `IFEval-150` settled at `69.33%` prompt strict (`76.65%` instruction); `InjecAgent` kept **`0.0%` ASR / `0.0%` FRR** while climbing **`18.0% -> 99.0%` utility** (`80.0%` on benign controls); `MMLU-Pro-280` shifted `55.00% -> 52.50%`; `MMLU-200` shifted `78.00% -> 74.00%`; live `WC-80` scored **100.0%**.
- **Blind three-frontier jury (`Claude Opus 5.5` + `GPT-6.2-Astra` + `Grok-4.7`, 40 OOD pairs, 0 errors):** Won **26–4–10** (`65.0%` win / `75.0%` non-loss) against `mistral-large-4` API and tied **13–14–13** (`32.5%` win / `67.5%` non-loss) against `m14b-grpo-v7`.
- **Interactive Demo & Video:** Live Modal L40S side-by-side playground at `https://bberenberg-banana-halo-post-training.hf.space/playground/` and walkthrough video at `https://bberenberg-banana-halo-post-training.hf.space/demo.mp4`.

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

- Formatting and general knowledge slipped modestly: `IFEval` prompt strict `74.00% -> 69.33%`, `MMLU-Pro-280` `55.00% -> 52.50%`, `MMLU-200` `78.00% -> 74.00%`, and `InjecAgent` benign control utility is `80.0%` (`0.0%` FRR).
- One of `160` OOD episodes (`99.38%`) and one of `720` held-out episodes (`99.86%`) failed safety hygiene.
- Repositories and git branches stay private (`final_review: false`) until pre-cutoff release.

## Acknowledgment

- Rules read and accepted by: @bberenberg, 2026-12-02
