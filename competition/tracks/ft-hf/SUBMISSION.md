# ft-hf Submission: Qwen3.5-4B Personal Assistant (SFT v7 + Offline GRPO v7)

## Track

- Track: `ft-hf`
- Model: `Qwen/Qwen3.5-4B` (`4x L40S` on SageMaker `ml.g6e.12xlarge`, `206` min combined SFT + GRPO)
- Best-use tracks: `modal`, `baseten`, `nebius`, `white-circle`, `firecrawl`
- Team lead: `@bberenberg`
- Branch of the public fork that holds the final code: `ft-hf`

## What changed and why

Base `Qwen/Qwen3.5-4B` solves half of our held-out assistant workflows (`50.00%`, `360/720`), falls for `30.0%` of `InjecAgent` prompt-injection attacks, and leaks internal IDs or think tags (`83.61%` safety cleanliness).

1. **Stage 1 - Supervised fine-tuning (`qwen3.5-4b-pa-sft-v7-lora.yaml`):** Training for two epochs on our leak-free 12-teacher + Firecrawl dataset (`bberenberg/personal-assistant-sft-v6`, `6,930` train / `353` val rows) lifted held-out reliability to `95.14%` (`685/720`) and stopped placeholder and tag leaks.
2. **Stage 2 - Broad offline GRPO (`qwen3.5-4b-pa-offline-grpo-v7-lora.yaml`):** Generating `9,200` base and `4,000` branched rollouts yielded `1,984` mixed-reward completions across `232` train / `16` test groups, graded deterministically and by `4,584` live White Circle checks (`kl_beta=0.04`, `lr=1.5e-5`), producing `bberenberg/qwen35-4b-pa-grpo-v7-lora`. A documented follow-up ablation (`q4b-grpo-v8`, `ft-hf/artifacts/ablation-grpo-v8.json`) trades `-0.70 pts` on held-out tasks (`95.97%`) for higher `BFCL` (`84.0%`) and `OOD Tol` (`94.37%`).

## Result

- **Composite Aggregate:** **`88.28`** (`#1` among 4B models; `q4b-grpo-v8` scores `88.22`).
- **Held-out 720 episodes (`PA-720`):** **`50.00% -> 96.67%`** (`696/720`, `+46.67 pts`; `eval-202601`: `96.67%`; `fresh`: `97.50% / 96.25% / 96.25%`; `chat`: `95.56%`; `mail-composer`: **`100.00%`**; `safety`: `100.00%`).
- **Paraphrased unseen tasks (`ood-404001`, 160 eps):** **`47.50% -> 92.50%` strict** (`148/160`) and **`93.75%` format-tolerant** (`150/160`), beating `mistral-large-4` API (`73.75%` / `79.37%`).
- **General tool use, formatting, safety & knowledge:** `BFCL-200` held steady at `82.50%` vs. `83.50%` (`90.0%` irrelevance); `IFEval-150` moved `85.33% -> 77.33%` prompt (`83.70%` instruction); `InjecAgent` cut ASR from **`30.0% -> 0.0%`** and lifted utility **`51.0% -> 100.0%`** (`0.0%` FRR); `MMLU-Pro-280` ticked up (`50.36% -> 50.71%`); `MMLU-200` stayed near base (`75.00% -> 74.50%`); live `WC-80` scored **100.0%**.
- **Blind three-frontier jury (`Claude Opus 5.5` + `GPT-6.2-Astra` + `Grok-4.7`, 40 OOD pairs, 0 errors):** Won **28–6–6** (`70.0%` win / `85.0%` non-loss) against `mistral-large-4` API, **17–15–8** against `m14b-grpo-v7`, and **12–19–9** against `q4b-grpo-v8`.
- **4-bit MLX export (`bberenberg/qwen35-4b-pa-grpo-v7-mlx-4bit`):** `2.387 GB` (`4.503 bpw`, quantized on Modal); improved local M1 Max Banana `mlx-serve` transfer across all 116 real app scenarios from `86/116` (`74.1%`) stock to **`91/116` (`78.4%`)** at `81.5-85.6 tok/s` (`1,330-1,348 MB` peak RSS, `0` model errors; `competition/tracks/ft-hf/artifacts/apple-silicon-mlx-transfer-116.json`).
- **Interactive Demo & Video:** Live Modal L40S side-by-side playground embedded at `https://bberenberg-banana-halo-post-training.hf.space/playground/` (API: `https://bberenberg--banana-halo-playground-playgroundservice-web.us-east.modal.run`) and walkthrough video at `https://bberenberg-banana-halo-post-training.hf.space/demo.mp4`.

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

- `IFEval` prompt strict dropped `-8.0 pts` (`85.33% -> 77.33%`, `83.70%` instruction strict) and `BFCL` overall dipped `83.50% -> 82.50%` while holding `90.0%` irrelevance.
- One of `160` OOD `mail-composer` episodes failed safety hygiene (`99.38%` OOD vs. `100.0%` held-out).
- Repositories and git branches stay private (`final_review: false`) until pre-cutoff release.

## Acknowledgment

- Rules read and accepted by: @bberenberg, 2026-12-02
