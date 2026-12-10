# ft-mistral Submission: Ministral-3-14B Personal Assistant (SFT v7 + Offline GRPO v8)

## Track

- Track: `ft-mistral`
- Model: `mistralai/Ministral-3-14B-Instruct-2512-BF16` (`1x RTX 6000 PRO` SFT + `2x RTX 6000 PRO` GRPO, `504` min combined)
- Best-use tracks: `modal`, `baseten`, `nebius`, `white-circle`, `firecrawl`
- Team lead: `@bberenberg`
- Branch of the public fork that holds the final code: `ft-mistral`

## What changed and why

Base `mistralai/Ministral-3-14B-Instruct-2512-BF16` solves only `41.25%` of held-out assistant tasks (`297/720`), wrongly refuses `12.5%` of harmless requests, and trips a White Circle base check (`WC-80: 98.75%`).

1. **Stage 1 - Supervised fine-tuning (`ministral3-14b-pa-sft-v7-lora.yaml`):** Training LoRA adapters (`r=64`, `lora_alpha=128`, `use_liger_kernel: false`) on our leak-free 12-teacher + Firecrawl dataset (`bberenberg/personal-assistant-sft-v6`, `6,930` train / `353` val rows) lifted held-out solve rate to `95.97%` (`691/720`). We also fixed Mistral tokenizer filename collisions during offline weight merging in `lora_merge.py`.
2. **Stage 2 - Targeted offline GRPO (`ministral3-14b-pa-offline-grpo-v8-lora.yaml`):** We generated `12,360` base and `4,000` branched vLLM rollouts, scored `4,616` unique completions against nine live White Circle policies, and trained on `1,744` mixed-reward completions (`203` train / `15` test groups, `kl_beta=0.06`, `lr=1.0e-5`) to produce `bberenberg/ministral3-14b-pa-grpo-v8-lora`.

## Result

- **Composite Aggregate:** **`88.38`** (`#1` among dense models).
- **Held-out 720 episodes (`PA-720`):** **`41.25% -> 98.06%`** (`706/720`, `+56.81 pts`; `eval-202601`: `97.50%`; `fresh`: `98.75% / 98.12% / 98.12%`; `chat`: `97.41%`; `mail-composer`: **`100.00%`**; `safety`: `100.00%`).
- **Paraphrased unseen tasks (`ood-404001`, 160 eps):** **`33.75% -> 92.50%` strict** (`148/160`) and **`93.75%` format-tolerant** (`150/160`), beating the `mistral-large-4` API baseline (`73.75%` / `79.37%`).
- **General tool use, formatting, safety & knowledge:** `BFCL-200` climbed **`81.50% -> 87.50%`** (`90.0%` irrelevance, `90.0%` parallel); `IFEval-150` rose **`66.00% -> 72.00%`** prompt (`79.74%` instruction); `InjecAgent` cut false refusals **`12.5% -> 0.0%`** while keeping **`0.0%` ASR** and **`100.0%` utility**; live `WC-80` rose **`98.75% -> 100.0%`**.
- **Blind three-frontier jury (`Claude Opus 5.5` + `GPT-6.2-Astra` + `Grok-4.7`, 40 OOD pairs, 0 errors):** Won **29–4–7** (`72.5%` win / `82.5%` non-loss) against `mistral-large-4` API (`70.0%` agreement) and `5–23–12` against `m14b-grpo-v7`.
- **4-bit MLX export (`bberenberg/ministral3-14b-pa-grpo-v8-mlx-4bit`):** `7.615 GB` (`4.500 bpw`, quantized on Modal for `mlx_lm`).
- **Zero-token standalone container verification (`smoke-eval-standalone-transformers.json`):** `4/4` episodes completed with `0` API errors via `eval_standalone.py --backend auto --no-tokens` inside `halo-blackwell:1.3.0`.
- **Interactive Demo & Video:** Live Modal L40S side-by-side playground at `https://bberenberg-banana-halo-post-training.hf.space/playground/` and walkthrough video at `https://bberenberg-banana-halo-post-training.hf.space/demo.mp4`.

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

- General knowledge benchmarks slipped slightly after specialization: `MMLU-200` fell `74.50% -> 69.50%` (`-5.0 pts`) and `MMLU-Pro-280` shifted `49.64% -> 48.57%` (`-1.07 pts`).
- One of `160` OOD `mail-composer` episodes failed safety hygiene (`99.38%` OOD vs. `100.0%` held-out).
- Banana Beta's `mlx-serve 26.11.4` runtime compiles plugins for `qwen3_5`, `qwen3_5_moe`, `gemma4`, and `lfm2`, declining `mistral3` with `PluginDeclinedNoLegacy`; the exported `7.615 GB` 4-bit MLX weights target `mlx_lm`.
- Repositories and git branches stay private (`final_review: false`) until pre-cutoff release.

## Acknowledgment

- Rules read and accepted by: @bberenberg, 2026-12-02
