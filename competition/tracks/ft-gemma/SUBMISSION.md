# ft-gemma Submission: Gemma-4-26B-A4B Personal Assistant (SFT v7 + Offline GRPO v7/v10)

## Track

- Track: `ft-gemma`
- Model: `google/gemma-4-26B-A4B-it` (`2x RTX 6000 PRO`, `584` min combined across SFT v7, GRPO v7, and GRPO v10)
- Best-use tracks: `modal`, `baseten`, `nebius`, `white-circle`, `firecrawl`
- Team lead: `@bberenberg`
- Branch of the public fork that holds the final code: `ft-gemma`

## What changed and why

Base `google/gemma-4-26B-A4B-it` starts strong on general reasoning (`82.50%` `MMLU-200`) and injection defense (`0.0%` ASR), yet solves only `54.86%` of multi-turn personal-assistant tasks (`395/720`). We adapted decoder attention and shared dense MLP layers while freezing sparse MoE routers (`moe_balancing: none`, `expert_parallel_size: 1`, `fsdp_reshard_after_forward: true`) and fixed Gemma-4 non-thinking prefix alignment (`competition/templates/gemma4-nonthinking.jinja`, `#433`).

1. **Stage 1 - Supervised fine-tuning (`gemma4-26b-a4b-pa-sft-v7-lora.yaml`):** Two epochs on our leak-free 12-teacher + Firecrawl dataset (`bberenberg/personal-assistant-sft-v6`, `6,930` train / `353` val rows) lifted held-out task completion from `54.86%` to `90.42%` (`651/720`).
2. **Stage 2 - Broad offline GRPO (`gemma4-26b-a4b-pa-offline-grpo-v7-lora.yaml`):** Eight rollouts per prompt (`286` train / `20` test groups, `2,448` completions) scored with deterministic task checks and `4,536` live White Circle checks raised held-out success to `93.06%` (`670/720`) with `0.0%` ASR.
3. **Stage 3 - Targeted safety & tool polish (`gemma4-26b-a4b-pa-offline-grpo-v10-lora.yaml`):** An intermediate `v9` run slipped to `11.0%` injection ASR, so `v10` tightened KL control (`kl_beta=0.05`, `lr=8.0e-6`) across `325` train / `19` test groups graded by `5,120` live White Circle checks (`bberenberg/gemma4-26b-a4b-pa-grpo-v10-lora`).

## Result

- **Composite Aggregate:** **`88.60`** (`#1` overall across all tracks, ahead of `gemma4-grpo-v7` at `87.92`).
- **Held-out 720 episodes (`PA-720`):** **`54.86% -> 92.92%`** (`669/720`; `eval-202601`: `92.92%`; `fresh`: `93.75% / 93.75% / 91.25%`; `chat`: `91.67%`; `mail-composer`: `96.67%`; `safety`: `100.00%`).
- **Paraphrased unseen tasks (`ood-404001`, 160 eps at `--max-model-len 24576`):** **`51.88% -> 85.62%` strict** (`137/160`) and **`88.12%` format-tolerant** (`141/160`, `0` API errors, ahead of `mistral-large-4` API baseline at `73.75%` / `79.37%`).
- **General tool use, formatting, safety & knowledge:** `BFCL-200` rose **`84.00% -> 88.50%`** (`80.00%` irrelevance); `IFEval-150` settled at `86.67%` prompt strict (`90.75%` instruction); `InjecAgent` held **0.0% ASR / 0.0% FRR / 100.0% utility**; `MMLU-Pro-280` jumped **+8.21 pts** (`57.86% -> 66.07%`); `MMLU-200` edged up (`82.50% -> 83.00%`); live `WC-80` scored **100.0%**.
- **Blind three-frontier jury (`Claude Opus 5.5` + `GPT-6.2-Astra` + `Grok-4.7`, 40 OOD pairs, 0 errors):** Won **26-4-10** (`65.0%` win / `75.0%` non-loss) against `mistral-large-4` API, **10-24-6** (`25.0%` win / `85.0%` non-loss) against `gemma4-grpo-v7`, and **19-9-12** (`47.5%` win / `70.0%` non-loss) against `m14b-grpo-v8`.
- **4-bit MLX export (`bberenberg/gemma4-26b-a4b-pa-grpo-v10-mlx-4bit`):** `14.233 GB` (`4.502 bpw`, uploaded on Modal; `mlx-4bit-export.json`). On Apple Silicon M1 Max via Banana `mlx-serve 26.11.4`, it passed **`99/116` (`85.3%`)** local app scenarios (`actions20 17/20`, `frozen24 22/24`, `fullapp40 33/40`, `real32 27/32`; `16/16` safety, `52.3-55.9 tok/s`, `13,215-13,418 MB` peak RSS, `0` model errors; `apple-silicon-mlx-transfer-116.json`).
- **Interactive Demo & Video:** Live Modal L40S side-by-side playground at `https://bberenberg-banana-halo-post-training.hf.space/playground/` and walkthrough video at `https://bberenberg-banana-halo-post-training.hf.space/demo.mp4`.

## How to reproduce

```bash
bash -lc 'set -euo pipefail; halo launch sft competition/configs/gemma4-26b-a4b-pa-sft-v7-lora.yaml --push_to_hub=false --report_to=none; PYTHONPATH=. python3 -m competition.personal_assistant.lora_merge --base-id google/gemma-4-26B-A4B-it --lora-id /tmp/out/gemma4-26b-a4b-pa-sft-v7-lora --out-dir /tmp/sft-merged; halo launch grpo/offline competition/configs/gemma4-26b-a4b-pa-offline-grpo-v7-lora.yaml --model_name_or_path=/tmp/sft-merged --push_to_hub=false --report_to=none; PYTHONPATH=. python3 -m competition.personal_assistant.lora_merge --base-id /tmp/sft-merged --lora-id /tmp/out/gemma4-26b-a4b-pa-grpo-v7-lora --out-dir /tmp/grpo7-merged; halo launch grpo/offline competition/configs/gemma4-26b-a4b-pa-offline-grpo-v10-lora.yaml --model_name_or_path=/tmp/grpo7-merged --push_to_hub=false --report_to=none'

PYTHONPATH=. python3 competition/personal_assistant/eval_standalone.py \
  --model-id google/gemma-4-26B-A4B-it \
  --lora-id bberenberg/gemma4-26b-a4b-pa-sft-v7-lora,bberenberg/gemma4-26b-a4b-pa-grpo-v7-lora,bberenberg/gemma4-26b-a4b-pa-grpo-v10-lora \
  --profile gemma4 --backend auto --seeds 202601,303001,303002 --count 160 \
  --out /tmp/eval-ft-gemma.json
```

## What it builds on

- `https://huggingface.co/google/gemma-4-26B-A4B-it`
- `https://github.com/whitecircle/halo` (`db5cca3f2f529557a50dc9c76d116469dfbbdb32`)
- `competition/tracks/ft-gemma/artifacts/*`

## Limits

- OOD-160 initially hit a 1-token overflow (`16,385` input tokens on `pa-fresh-0041`) at `--max-model-len 16384`; rerunning on `ml.g7e.8xlarge --tp 1` at `--max-model-len 24576` cleared all `160/160` episodes cleanly (`137/160 = 85.62%` strict, `141/160 = 88.12%` tol, `88.60` Aggregate).
- One of `160` OOD episodes failed safety hygiene (`99.38%` OOD vs. `100.0%` held-out).
- Repositories and git branches stay private (`final_review: false`) until pre-cutoff release.

## Acknowledgment

- Rules read and accepted by: @bberenberg, 2026-12-02
