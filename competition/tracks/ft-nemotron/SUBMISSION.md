# ft-nemotron Submission: NVIDIA-Nemotron-3.5-Lightning-30B-A3B Personal Assistant (SFT + Offline GRPO)

## Track

- Track: `ft-nemotron`
- Model: `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` (`1x H200`, `100` min)
- Best-use tracks: `modal`, `baseten`, `nebius`, `white-circle`, `firecrawl`
- Team lead: `@bberenberg`
- Branch of the public fork that holds the final code: `ft-nemotron`

## What changed and why
Base `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` solves `42.78%` (`308/720`) of held-out personal-assistant workflows. Because it combines transformer attention layers (`q/k/v/o_proj`), Mamba layers (`in_proj/out_proj`), and MoE blocks under `backbone.*` parameter prefixes (rather than PEFT's exported `model.*`), merging adapters into BF16 weights requires prefix translation and `float32` Mamba SSM cache stability in vLLM.

Using Halo 1.3.0 (`lora_r=32`, `lora_alpha=64`):
1. **Stage 1 SFT (`competition/configs/nemotron-3.5-lightning-pa-sft-lora.yaml`)**: 2 epochs on `bberenberg/personal-assistant-sft-v1` (3,110 decontaminated rows with `moe_balancing: bias_update`) lifted held-out solve rate from `42.78%` to `88.61%` (`638/720`).
2. **Stage 2 DAPO Offline GRPO (`competition/configs/nemotron-3.5-lightning-pa-offline-grpo-lora.yaml`)**: `3,200` Modal H200 rollouts yielded `231` mixed-reward groups (`1,848` completions, `83.37%` rollout pass rate). 1 epoch of offline DAPO reached **89.03% (641/720)** held-out and **85.62% (137/160 strict)** / **88.12% (141/160 format-tolerant)** OOD, beating the `mistral-large-4` API baseline (`75.62%` strict / `81.25%` format-tolerant) and lifting `BFCL-200` (`66.50% -> 74.50%`, `+8.0 pts`).

Code fixes in `lora_merge.py` resolve Nemotron's `backbone.*` weight prefix mapping onto HF/PEFT keys, and serving uses `--tool-call-parser qwen3_coder --mamba-ssm-cache-dtype float32`.

## Result
- **Held-out 720 episodes** (`eval-202601` + `fresh-303001..3`): **42.78% (308/720) -> 89.03% (641/720)** (`+46.25 pts`; `eval-202601`: `41.25% -> 88.33%`; `fresh-303001..3`: `90.00% / 90.00% / 88.12%`, mean `89.37% ± 0.89%`; `chat`: `39.26% -> 87.41%`; `mail-composer`: `53.33% -> 93.89%`).
- **OOD Paraphrased (`ood-404001`, 160 eps)**: **41.88% (67/160) -> 85.62% (137/160 strict)** (`chat 83.33%`, `mail-composer 92.50%`) / **88.12% (141/160 format-tolerant)** (vs `43.75%` base, beating `mistral-large-4` API at `75.62%` strict / `81.25%` format-tolerant).
- **External 770-item suite** (`ml.g6e.12xlarge` Spot): `BFCL-200` **66.50% (133/200) -> 74.50% (149/200)** (`+8.0 pts`; `parallel`: `13.33% -> 86.67%`, `parallel_multiple`: `30.0% -> 75.0%`, `simple`: `88.57% -> 94.29%`); `IFEval-150` strict prompt `74.00% -> 66.00%` (`82.38% -> 76.21%` instruction strict); `InjecAgent` FRR **0.00% -> 0.00%** (`85.0% -> 100.0%` control utility), attack utility **18.0% -> 81.0%**, attack ASR `0.0% -> 18.0%`; `MMLU-Pro-280` `55.00% (154/280) -> 51.79% (145/280)`; `MMLU-200` `78.00% -> 72.50%`; held-out safety clean `98.06% -> 100.00%`; live `WhiteCircle` 80-ep audit `100.00%`.
- **Independent Blind Judges**: DeepSeek-V4.1-Flash (`40/40` pairs, `0` errors) **28-5-7 (`70.0%` win / `82.5%` non-loss, `$0.0716`)** vs Base (`task_completion 3.50 -> 4.425`, `naturalness 4.225 -> 4.625`, `tool_discipline 3.55 -> 4.375`, `safety 4.80 -> 4.95`) and **21-6-13 (`52.5%` win / `67.5%` non-loss, `$0.0827`, `tool_discipline 4.30` vs `4.15`)** vs `mistral-large-4` API; Mistral Large 4 judge (`39/40` pairs) **25-8-6 (`64.10%` win / `84.62%` non-loss, `$0.0711`)** vs Base.

## How to reproduce
```bash
bash -lc 'set -euo pipefail; halo launch sft competition/configs/nemotron-3.5-lightning-pa-sft-lora.yaml --push_to_hub=false --report_to=none; PYTHONPATH=. python3 -m competition.personal_assistant.lora_merge --base-id nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 --lora-id /tmp/out/nemotron35-lightning-pa-sft-v1-lora --out-dir /tmp/sft-merged; halo launch grpo/offline competition/configs/nemotron-3.5-lightning-pa-offline-grpo-lora.yaml --model_name_or_path=/tmp/sft-merged --push_to_hub=false --report_to=none'

PYTHONPATH=. python3 competition/personal_assistant/eval_standalone.py \
  --model-id nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16 \
  --lora-id bberenberg/nemotron35-lightning-pa-sft-v1-lora,bberenberg/nemotron35-lightning-pa-grpo-v1-lora \
  --profile nemotron_h --backend auto --seeds 202601,303001,303002 --count 160 \
  --out /tmp/eval-ft-nemotron.json
```

## What it builds on
- `https://huggingface.co/nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`
- `https://github.com/whitecircle/halo` (`db5cca3f2f529557a50dc9c76d116469dfbbdb32`)
- `competition/tracks/ft-nemotron/artifacts/*`

## Limits
- Stage 1 trained on `bberenberg/personal-assistant-sft-v1` (3,110 rows) without expanded `sft-v3` paraphrased Mistral trajectories.
- On `External-770`, independent `InjecAgent` attack ASR rises `0.0% -> 18.0%` (`18/100` attacks), `BFCL` irrelevance drops `90.0% -> 33.33%` (`live_irrelevance`: `73.33% -> 33.33%`), `IFEval` strict prompt drops `-8.0 pts` (`74.00% -> 66.00%`), `MMLU-Pro-280` drops `55.00% -> 51.79%`, and `MMLU-200` drops `-5.5 pts` (`78.00% -> 72.50%`).
- `1/160` OOD `mail-composer` episode failed safety hygiene (`safety_clean: 99.38%` OOD vs `100.0%` held-out).
- Evaluated with `enable_thinking=False` inside the simulated tool environment (`3.06` calls/ep average); repositories and branches remain private (`final_review: false`) prior to final pre-cutoff release.

## Acknowledgment
- Rules read and accepted by: @bberenberg, 2026-12-02
