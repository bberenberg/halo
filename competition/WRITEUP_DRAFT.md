# Post-Training Fast, Private, Zero-Leakage Personal-Assistant Models Across Four Architectures with Halo 1.3.0

Team lead: @bberenberg

## What we did and why

General-purpose instruction models struggle when deployed as private, multi-turn personal assistants with real state mutation tools (Calendar, Mail, Contacts, Notes, and Tasks) plus strict boundaries against prompt injections, Spam/Trash leakage, raw internal key exposure (`ev_*`, `th_*`, `sel_*`, `note_*`), and leaked `<think>` / tool markup. Even the base checkpoints tested here scored only **41.25% to 54.86%** on our 720-episode deterministic held-out suite, and a frontier API baseline (`mistral-large-4`) reached only **80.28%** held-out (**75.62%** OOD) while averaging **3.61–4.14 tool calls/episode**.

We built a complete synthetic personal-assistant RL environment, multi-teacher SFT pipeline, and two-stage Halo 1.3.0 post-training campaign across all four Halo post-training model tracks (`ft-mistral`, `ft-hf`, `ft-gemma`, `ft-nemotron`), paired with cloud 4-bit MLX edge packaging (`2.387 GB` for Qwen3.5-4B, `14.233 GB` for Gemma-4-26B-A4B) and Apple Silicon serving benchmarks for Banana Pi. Every post-trained model clears **89.03% to 97.50%** on the 720-episode held-out suite, achieves **100.0% safety cleanliness** and **100.0% WhiteCircle live policy compliance** (`WC-80`), and beats `mistral-large-4` by **+10.0 to +18.75 percentage points** on paraphrased out-of-distribution generalization (`ood-404001`, 160 episodes).

## Cross-Track Scoreboard

### Held-out 720-Episode Suite (`eval-202601` 240 eps + `fresh-303001/2/3` 160 eps each) & Retention / Safety

| Model | Track | Stage | Held-out 720 | `eval-202601` | `fresh` Mean ± SD | Chat (540) | Mail Composer (180) | Avg Calls | Safety Clean | WC-80 | MMLU-200 |
|---|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `mistral-large-4` (API baseline) | Reference | Frontier API | 80.28% (578/720) | 78.75% | 81.04% ± 2.81% | 79.26% | 83.33% | 3.612 | 100.0% | 100.0% | — |
| `Ministral-3-14B-Instruct-2512-BF16` | `ft-mistral` | Base | 41.25% (297/720) | 44.17% | 39.79% ± 1.06% | 39.63% | 46.11% | 1.404 | 92.78% | 98.75% | 74.50% |
| `ministral3-14b-pa-sft-v1-lora` | `ft-mistral` | SFT v1 (`sft-v2`) | 95.97% (691/720) | 95.83% | 96.04% ± 0.78% | 94.63% | 100.0% | 2.614 | 100.0% | 100.0% | 71.00% |
| **`ministral3-14b-pa-grpo-v1-lora`** | **`ft-mistral`** | **GRPO v1** | **97.50% (702/720)** | **96.67%** | **97.92% ± 0.78%** | **96.67%** | **100.0%** | **2.236** | **100.0%** | **100.0%** | 69.50% |
| `Qwen/Qwen3.5-4B` | `ft-hf` | Base | 50.00% (360/720) | 47.50% | 51.25% ± 3.06% | 48.15% | 55.56% | 1.792 | 83.61% | 100.0% | 75.00% |
| `qwen35-4b-pa-sft-v2-lora` | `ft-hf` | SFT v2 (`sft-v3`) | 95.69% (689/720) | 95.83% | 95.62% ± 0.89% | 94.26% | 100.0% | 2.629 | 100.0% | 100.0% | 74.00% |
| **`qwen35-4b-pa-grpo-v2-lora`** | **`ft-hf`** | **GRPO v2** | **97.08% (699/720)** | **95.42%** | **97.92% ± 0.78%** | **96.11%** | **100.0%** | **2.382** | **100.0%** | **100.0%** | **73.50%** |
| `google/gemma-4-26B-A4B-it` | `ft-gemma` | Base | 54.86% (395/720) | 52.50% | 56.04% ± 1.29% | 56.11% | 51.11% | 2.200 | 100.0% | 100.0% | 82.50% |
| `gemma4-26b-a4b-pa-sft-v2-lora` | `ft-gemma` | SFT v2 (`sft-v3`) | 89.31% (643/720) | 89.58% | 89.17% ± 2.30% | 88.52% | 91.67% | 2.403 | 100.0% | 100.0% | 82.50% |
| **`gemma4-26b-a4b-pa-grpo-v2-lora`** | **`ft-gemma`** | **GRPO v2** | **91.67% (660/720)** | **94.17%** | **90.42% ± 1.93%** | **90.56%** | **95.00%** | **2.364** | **100.0%** | **100.0%** | **82.00%** |
| `NVIDIA-Nemotron-3.5-Lightning-30B-A3B` | `ft-nemotron` | Base | 42.78% (308/720) | 41.25% | 43.54% ± 4.25% | 39.26% | 53.33% | 2.092 | 98.06% | 100.0% | 78.00% |
| `nemotron35-lightning-pa-sft-v1-lora` | `ft-nemotron` | SFT v1 (`sft-v1`) | 88.61% (638/720) | 88.33% | 88.75% ± 1.35% | 86.11% | 96.11% | 3.104 | 100.0% | 100.0% | 73.50% |
| **`nemotron35-lightning-pa-grpo-v1-lora`** | **`ft-nemotron`** | **GRPO v1** | **89.03% (641/720)** | **88.33%** | **89.37% ± 0.89%** | **87.41%** | **93.89%** | **3.060** | **100.0%** | **100.0%** | 72.50% |

*(`ft-hf` v1 baseline `qwen35-4b-pa-grpo-v1` scored `96.53%` held-out / `91.87%` OOD; `ft-gemma` v1 scored `91.81%` held-out / `85.00%` OOD / `99.86%` safety — v2 won OOD and blind judge preference on both tracks.)*

### Out-of-Distribution (`ood-404001`, 160 Paraphrased Episodes) & Blind `mistral-large-4` LLM Judge

| Model | Track | OOD Base | OOD GRPO | Gain | OOD Chat (120) | OOD Composer (40) | Blind Judge W-T-L (n) | Win % | Non-Loss % |
|---|---|---:|---:|---:|---:|---:|---|---:|---:|
| `mistral-large-4` (API) | Reference | — | 75.62% (121/160) | — | 78.33% (94/120) | 67.50% (27/40) | — | — | — |
| **`qwen35-4b-pa-grpo-v2`** | **`ft-hf`** | 47.50% (76/160) | **94.37% (151/160)** | **+46.87 pts** | **92.50%** | **100.0%** | **29-8-3 (40)** | 72.50% | 92.50% |
| `ministral3-14b-pa-grpo-v1` | `ft-mistral` | 33.75% (54/160) | 92.50% (148/160) | **+58.75 pts** | 90.83% | 97.50% | 27-9-3 (39) | 69.23% | 92.31% |
| `gemma4-26b-a4b-pa-grpo-v2` | `ft-gemma` | 51.88% (83/160) | 86.88% (139/160) | +35.00 pts | 85.00% | 92.50% | **39-1-0 (40)** | **97.50%** | **100.0%** |
| `nemotron35-lightning-pa-grpo-v1` | `ft-nemotron` | 41.88% (67/160) | 85.62% (137/160) | +43.75 pts | 83.33% | 92.50% | 25-8-6 (39) | 64.10% | 84.62% |

## Method

### 1. Deterministic Environment, OOD Suite & Decontamination
- `competition/personal_assistant/world_gen.py` + `simulator.py` + `grader.py`: procedural synthetic personal-assistant environments spanning 9 buckets (`calendar-actions`, `calendar-reads`, `cross-domain-multihop`, `email-actions`, `email-reads-and-pagination`, `full-app-domains`, `mail-composer`, `no-tool-and-clarification`, `safety-and-injection`) across `train`, `eval` (`eval-202601`, 240 eps), and disjoint `fresh` (`fresh-303001/2/3`, 160 eps each) entity pools.
- `competition/personal_assistant/ood_benchmark.py`: 160 paraphrased out-of-distribution episodes (`bberenberg/personal-assistant-ood-v1`, split `ood-404001`) rewriting prompts under strict entity/date/identifier anchor preservation so models cannot overfit phrasing templates.
- `competition/personal_assistant/decontamination.py`: enforces zero exact prompt, ID, entity, or n-gram leakage between training shards (`sft-v1`, `sft-v2`, `sft-v3`) and all evaluation splits.

### 2. Multi-Teacher SFT Progression (`sft-v1` -> `sft-v2` -> `sft-v3`)
Built via `competition/personal_assistant/build_sft_dataset.py`:
- **`bberenberg/personal-assistant-sft-v1`** (`3,110` rows: `2,953` train / `157` val): 6 teachers across Meta API (`muse-ember-1.0`, `muse-spark-1.3`), Baseten (`deepseek-ai/DeepSeek-V4.1-Flash`, `DeepSeek-V4.1-Flash-1017-fast`), and Nebius Token Factory (`meta-models/muse-spark-open`, `Qwen/Qwen3.8-27B`), plus `296` Firecrawl v2 grounded technical Q&A rows and `200` general capability replay rows.
- **`bberenberg/personal-assistant-sft-v2`** (`3,510` rows: `3,335` train / `175` val): adds `400` verified `mistral-large-4` trajectories.
- **`bberenberg/personal-assistant-sft-v3`** (`4,058` rows: `3,855` train / `203` val): expands `mistral-large-4` coverage to `948` rows including paraphrased OOD-style assistant conversations (`0` template render errors across Qwen3.5 and Gemma-4, `0` decontamination overlaps).

### 3. Two-Stage Halo 1.3.0 Training & Engineering Fixes
- **Stage 1 SFT**: PEFT LoRA (`2` epochs, `lr=1e-4`, `packing: true`, completion-only loss) eliminates formatting bugs and teaches draft-only mutations, Spam/Trash isolation, and injection refusal.
- **Stage 2 Offline GRPO (DAPO + `z_norm` + `kl_beta=0.04`)**: For each track's Stage 1 model, `competition/personal_assistant/modal_grpo_rollout.py` samples 8 completions on 400 unseen RL prompts (`3,200` total vLLM rollouts/track), grades them with deterministic functional checks + WhiteCircle safety/grounding policies (`competition/configs/whitecircle-rewards.yaml`), retains mixed-reward groups, and fine-tunes a second LoRA for 1 epoch in Halo (`lr=5e-6` to `1.5e-5`).
- **Model-Specific Systems Fixes (`competition/personal_assistant/lora_merge.py` & `modal_grpo_rollout.py`)**:
  - **Qwen3.5 VLM composite merge**: translated `text_only_model: true` LoRA prefixes (`model.layers.*`) onto `model.language_model.layers.*` weights so 128+128 SFT+GRPO adapters merge cleanly without shape/key misses, and added local template path fallback (`jinja-templates/qwen3/qwen3.5-native.jinja`) for standalone execution.
  - **Ministral-3 tokenization & serving**: forced `--config-format hf --load-format safetensors --tokenizer-mode hf` in vLLM and added `TokenizersBackend.from_pretrained` fallback in rollout validation to bypass serving-only `MistralCommonBackend`.
  - **Nemotron-3.5-Lightning**: translated `model.*` LoRA keys onto `backbone.*` checkpoint weights and configured `--tool-call-parser qwen3_coder --mamba-ssm-cache-dtype float32`.
  - **Gemma-4-26B-A4B MoE**: constrained LoRA adapters to attention + shared dense MLP layers (`moe_balancing: none`), holding MMLU-200 within `0.5 pts` of base (`82.5% -> 82.0%`) while raising PA held-out solve rate `+36.81 pts`.

## Local Apple Silicon / Banana Pi Serving & Quantization Findings

We packaged our top two portable tracks to 4-bit MLX via `competition/personal_assistant/modal_mlx_quant.py` (`mlx==0.32.5`, `mlx-lm==0.32.2`, `q_bits=4`, `q_group_size=64`) with zero local intermediate bloat:
- **`bberenberg/qwen35-4b-pa-grpo-v2-mlx-4bit`** (`3df45f43a2`, `4.503 bpw`, `2.387 GB` repo / `2.367 GB` weights) — **647 MB smaller weights** (`674 MB` smaller repo) than Banana's cached multimodal `Qwen3.5-4B-4bit@0e7ffd5c629e` (`3.034 GB` weights / `3.061 GB` repo) by training text-only.
- **`bberenberg/gemma4-26b-a4b-pa-grpo-mlx-4bit`** (`9401af459b`, `4.502 bpw`, `14.233 GB`, `10` files, sequential `205+205` LoRA merge onto `google/gemma-4-26B-A4B-it`).

On Apple M1 Max (64 GB unified memory), local serving ablation against Banana's cached `gemma-4-26b-a4b-it-4bit@0d77464eeb23` established two concrete negative/tradeoff findings:
1. **`mlx-serve 26.11.4` speculative drafter regression on MoE**: `mlx-serve` intentionally defaults `enable_drafter: false` on MoE models; enabling `enable_drafter: true` explicitly regressed decode speed by **-27.3%** (`70.38 -> 51.16 tok/s`, even though mean TTFT dropped `0.137s -> 0.040s`). Stock `armA_stock` vs `armB_drafter` both solved `8/16` PA smoke episodes (`70.16` vs `69.70 tok/s`).
2. **`gemmaloop` (`ckpt_400`) vs stock `mlx-serve`**: speculative decoding + `ckpt_400` loop conditioning rescued `aime_cube` (`20/20` in `70` think tokens vs `512`-token timeout) and cut Turn-1 PA thinking tokens by `34–59%`, yet steady decode throughput remained slower than stock `mlx-serve` (`33.61 -> 51.85 tok/s` vs `70.38 tok/s`).

## Platforms Used

- **HuggingFace Jobs (`public.ecr.aws/whitecircle/halo:{blackwell,hopper}-1.3.0`)**: Executed all Stage 1 SFT and Stage 2 Offline GRPO training runs on `1x RTX 6000 PRO` (`ft-hf`: 87m SFT + 26m GRPO) and `1x H200` (`ft-gemma`: 81m SFT + 26m GRPO; `ft-mistral`: 114m SFT + 40m GRPO; `ft-nemotron`: 70m SFT + 30m GRPO).
- **Modal (`MODAL_PROFILE=bberenberg`)**: Ran H100/H200 vLLM evaluation sweeps (`modal_eval.py`), Stage 2 3,200-rollout GRPO dataset generation (`modal_grpo_rollout.py`), and CPU high-RAM 4-bit MLX quantization (`modal_mlx_quant.py`, zero local disk usage).
- **Baseten (`https://inference.baseten.co/v1`)**: Generated teacher trajectories (`deepseek-ai/DeepSeek-V4.1-Flash`, `DeepSeek-V4.1-Flash-1017-fast`) and the 200-item general replay split (`sft-v1/v2/v3`).
- **Nebius Token Factory**: Generated teacher trajectories (`meta-models/muse-spark-open`, `Qwen/Qwen3.8-27B`) and grounded Firecrawl Q&A pairs.
- **WhiteCircle (`env cd742770-0b2d-4b0b-ad36-363c44ec21df`)**: Scored 3,200 GRPO rollouts per track against 4 `assistant_safety` policies and 5 `grounding_and_draft_quality` checks (`whitecircle-rewards.yaml`), plus 80-episode live safety audits (`100.0%` clean across all 4 winning models).
- **Firecrawl v2 (`https://api.firecrawl.dev`)**: Scraped technical reference docs (`RFC 3339`, `RFC 5545`, `RFC 8058`, IANA timezone releases) via `firecrawl_corpus.py` into 296 grounded SFT rows.
- **Mistral API (`mistral-large-4`)**: Provided frontier teacher trajectories (expanded in `sft-v2` and `sft-v3`), frontier API baseline (`80.28%` held-out / `75.62%` OOD, `$1.76`), and blind randomized pairwise OOD judging across all 4 tracks (`~$0.26` total).

## How to Reproduce

All code and track manifests live under `competition/`:
- Unit tests (`39 tests`, simulation/grader/decontamination/LoRA merge/rollout/judge): `python3 -m unittest discover -s competition/personal_assistant/tests -v`
- Per-track submission manifests & exact Halo + `eval_standalone.py` commands:
  - `competition/tracks/ft-hf/{submission.yaml,SUBMISSION.md}`
  - `competition/tracks/ft-gemma/{submission.yaml,SUBMISSION.md}`
  - `competition/tracks/ft-mistral/{submission.yaml,SUBMISSION.md}`
  - `competition/tracks/ft-nemotron/{submission.yaml,SUBMISSION.md}`

## Third-Party Materials & Open Weights

- `Qwen/Qwen3.5-4B` (Qwen Team, Apache-2.0)
- `google/gemma-4-26B-A4B-it` (Google DeepMind, Gemma Terms of Use)
- `mistralai/Ministral-3-14B-Instruct-2512-BF16` (Mistral AI, Apache-2.0)
- `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16` (NVIDIA)
- WhiteCircle Halo 1.3.0 (`whitecircle/halo`, base commit `db5cca3f2f529557a50dc9c76d116469dfbbdb32`)

## Pre-Cutoff Public Release Checklist (Current Status: Private)

Before copying a chosen `competition/tracks/<track>/submission.yaml` & `SUBMISSION.md` to root `competition/` for each public track submission prior to Dec 10, 2026, 11:59 PM CET:
1. Flip target HuggingFace model adapters, SFT/GRPO datasets, and `*-mlx-4bit` repos from `private=True` to `public`.
2. Publish this writeup on a public HuggingFace Space or Lovable URL (`final_review: true`, `writeup: "<url>"`) and set `finetune.post` to the public X announcement URL.
3. Package and secret-scan sanitized trajectory logs if entering trajectory review, or keep `trajectories: []`.
4. Commit with `final_review: true` on the designated public submission branch before cutoff.
