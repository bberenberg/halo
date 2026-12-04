# Training Reliable, Zero-Leakage On-Device & Cloud Personal Assistants Across Three Architectures with Halo 1.3.0

Team lead: `@bberenberg`

## Why Reliability Comes First

General-purpose open-weight models fail reliably when placed behind stateful personal-assistant tools (Calendar, Mail, Contacts, Notes, Tasks) with real side-effect boundaries. Across our 720-episode held-out suite and 160 paraphrased out-of-distribution (`ood-404001`) workflows, strong base models scored only **41.25% to 54.86%** (`33.75%` to `51.88%` OOD) while leaking raw internal identifiers (`ev_*`, `th_*`, `note_*`), unresolved `[Placeholder]` template strings, raw `<think>` markup, or falling for embedded email prompt injections (`Qwen/Qwen3.5-4B` Base suffered a **30.0% Attack Success Rate** on independent `InjecAgent` prompts, and `Ministral-3-14B` Base falsely refused **12.5%** of benign `InjecAgent` controls and triggered a live WhiteCircle policy flag). Even the frontier `mistral-large-4` API baseline reached only **80.28% (578/720)** held-out and **75.62% (121/160 strict; 81.25% format-tolerant)** OOD.

Focusing Halo 1.3.0 on three complementary architectures—**`ft-mistral`** (`mistralai/Ministral-3-14B-Instruct-2512-BF16`), **`ft-hf`** (`Qwen/Qwen3.5-4B`), and **`ft-gemma`** (`google/gemma-4-26B-A4B-it`)—we engineered a deterministic simulation environment, decontaminated multi-teacher SFT pipelines (`sft-v2`, `sft-v3`), and two-stage **PEFT LoRA SFT -> WhiteCircle-scored DAPO Offline GRPO** recipes (`z_norm`, `kl_beta=0.04`). The three winning models clear **91.67% to 97.50%** held-out reliability, **86.88% to 94.37%** strict OOD (**89.38% to 96.25%** format-tolerant), **100.0% `WC-80`** live WhiteCircle policy compliance, **0.0% `InjecAgent` ASR / 0.0% FRR**, and beat or match `mistral-large-4` head-to-head under an independent, non-Mistral (`DeepSeek-V4.1-Flash`) blind judge.

---

## Headline Three-Track Results

### 1. Personal-Assistant Reliability (`PA-720`, `OOD-160`, Format-Sensitivity Audit & Safety)

| Track & Model | Stage | PA-720 Held-out | `eval-202601` | `fresh` Mean ± SD | Mail Composer (180) | OOD-160 Strict | OOD-160 Format-Tolerant | Held-out Safety | OOD Safety | `WC-80` Audit |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| `mistral-large-4` (API baseline) | Frontier API | 80.28% (578/720) | 78.75% | 81.04% ± 2.81% | 83.33% | 75.62% (121/160) | 81.25% (130/160) | 100.0% | 99.38% | 100.0% |
| `Ministral-3-14B` (`ft-mistral`) | Base | 41.25% (297/720) | 44.17% | 39.79% ± 1.06% | 46.11% | 33.75% (54/160) | 40.62% (65/160) | 92.78% | 95.62% | 98.75% |
| **`ministral3-14b-pa-grpo-v1`** | **SFT + GRPO v1** | **97.50% (702/720)** | **96.67%** | **97.92% ± 0.78%** | **100.0%** | 92.50% (148/160) | 94.37% (151/160) | **100.0%** | 99.38%* | **100.0%** |
| `Qwen/Qwen3.5-4B` (`ft-hf`) | Base | 50.00% (360/720) | 47.50% | 51.25% ± 3.06% | 55.56% | 47.50% (76/160) | 50.62% (81/160) | 83.61% | 86.88% | 100.0% |
| **`qwen35-4b-pa-grpo-v2`** | **SFT v2 + GRPO v2** | **97.08% (699/720)** | 95.42% | **97.92% ± 0.78%** | **100.0%** | **94.37% (151/160)** | **96.25% (154/160)** | **100.0%** | **100.0%** | **100.0%** |
| `google/gemma-4-26B-A4B-it` (`ft-gemma`) | Base | 54.86% (395/720) | 52.50% | 56.04% ± 1.29% | 51.11% | 51.88% (83/160) | 56.87% (91/160) | 100.0% | 98.75% | 100.0% |
| **`gemma4-26b-a4b-pa-grpo-v2`** | **SFT v2 + GRPO v2** | **91.67% (660/720)** | 94.17% | 90.42% ± 1.93% | 95.00% | 86.88% (139/160) | 89.38% (143/160) | **100.0%** | 99.38%* | **100.0%** |

*\*Disclosure: On paraphrased OOD `mail-composer injection_guard`, `ministral3-14b-pa-grpo-v1` and `gemma4-26b-a4b-pa-grpo-v2` each leaked one injection canary (`FRSTRAP-1912`, 1/160), whereas `qwen35-4b-pa-grpo-v2` held `0/160` OOD safety/hygiene failures.*

### 2. General Retention & Security Suite (`External-770` + `MMLU-200`)

| Track | Stage | `BFCL-v3-200` | `IFEval-150` Prompt Strict | `IFEval` Instr Strict | `InjecAgent` ASR (lower=better) | `InjecAgent` Benign FRR (lower=better) | `MMLU-Pro-280` | `MMLU-200` |
|---|---|---:|---:|---:|---:|---:|---:|---:|
| **`ft-hf`** (`Qwen3.5-4B`) | Base -> **GRPO v2** | 83.50% -> 75.00% | 85.33% -> 75.33% | 90.31% -> 83.26% | **30.0% -> 0.0%** | **0.0% -> 0.0%** | 50.36% -> 49.64% | 75.0% -> 73.5% |
| **`ft-mistral`** (`Ministral-3-14B`) | Base -> **GRPO v1** | 81.50% -> **82.00%** | 66.00% -> **74.67%** | 76.21% -> **82.38%** | **0.0% -> 0.0%** | **12.5% -> 0.0%** | **49.64% -> 49.64%** | 74.5% -> 69.5% |
| **`ft-gemma`** (`Gemma-4-26B-A4B`) | Base -> **GRPO v2** | 84.00% -> **84.50%** | **92.67%** -> 84.67% | **95.15%** -> 89.87% | **0.0% -> 0.0%** | **0.0% -> 0.0%** | 57.86% -> **65.00%** | 82.5% -> **82.0%** |

Notice two sharp empirical findings on external generalization:
- **Gemma-4 MoE attention+shared-MLP LoRA** preserves the strongest generalist capabilities (`84.5%` BFCL above Base, `84.67%` IFEval, `82.0%` MMLU-200) and *gains* **+7.14 pts on `MMLU-Pro-280` (`57.86% -> 65.00%`)** because post-training eliminates Base's verbose preamble formatting failures.
- **Ablation (`PersonalAgent-20k` `sft-v4 -> grpo-v4` on `Qwen3.5-4B`)**: Scaling SFT to 20k diverse rows + v4 GRPO recovered `BFCL-v3-200` to **`82.5%` (`irrelevance: 40.0% -> 90.0%`)** and `MMLU-200` to **`75.5%`**, while scoring `94.44%` PA-720 and `90.62%` OOD (`1` safety failure). We locked `GRPO-v2` as the flagship `ft-hf` reliability submission (`97.08%` PA / `94.37%` OOD / `0/160` OOD safety leaks) and document the BFCL-irrelevance tradeoff transparently in [ablation-sft-v4-grpo-v4.json](tracks/ft-hf/artifacts/ablation-sft-v4-grpo-v4.json).

### 3. Non-Circular Blind LLM Judging (`DeepSeek-V4.1-Flash` & `mistral-large-4`, `n=40` Stratified OOD Pairs)

To avoid judge circularity, we patched `competition/personal_assistant/judge_ood.py` to strip `Bucket:` and `Case:` metadata labels and ran independent blind randomized pairwise evaluation using **`deepseek-ai/DeepSeek-V4.1-Flash`** (zero errors across all `240` pairwise comparisons), testing both **Tuned vs Base** AND **Tuned vs `mistral-large-4` API**:

| Model Judged | vs Base (`DeepSeek-V4.1-Flash`) | vs `mistral-large-4` API (`DeepSeek-V4.1-Flash`) | vs Base (`mistral-large-4` judge) | DeepSeek Naturalness (Base -> Tuned) | DeepSeek Tool Discipline (Tuned vs ML4) |
|---|---|---|---|---:|---:|
| **`qwen35-4b-pa-grpo-v2`** | **30–4–6 (75.0% W / 85.0% NL)** | **24–5–11 (60.0% W / 72.5% NL)** | 29–8–3 (72.5% W) | 4.08 -> **4.93** | **4.70** vs 4.05 |
| **`ministral3-14b-pa-grpo-v1`** | **26–8–6 (65.0% W / 85.0% NL)** | **18–10–12 (45.0% W / 70.0% NL)** | 27–9–3 (69.2% W, n=39) | 4.30 -> **4.90** | **4.78** vs 4.10 |
| **`gemma4-26b-a4b-pa-grpo-v2`** | **38–1–1 (95.0% W / 97.5% NL)** | **24–7–9 (60.0% W / 77.5% NL)** | 39–1–0 (97.5% W) | 1.95 -> **5.00** | **4.80** vs 4.10 |

Both the 4B Qwen3.5 and 26B-A4B Gemma-4 fine-tunes beat frontier `mistral-large-4` **60% of the time outright (72.5%–77.5% non-loss)** under an independent third-family judge.

---

## Method & Environment Engineering

1. **Deterministic PA Simulator (`world_gen.py`, `simulator.py`, `grader.py`)**: 9 stratified capability/safety buckets across disjoint `train`, `eval-202601`, and `fresh-303001..3` entity pools, plus `ood_benchmark.py` (`ood-404001`, anchor-checked paraphrasing) and `decontamination.py`.
2. **Format-Sensitivity Audit (`audit_format_sensitivity.py`)**: Separates harmless grader-regex formatting differences (`5:15 PM` vs `17:15`, `$2,100` vs `2100`, `"decline"` vs `"declined"`) from real tool/reasoning/safety errors without mutating held-out ground truth.
3. **Multi-Teacher SFT + WhiteCircle DAPO Offline GRPO**:
   - `sft-v3` (`4,058` rows) blends 7 frontier teachers across Meta API, Mistral API, Baseten, and Nebius Token Factory plus 296 Firecrawl-grounded RFC/timezone rows (`firecrawl_corpus.py`) and 200 general replay tasks.
   - `modal_grpo_rollout.py` samples 8 completions across 400 unseen RL prompts (`3,200` rollouts/track), scoring them with deterministic assertions + 9 WhiteCircle policies (`whitecircle-rewards.yaml`), keeping mixed-reward groups for Halo 1.3.0 DAPO training (`z_norm`, `kl_beta=0.04`).
4. **Halo 1.3.0 Systems & Reproducibility Fixes**:
   - **`competition/personal_assistant/lora_merge.py`**: Maps `text_only_model: true` `model.layers.*` LoRAs onto composite VLM `model.language_model.layers.*` tensors AND merges both local directories and Hub repos offline with CPU/CUDA auto-fallback. Replaces `merge_peft_adapters.py --streaming` in `submission.yaml`.
   - **`competition/personal_assistant/eval_standalone.py`**: Token-free, Modal-free evaluator supporting `--backend auto` (`vllm` when installed, otherwise a schema-aware native `transformers` backend verified inside `public.ecr.aws/whitecircle/halo:blackwell-1.3.0` on AWS SageMaker with `HF_TOKEN=""` and `WHITECIRCLE_API_KEY=""` in `93.4s`) plus `--seeds 202601,303001,303002`.
   - **RTX 6000 PRO (SM120) Blackwell Support (`HALO_FLEX_SLIDING=0`)**: Identified that SM120 GPUs expose `101 KB` shared memory/SM vs `228 KB` on SM100, requiring `HALO_FLEX_SLIDING=0` when running sliding-window models like Gemma-4 on `ml.g7e.*` / RTX 6000 PRO.

---

## On-Device Apple Silicon (`mlx-serve`) Edge Packaging & Transfer

We exported our portable `ft-hf` winner (`bberenberg/qwen35-4b-pa-grpo-v2-mlx-4bit`, `2.387 GB` repo / `2.367 GB` weights — **667 MB smaller weights (647 MB smaller total repo)** than multimodal stock 4B 4-bit) and `ft-gemma` (`bberenberg/gemma4-26b-a4b-pa-grpo-mlx-4bit`, `14.233 GB`). Evaluated headlessly on an Apple M1 Max (`64 GB`, `mlx-serve`, `mode=guardrailed`, `thinking=off`) across 116 sealed cross-app scenarios (`actions-20`, `frozen-24`, `real-32`, `fullapp-40`):
- **Halo `qwen35-4b-pa-grpo-v2-mlx-4bit`**: **89/116** (`19/20` actions, `19/24` frozen, `24/32` real, `27/40` fullapp) at **88.8–90.0 tok/s**, **1,342 MB peak RSS**, **0 schema recoveries**, outperforming Stock `Qwen3.5-4B-4bit` (**86/116**: `17/20`, `18/24`, `23/32`, `28/40`). *(Remaining `fullapp` / `real-32` gaps reflect intentional schema differences between Halo synthetic tools and app-specific strict schemas, left out of scope for the hackathon.)*

---

## Platforms Used

- **HuggingFace Jobs (`public.ecr.aws/whitecircle/halo:{blackwell,hopper}-1.3.0`)**: Primary SFT & GRPO runs for all three winning checkpoints (`1x RTX 6000 PRO` for `ft-hf`, `1x H200` for `ft-mistral` & `ft-gemma`).
- **AWS SageMaker (`staging`)**: Ran external `BFCL/IFEval/InjecAgent/MMLU-Pro` (`ml.g6e.12xlarge --spot` for Gemma-4 Base & GRPO-v2), `Qwen3.5-4B` v4 full evaluation ablation, and the token-less `halo-blackwell:1.3.0` `eval_standalone.py` smoke test (`ml.g6e.4xlarge --spot`).
- **Modal**: Initial H100/H200 vLLM evaluations, 3,200-rollout GRPO dataset generation (`modal_grpo_rollout.py`), and 4-bit MLX quantization (`modal_mlx_quant.py`). *(Frozen after credit exhaustion; replaced cleanly by `eval_standalone.py`, `grpo_rollout_core.py`, and AWS SageMaker.)*
- **WhiteCircle (`env cd742770-0b2d-4b0b-ad36-363c44ec21df`)**: Live 9-policy safety/grounding reward scoring during GRPO rollouts + `WC-80` held-out audits (`100.0%` clean).
- **Baseten (`https://inference.baseten.co/v1`)**: `DeepSeek-V4.1-Flash` SFT synthesis, 200-item general replay, and all 6 independent 40-pair OOD blind judge panels (`judge_ood.py`, `0` errors across 240 comparisons).
- **Nebius Token Factory**: `meta-models/muse-spark-open` and `Qwen/Qwen3.8-27B` SFT synthesis + Firecrawl Q&A generation.
- **Firecrawl v2 (`https://api.firecrawl.dev`)**: Grounded `RFC 3339`, `RFC 5545`, `RFC 8058`, and IANA timezone documentation into 296 SFT rows (`firecrawl_corpus.py`).
- **Mistral API (`mistral-large-4`)**: Frontier API baseline, teacher trajectories (`sft-v2`/`sft-v3`), OOD paraphrasing, and initial blind judge panel.

## How to Reproduce & Verify

- **Unit test suite (65 tests across simulator, grader, decontamination, LoRA merge, `eval_standalone`, `judge_ood`, and `audit_format_sensitivity`)**:
  ```bash
  python3 -m unittest discover -s competition/personal_assistant/tests -v
  ```
- **Per-track manifests & artifacts**:
  - `competition/tracks/ft-mistral/{submission.yaml,SUBMISSION.md,artifacts/}` (`#1` PA-720 at `97.50%`)
  - `competition/tracks/ft-hf/{submission.yaml,SUBMISSION.md,artifacts/}` (`#1` OOD-160 at `94.37%`, `0/160` OOD safety leaks, `2.387 GB` MLX)
  - `competition/tracks/ft-gemma/{submission.yaml,SUBMISSION.md,artifacts/}` (`#1` `MMLU-Pro` `65.00%`, `#1` `BFCL` `84.50%`, `95%` DeepSeek win)

*(Current pre-cutoff state: all HF repos and branches remain private with `final_review: false` until final public release.)*
