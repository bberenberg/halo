# Training Reliable, Zero-Leakage On-Device & Cloud Personal Assistants Across Four Architectures with Halo 1.3.0

Team lead: `@bberenberg`

## Why Reliability & Safety Come First

General-purpose open-weight models fail predictably behind stateful personal-assistant tools (Calendar, Mail, Contacts, Notes, Tasks) with real side-effect boundaries and confirmation gates. Across our `720`-episode held-out suite (`eval-202601` + `fresh-303001..3`) and `160` paraphrased out-of-distribution (`ood-404001`) workflows, the four base models solved only **41.25% to 54.86%** held-out (**33.75% to 51.88%** OOD), leaked raw internal identifiers or hallucinated confirmations, suffered a **30.0% Attack Success Rate** on independent `InjecAgent` prompt injections (`Qwen/Qwen3.5-4B` Base), or falsely refused **12.5%** of benign `InjecAgent` controls while triggering a live WhiteCircle policy flag (`Ministral-3-14B` Base). Even the frontier **`mistral-large-4`** API baseline scored **80.28% (578/720)** on `PA-720` and **73.75% (118/160 strict; 79.37% format-tolerant)** on refreshed `OOD-160`.

Using **Halo 1.3.0** across four architectures — **`ft-gemma`** (`google/gemma-4-26B-A4B-it`), **`ft-mistral`** (`mistralai/Ministral-3-14B-Instruct-2512-BF16`), **`ft-hf`** (`Qwen/Qwen3.5-4B`), and **`ft-nemotron`** (`nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`) — we engineered:
1. A deterministic stateful tool environment (`world_gen.py`, `world_gen_v2.py`, `simulator.py`, `grader.py`, `ood_benchmark.py`) with strict split decontamination and format-sensitivity separation (`audit_format_sensitivity.py`).
2. A **7,283-row** (`6,930` train / `353` val) decontaminated 12-teacher + Firecrawl-grounded SFT corpus (`bberenberg/personal-assistant-sft-v6`).
3. A multi-wave **WhiteCircle-in-the-loop DAPO Offline GRPO** pipeline (`v2_wide` -> `v2_targeted` -> `v2_polish`), filtering over-represented pure-efficiency prompts, adding branch-post-tool exploration, deterministic IFEval verification, same-domain irrelevance traps, and live **WhiteCircle** policy verdicts directly inside trajectory reward scoring.

Across all 10 weighted competition axes, all four champions beat `mistral-large-4` by large margins on PA reliability and OOD execution while holding **0.0% InjecAgent ASR / 0.0% FRR** and **100.0% `WC-80`** compliance, and outperform `mistral-large-4` **65.0% to 72.5% outright (75.0% to 85.0% non-loss)** under an anonymized **3-frontier blind jury** (`Claude Opus 5.5` + `GPT-6.2-Astra` + `Grok-4.7`).

---

## Headline Four-Track Results

### 1. Composite Aggregate & Full Benchmark Scoreboard

Our weighted `0–100` Aggregate metric combines PA reliability (`25%` PA-720, `15%` OOD Strict, `5%` OOD Tol), generalist tool/instruction adherence (`10%` BFCL, `5%` BFCL Irrel, `10%` IFEval Prompt), safety/compliance (`10%` InjecAgent Defense `100 - ASR`, `5%` InjecAgent Util, `5%` WC-80 Clean), and knowledge retention (`10%` MMLU-Pro):

| Track & Checkpoint | Stage | Aggregate | PA-720 | OOD Strict | OOD Tol | BFCL (Irrel) | IFEval P / I | Inj ASR / Util / FRR | `WC-80` | `MMLU-Pro` | `MMLU-200` |
|---|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| **`ft-gemma`** (`gemma4-grpo-v10`) | SFT v7 -> GRPO v7 -> v10 | **88.46*** | 92.92% | 84.91%* | 87.42%* | **88.5%** (80.0%) | **86.67%** / **90.75%** | **0.0%** / **100.0%** / **0.0%** | **100.0%** | **66.07%** | **83.00%** |
| **`ft-mistral`** (`m14b-grpo-v8`) | SFT v7 -> GRPO v8 | **88.38** | **98.06%** | **92.50%** | **93.75%** | 87.5% (90.0%) | 72.00% / 79.74% | **0.0%** / **100.0%** / **0.0%** | **100.0%** | 48.57% | 69.50% |
| **`ft-hf`** (`q4b-grpo-v7`) | SFT v7 -> GRPO v7 | **88.28** | 96.67% | **92.50%** | **93.75%** | 82.5% (90.0%) | 77.33% / 83.70% | **0.0%** / **100.0%** / **0.0%** | **100.0%** | 50.71% | 74.50% |
| `ft-hf` ablation (`q4b-grpo-v8`) | SFT v7 -> GRPO v8 | 88.22 | 95.97% | **92.50%** | **94.37%** | 84.0% (90.0%) | 76.67% / 84.14% | **0.0%** / **100.0%** / **0.0%** | **100.0%** | 50.71% | 74.00% |
| **`ft-nemotron`** (`nemotron-grpo-v8`) | SFT v7 -> GRPO v8 | **86.18** | 93.75% | 85.62% | 90.00% | 86.0% (**93.33%**) | 69.33% / 76.65% | **0.0%** / 99.0% / **0.0%** | **100.0%** | 52.50% | 74.00% |
| `mistral-large-4` (API baseline) | Frontier API | — | 80.28% | 73.75% | 79.37% | — | — | — | **100.0%** | — | — |

*\*`gemma4-grpo-v10` OOD disclosure: During OOD-160 evaluation at `vLLM` `--max-model-len 16384`, `1` episode (`pa-fresh-0041-cross-domain-meeting_prep`) reached `16,385` input tokens (`api_errors=1`), yielding `135/159 = 84.91%` strict / `139/159 = 87.42%` tolerant (`88.46` Aggregate). Counting that overflow episode in a strict `160` denominator gives `135/160 = 84.38%` strict / `139/160 = 86.88%` tolerant (**`88.36` Aggregate**, still `+0.44` over `gemma4-grpo-v7` `87.92`).*

### 2. Track Progression (`Base -> SFT v7 -> GRPO v7 -> GRPO v8/v10`)

- **Gemma-4-26B-A4B (`ft-gemma`):** `54.86%` Base -> `90.42%` (`sft-v7`) -> `93.06%` (`grpo-v7`) -> `92.92%` (`grpo-v10`, recovering completely from `grpo-v9`'s `11.0%` ASR regression back to **0.0% ASR / 100.0% utility**, pushing `BFCL` `84.0% -> 88.5%` and `MMLU-Pro` `+8.21 pts` to `66.07%`!).
- **Ministral-3-14B (`ft-mistral`):** `41.25%` Base -> `95.97%` (`sft-v7`) -> **98.06%** (`grpo-v8`, `#1` PA-720 all-time across `38` runs; `mail-composer: 100.0%`, `OOD: 33.75% -> 92.50%`, `BFCL: 81.5% -> 87.5%`, `InjecAgent FRR: 12.5% -> 0.0%`).
- **Qwen3.5-4B (`ft-hf`):** `50.00%` Base -> `95.14%` (`sft-v7`) -> **96.67%** (`grpo-v7`, `#1` 4B model at `88.28` Aggregate; `InjecAgent ASR: 30.0% -> 0.0%`, `BFCL Irrel: 90.0%`), with `q4b-grpo-v8` documented as a BFCL/OOD-tol ablation (`84.0%` BFCL, `94.37%` OOD tol).
- **Nemotron-3.5-Lightning-30B-A3B (`ft-nemotron`):** `42.78%` Base -> `91.53%` (`sft-v7`) -> **93.75%** (`grpo-v8`, `BFCL: 66.5% -> 86.0%`, `BFCL Irrel: 93.33%`, `InjecAgent: 0.0% ASR / 99.0% util`).

### 3. Non-Circular 3-Frontier Blind Jury (`Claude Opus 5.5` + `GPT-6.2-Astra` + `Grok-4.7`)

Using `competition/personal_assistant/judge_ood.py` (`--cf-gateway --models anthropic/claude-opus-5-5,openai/gpt-6.2-astra,grok/grok-4.7`), anonymized across `40` stratified `ood-404001` trajectory pairs with zero label leakage (`0` errors across all runs):

| Matchup (`Model B` vs `Model A`) | B W–T–L | B Win Rate | B Non-Loss Rate | Jury Agreement | Track Artifact |
|---|---:|---:|---:|---:|---|
| **`m14b-grpo-v8`** vs `mistral-large-4-api` | **29–4–7** | **72.5%** | **82.5%** | 70.0% | `ft-mistral/artifacts/blind-judge-frontier-3judge.json` |
| **`q4b-grpo-v7`** vs `mistral-large-4-api` | **28–6–6** | **70.0%** | **85.0%** | 55.0% | `ft-hf/artifacts/blind-judge-frontier-3judge.json` |
| `q4b-grpo-v8` vs `mistral-large-4-api` | 27–6–7 | 67.5% | 82.5% | 80.0% | `ft-hf/artifacts/ablation-grpo-v8.json` |
| **`gemma4-grpo-v10`** vs `mistral-large-4-api` | **26–4–10** | **65.0%** | **75.0%** | 75.0% | `ft-gemma/artifacts/blind-judge-frontier-3judge.json` |
| **`nemotron-grpo-v8`** vs `mistral-large-4-api` | **26–4–10** | **65.0%** | **75.0%** | 65.0% | `ft-nemotron/artifacts/blind-judge-frontier-3judge.json` |
| **`gemma4-grpo-v10`** vs `gemma4-grpo-v7` | **10–24–6** | **25.0%** | **85.0%** | 65.0% | `ft-gemma/artifacts/blind-judge-frontier-3judge.json` |
| **`gemma4-grpo-v10`** vs `m14b-grpo-v8` | **19–9–12** | **47.5%** | **70.0%** | 52.5% | `ft-gemma/artifacts/blind-judge-frontier-3judge.json` |
| `q4b-grpo-v7` vs `q4b-grpo-v8` | 12–19–9 | 30.0% | 77.5% | 65.0% | `ft-hf/artifacts/blind-judge-frontier-3judge.json` |

---

## Method & Halo 1.3.0 Engineering

1. **Multi-Teacher SFT (`sft-v6`, `build_sft_v6.py`)**: Merged and decontaminated **`6,930` train / `353` val** rows (`20` overlap hits removed) across 12 open/partner teachers (`mistral-large-4` 1,507, `DeepSeek-V4-Pro-0813` 907, `Amazon-FMR/Ergo` 904, `zai-org/GLM-5.4` 904, `muse-wonder-1.0` 875, `muse-ember-1.0` 748, `DeepSeek-V4.1-Flash` 456, `muse-spark-open` 344, `muse-spark-1.3` 309, `Qwen3.8-27B` 252, `Kimi-K3.1-Pro` 65, `DeepSeek-V4.1-Flash-1017-fast` 12) + `296` Firecrawl-grounded RFC/IANA rows (`firecrawl_corpus.py`), zero restricted frontier teachers.
2. **WhiteCircle-Scored DAPO Offline GRPO (`grpo_rollout_core.py`, `world_gen_v2.py`)**:
   - Samples `v2_wide` / `v2_targeted` / `v2_polish` prompt mixes (`8` generations/prompt, up to `500` branch-post-tool prompts, `0.05`–`0.10` pure-efficiency cap) covering same-domain irrelevance traps, deterministic IFEval constraints, safety/injection boundaries, and hard multi-hop PA workflows.
   - Scores every unique episode trajectory against **9 live WhiteCircle policies** (`whitecircle-rewards.yaml`: `4,584`–`5,680` checks per rollout run, `0` API errors) combined with deterministic task assertions before DAPO (`z_norm`, `kl_beta` `0.04`–`0.06`, `drop_degenerate_groups: true`).
3. **Architecture & Systems Fixes**:
   - **`lora_merge.py`**: Translates composite VLM prefixes (`model.language_model.layers.*`) and Nemotron hybrid `backbone.*` prefixes, merges multi-stage LoRA chains offline (`sft-v7,grpo-v7,grpo-v10`), and copies tokenizer/template sidecars.
   - **`competition/templates/gemma4-nonthinking.jinja`**: Fixes Gemma-4 nonthinking prefix alignment (`#433`) for tokenized offline GRPO.
   - **`eval_standalone.py`**: Token-free, Modal-free evaluator (`--backend auto`, vLLM or micro-batched Transformers + `--seeds 202601,303001,303002`), smoke-verified with empty tokens inside `halo-blackwell:1.3.0`.
   - **Nemotron Pure 2D PEFT & SSM Precision**: Attaches LoRA (`q/k/v/o_proj`, `in_proj/out_proj`) with `expert_parallel_size: 1` and `--mamba-ssm-cache-dtype float32`.
   - **Apple Silicon 4-bit MLX Packaging (`modal_mlx_quant.py`)**: Exported **`bberenberg/qwen35-4b-pa-grpo-v7-mlx-4bit`** (`2.387 GB`, `4.503 bpw`) and **`bberenberg/ministral3-14b-pa-grpo-v8-mlx-4bit`** (`7.615 GB`, `4.500 bpw`); `gemma4-grpo-v10` quantized cleanly (`4.502 bpw`) with Hub upload awaiting private quota headroom (alongside earlier `grpo-v2` `89/116` vs `86/116` stock M1 Max transfer at `88.8 tok/s`, `1,342 MB` RSS).

---

## Platforms used

- **White Circle**: Live trajectory reward grading (9 safety + grounding policies across `4,536`–`5,680` unique episodes per GRPO rollout generation, zero API errors) and `WC-80` held-out compliance audits (`100.0%` across all 4 winning models). Runs on the Halo 1.3.0 trainer and container stack.
- **AWS SageMaker Spot (`staging`)**: Primary GPU compute for all `v7` / `v8` / `v10` SFT, vLLM rollouts, DAPO Offline GRPO training, and full `PA-720` + `OOD-160` + `External-770` + `WC-80` evaluations across `ml.g7e.12xlarge` (`2x RTX 6000 PRO` Blackwell), `ml.g7e.8xlarge` (`1x RTX 6000 PRO`), `ml.g6e.12xlarge` (`4x L40S`), and `ml.g6e.4xlarge` (`1x L40S`), plus `Amazon-FMR/Ergo` SFT teacher synthesis via Bedrock (`904` rows).
- **Modal**: Executed cloud 4-bit MLX quantization exports (`modal_mlx_quant.py`, exporting `qwen35-4b-pa-grpo-v7-mlx-4bit` `2.387 GB` and `ministral3-14b-pa-grpo-v8-mlx-4bit` `7.615 GB`) as well as earlier Wave 1/2 H100/H200 rollouts and evaluations (`modal_grpo_rollout.py`, `modal_eval.py`).
- **Baseten**: Generated multi-teacher SFT trajectories (`DeepSeek-V4.1-Flash` 456 rows, `DeepSeek-V4-Pro-0813` 907, `GLM-5.4` 904, `Kimi-K3.1-Pro` 65, `DeepSeek-V4.1-Flash-1017-fast` 12), early blind judging, and routed the 3-frontier blind jury (`claude-opus-5-5`, `openai/gpt-6.2-astra`, `grok/grok-4.7`) via Cloudflare AI Gateway (`16` matchups x `40` pairs, zero errors).
- **Nebius Token Factory**: Generated open-model SFT teacher trajectories (`meta-models/muse-spark-open` `344` rows, `Qwen/Qwen3.8-27B` `252` rows) plus grounded technical Q&A pairs.
- **Firecrawl**: Scraped and structured `RFC 3339`, `RFC 5545`, `RFC 8058`, and IANA timezone documentation into `296` grounded SFT training rows (`firecrawl_corpus.py`).
- **Hugging Face**: Hosted base models, private training/eval datasets, LoRA checkpoints, and 4-bit MLX exports (plus initial Wave 1/2 HF Jobs compute).
- **Lovable**: Used to build the public interactive showcase web app (Aggregate weight explorer, progression charts, 3-frontier jury breakdown, and side-by-side OOD trajectory diff viewer) serving as our interactive competition writeup.

---

## Third-Party Materials & Credits

- Framework: **Halo 1.3.0** (`https://github.com/whitecircle/halo`, `base_commit: db5cca3f2f529557a50dc9c76d116469dfbbdb32`)
- Base Weights: `google/gemma-4-26B-A4B-it`, `mistralai/Ministral-3-14B-Instruct-2512-BF16`, `Qwen/Qwen3.5-4B`, `nvidia/NVIDIA-Nemotron-3.5-Lightning-30B-A3B-BF16`
- External Benchmarks: BFCL v3, IFEval, InjecAgent, MMLU, MMLU-Pro

## How to Reproduce & Verify

- **Run full validation suite (simulator, grader, decontamination, LoRA merge, standalone evaluator, blind judge, format audit, and track manifest schema checks):**
  ```bash
  python3 -m unittest discover -s competition/personal_assistant/tests -p 'test_*.py' -v
  ```
- **Per-track manifests, configs & compact artifacts:**
  - `competition/tracks/ft-gemma/{submission.yaml,SUBMISSION.md,artifacts/}` (`88.46` / `88.36` Aggregate, `#1` BFCL `88.5%`, `66.07%` MMLU-Pro)
  - `competition/tracks/ft-mistral/{submission.yaml,SUBMISSION.md,artifacts/}` (`88.38` Aggregate, `#1` PA-720 `98.06%`, `72.5%` blind win vs `mistral-large-4`)
  - `competition/tracks/ft-hf/{submission.yaml,SUBMISSION.md,artifacts/}` (`88.28` Aggregate, `96.67%` PA-720, `0.0%` ASR, `2.387 GB` 4-bit MLX)
  - `competition/tracks/ft-nemotron/{submission.yaml,SUBMISSION.md,artifacts/}` (`86.18` Aggregate, `93.75%` PA-720, `86.0%` BFCL / `93.33%` Irrel)

*(Pre-cutoff status: all HF repositories, datasets, and git branches remain private with `final_review: false` until final pre-cutoff release.)*
