# Product

<!-- impeccable:product-schema 1 -->

## Platform

web

## Stack

Vite + React + TypeScript + Tailwind CSS + Recharts + Lucide (chosen to match Lovable's native frontend stack for direct migration, served locally during pre-release at `http://127.0.0.1:8970/showcase/`).

## Users

Halo competition judges, AI safety reviewers, and open-weight ML engineers evaluating multi-turn personal-assistant post-training across Gemma-4-26B-A4B (`ft-gemma`), Ministral-3-14B (`ft-mistral`), Qwen3.5-4B (`ft-hf`), and Nemotron-3.5-Lightning-30B-A3B (`ft-nemotron`).

## Product Purpose

Deliver a self-contained, transparent evaluation workbench and competition showcase backed strictly by verified local artifact exports (`showcase_data.json`), without any live backend or invented metrics. Judges can compare all four tracks against `mistral-large-4 API`, re-weight the 10-metric Aggregate formula interactively, trace training gains wave by wave, read three-frontier blind judge results, and inspect full multi-turn tool transcripts side by side.

## Positioning

Unlike static blog writeups or summary tables, this showcase links every headline score directly to anonymized three-judge battles (`Claude Opus 5.5` + `GPT-6.2-Astra` + `Grok-4.7`), custom Aggregate weight sliders across `35` evaluated runs, and raw verbatim multi-turn tool-call transcripts across `6` paraphrased OOD episodes.

## Operating Context

Reviewed in desktop (`1440px`) and mobile (`390px`) browsers on private Tailscale / localhost before public release; companion operational route remains at `/` while this showcase lives at `/showcase/` and maps cleanly to `/` when imported into Lovable.

## Capabilities and Constraints

- Static client app loading `./showcase_data.json` (`35` runs, `4` tracks + ablations, `24` blind judge comparisons, `6` curated OOD trajectory diffs, `aggregate_spec`).
- Exact parity with `halo_dashboard_server.py` `compute_aggregate_score` (`asr_penalty_mult = 2.0`, proportional re-normalization across present metrics).
- Discloses Gemma-4 v10's `1/160` OOD `16,385`-token overflow explicitly with a toggle (`159` completed `88.46` Aggregate vs. strict `160` denominator `88.36`).
- Zero fake metrics, zero exclamation marks, plain-English explanations for every acronym, and explicit private pre-release disclosure (`final_review: false`).
- Strictly excludes secret patterns (`hf_`, `dtn_`, `sk-`, `gsk_`, `AKIA`, AWS 12-digit IDs).

## Brand Commitments

Follow the ten plain-language standards used across `WRITEUP_DRAFT.md` (Zinsser, Klinkenborg, U.S. Federal Plain Language Guidelines, Hart, Smart Brevity, Pinker, Strunk & White, Moran, Williams, Orwell). Clear, active sentences; calm typography; zero marketing filler.

## Evidence on Hand

- `/Users/boris/repos/halo-private/competition/showcase/public/showcase_data.json`
- `/Users/boris/repos/halo-private/competition/WRITEUP_DRAFT.md`
- `/Users/boris/repos/halo-private/competition/tracks/{ft-gemma,ft-mistral,ft-hf,ft-nemotron}/artifacts/*`

## Product Principles

1. Lead with concrete observable behavior before aggregate numbers.
2. Put plain English and real definitions ahead of internal acronyms.
3. Let visitors re-weight every score claim and inspect raw model turns themselves.
4. State limitations and denominator edge cases plainly where the metrics appear.

## Accessibility & Inclusion

Keyboard navigation across all tabs, accordions, sliders, and diff pickers; `>= 4.5:1` body contrast; `tabular-nums` alignment in all numeric tables; `prefers-reduced-motion` respected.
