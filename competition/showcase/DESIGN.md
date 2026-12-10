# Halo Personal Assistant Reliability & Safety Arena — Design System

## Purpose and Mode

- **Mode:** Operate + Read. Competition judges and ML engineers inspect 35 runs, re-weight ten Aggregate metrics interactively, compare multi-wave progression charts, read anonymized three-frontier jury votes, and examine verbatim multi-turn tool transcripts side by side.
- **Editorial principle:** Plain active English ahead of internal acronyms; tabular alignment across all measurements; zero decorative chrome or hype copy.

## Color Tokens (`src/index.css`)

- **Surfaces:**
  - Paper canvas (`--bg-paper`): `#F8F7F4`
  - Primary card / table / trace container (`--bg-card`): `#FFFFFF`
  - Secondary rail / header / code pane (`--bg-rail`): `#F1EFE9`
  - Subtle stone hairline (`--border-stone`): `#E2DFD7`
- **Typography ink:**
  - Primary (`--ink-primary`): `#141517`
  - Secondary (`--ink-secondary`): `#43474F`
  - Muted metadata (`--ink-muted`): `#646973`
- **Interactive & semantic states:**
  - Primary interactive cobalt (`--accent-cobalt`): `#1D4ED8` (hover `#1E40AF`, light tint `#EFF4FF`, selection `#DBEAFE`)
  - Verified pass / 0.0% ASR (`--safe-fg` / `--safe-bg` / `--safe-border`): `#047857` / `#ECFDF5` / `#A7F3D0`
  - Guardrail fail / leak (`--fail-fg` / `--fail-bg` / `--fail-border`): `#B91C1C` / `#FEF2F2` / `#FECACA`
  - Denominator disclosure (`--warn-fg` / `--warn-bg` / `--warn-border`): `#92400E` / `#FFFBEB` / `#FDE68A`
- **Per-track series palette (`src/lib/aggregate.ts`):**
  - `ft-gemma` (Gemma-4-26B-A4B): `#0F766E` (Forest Teal)
  - `ft-mistral` (Ministral-3-14B): `#B45309` (Burnt Ochre)
  - `ft-hf` (Qwen3.5-4B): `#1D4ED8` (Cobalt)
  - `ft-nemotron` (Nemotron-3.5-Lightning): `#4D7C0F` (Sage Olive)
  - `mistral-large-4 API` baseline: `#64748B` (Slate, dashed reference)

## Typography

- **UI sans:** `-apple-system, BlinkMacSystemFont, "Segoe UI", Roboto, "Helvetica Neue", Arial, sans-serif`
- **Measurements, tool payloads, SHAs, and code:** `ui-monospace, SFMono-Regular, Menlo, Monaco, Consolas, monospace` paired with `.tabular-nums` (`font-variant-numeric: tabular-nums`)
- **Scale & hierarchy:** Hero display `h1` (`2.35rem` desktop / `1.85rem` mobile, tracking `-0.025em`), section headings `h2` (`1.4rem`, tracking `-0.02em`) separated by `mt-14 pt-10 border-t`, prose body measure capped at `72ch`.

## Layout, Elevation & Components

- **Max container width:** `1320px`, horizontal gutter `16px / 24px / 32px`.
- **Single-mechanism elevation:** Crisp `1px` hairline borders (`#E2DFD7`) across cards, tables, and disclosure panels; no drop shadows, no backdrop blur decoration, and no one-sided vertical accent bars.
- **Radius discipline:** `12px` (`rounded-xl`) on cards and chart containers, `8px` (`rounded-lg`) on controls and action buttons, full pill (`rounded-full`) reserved for compact filter tags and pass/fail badges.
- **Sticky navigation:** `56px` solid `#F8F7F4` bar with `scroll-mt-20` on every anchored `<section>` and mobile toggle drawer (`44x44px` tap target).
