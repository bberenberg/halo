# Halo Competition Showcase (Private Pre-Release Build)

Interactive React + TypeScript + Tailwind CSS showcase app backed strictly by verified competition data in [`public/showcase_data.json`](public/showcase_data.json). Built on Lovable's native Vite + Tailwind + Recharts + Lucide stack so it runs locally today at `/showcase/` and imports directly into Lovable before public submission.

## Run Locally

```bash
cd competition/showcase
npm install
npm test      # Vitest parity tests against halo_dashboard_server.py weights
npm run dev     # Local dev server at http://localhost:5173/
npm run build   # Outputs dist/ with relative asset paths (base: './')
```

When served behind `halo_dashboard_server.py`:
- `http://127.0.0.1:8970/` keeps the live SageMaker & Colab ops monitor.
- `http://127.0.0.1:8970/showcase/` serves `competition/showcase/dist/`.

## Migrating to Lovable

Upload this directory (or copy `src/`, `index.html`, `package.json`, and `public/showcase_data.json`) directly into Lovable, or pair it with our Lovable prompt. Because `vite.config.ts` sets `base: './'`, the app works identically at root `/` on Lovable and under `/showcase/` locally.

## Privacy Status

Repositories, datasets, checkpoints, and `submission.yaml` manifests (`final_review: false`) remain private prior to final pre-cutoff release.
