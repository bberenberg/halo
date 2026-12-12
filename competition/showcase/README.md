# Banana Engineering interactive post

Build from this directory inside the competition checkout. The article uses the results in the track artifacts and the original runs in `public/showcase_data.json`. The technical paper at `paper/` renders `../WRITEUP_DRAFT.md` at build time. It keeps the original figures, supplementary tables and links back to the interactive studies.

```bash
npm ci
npm test
npm run build
npm run preview -- --host 127.0.0.1
```

Serve only `dist/` as a static site, either at the root or at a path ending in a slash. The local dashboard also serves this build at `/showcase/`. Use the same output directory for subsequent builds.

The playground opens saved simulator comparisons. A build with `VITE_LIVE_PLAYGROUND=true` enables the separate Modal endpoint and sends the chosen prompt there only on an explicit live run. Live inference may incur charges.

The private review site and the public competition handoff are separate. The build makes no changes to repository visibility, model access or submission flags.
