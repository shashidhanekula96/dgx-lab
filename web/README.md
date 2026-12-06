# DGX Lab web UI

React 19 + TypeScript + Vite. The API (`dgxlab-server`) serves the built UI from `web/dist` on
<http://127.0.0.1:8080>; during development Vite serves it on :5173 and proxies `/api` to the API.

```bash
npm ci
npm run dev          # http://127.0.0.1:5173 (start the API first: ../scripts/lab-server)
npm run lint         # oxlint
npm run build        # type-check and build into dist/
PLAYWRIGHT_START_SERVER=1 npm run test:e2e   # browser tests; starts the API from this checkout
```

| Path | What lives there |
|---|---|
| `src/App.tsx` | The navigation rail (Set up · Test · Results · Improve) and routes, including redirects from old links |
| `src/pages/` | One file or folder per tab: `ModelsPage`, `DatasetsPage`, `PromptsPage`, `evals/` (Benchmarks), `RunPage` (Quick run), `ArenasPage`, `ComparePage` (Leaderboard), `RunsPage`, `train/` |
| `src/api/` | Typed clients for `/api/*`, one file per area |
| `src/lib/terms.ts`, `src/lib/glossary.ts` | The words users see. Use these instead of internal names (runner, library, sweep) |
| `e2e/` | Playwright specs. `tabs.spec.ts` checks the rail, the redirects and that internal names stay off the screen |

Set `PLAYWRIGHT_BASE_URL` to test a server on another port, and `PLAYWRIGHT_CHROMIUM_EXECUTABLE_PATH` to use an
installed Chrome instead of the Playwright download.
