# Contributing

Copyright (c) 2026 Shashikanth Dhanekula. SPDX-License-Identifier: MIT.

Thanks for helping improve **dgx-lab**! Bug reports, datasets, scorers and backends are all welcome. By
participating you agree to the [Code of Conduct](CODE_OF_CONDUCT.md). Report security issues privately as
described in [SECURITY.md](SECURITY.md).

## Set up

```bash
uv sync --group dev                       # add --extra decision / train / vision for those features
cd web && npm ci && cd ..
./startup.sh                              # API + built UI on http://127.0.0.1:8080
START_UI=1 ./startup.sh                   # also the Vite dev UI on :5173 with hot reload
uv run dgxlab doctor                      # which backends this machine can run
```

You do not need a GPU: Ollama and OpenAI-compatible endpoints cover everything except local vLLM serving and
training. Line endings are normalised to LF by `.gitattributes`; `scripts/phase1` must stay LF.

## Before you open a pull request

```bash
uv run pytest -q -m "not live"                            # no GPU, Docker or network needed
uv run ruff check src tests && uv run ruff format --check src tests
cd web && npm run lint && npm run build                   # UI
PLAYWRIGHT_START_SERVER=1 npx playwright test             # browser tests against a fresh, empty lab
```

CI runs the same checks on every pull request (pytest on Linux and macOS × Python 3.11–3.13), plus a wheel
install check and a Docker build.

## Rules

1. Keep the header on first-party files under `src/dgx_lab/`, `tests/`, and `scripts/phase1` (a test checks it):

   ```text
   Copyright (c) 2026 Shashikanth Dhanekula
   SPDX-License-Identifier: MIT
   ```

   For substantial new files you may add your own line below it, e.g. `Copyright (c) 2026 Your Name`.
   Contributions are licensed under MIT.
2. **Local first.** The API binds to 127.0.0.1. Loopback may use `http://` (and `--no-auth`); remote hosts need
   https, and in the lab `allow_remote: true` on the model card. Never log or persist API keys: read them from the
   environment variable a card names.
3. Don't hardcode DGX Spark / aarch64 as a global requirement. Spark-specific constraints belong in a runtime
   candidate `requires:` block.
4. **Config as code.** New models, datasets, prompts and scorers are YAML files under `configs/`; the UI edits the
   same files and every card is validated (`model_cards.py`, `checks.py`).
5. **Reproducible runs.** A run freezes its config, dataset hash, prompt and settings. Do not add hidden inputs.
6. **Plain words in the UI.** `web/src/lib/terms.ts` and `web/src/lib/glossary.ts` hold the names users see; the
   browser tests fail if internal names (runner, library, sweep…) reach the screen.
7. Add or update tests for behavioural changes. Tests must not need a GPU, Docker or network access (use the fake
   server in `tests/test_connectivity.py`). Use `uv sync --frozen` in CI; update `uv.lock` when changing deps.
8. Sign off your commits (`git commit -s`) to certify the
   [Developer Certificate of Origin](https://developercertificate.org/).

## Documentation

Docs live in `docs/` (index: [docs/README.md](docs/README.md)). When you change behaviour or configuration, update the
one page that owns that fact: the matching guide for user steps, `docs/reference/` for commands, settings and metrics,
`docs/reference/schemas.md` for contracts other code depends on, and `.env.example` for environment variables. Add a
line to `CHANGELOG.md`. Use placeholders such as `<model-id>` in examples rather than naming one model, OS or dataset.

## How the code is laid out

| Path | What lives there |
|---|---|
| `src/dgx_lab/pipeline.py` | One run: predict, score, KPI targets, frozen record |
| `src/dgx_lab/endpoints.py` | Where a model card's chat calls go (lab vLLM, Ollama, OpenAI-compatible) and the URL policy |
| `src/dgx_lab/endpoint.py`, `evals.py` | The command-line harness: endpoint validation, golden eval, reasoning split |
| `src/dgx_lab/eval_suites.py` | Benchmarks: N models × M datasets, one judge pass |
| `src/dgx_lab/model_server.py` | Download weights, serve one vLLM container, Ollama pulls |
| `src/dgx_lab/training/` | Fine-tuning: data checks, preflight, trainers, experiments |
| `src/dgx_lab/api/` | FastAPI routes, one file per area |
| `web/src/pages/` | One folder or file per tab |
| `configs/` | Model cards, datasets, prompts, scoring libraries, judges, KPI targets |

The bigger picture is in [docs/architecture.md](docs/architecture.md), and the frozen contracts are in
[docs/reference/schemas.md](docs/reference/schemas.md).

## Adding a backend

Model engines are resolved in `src/dgx_lab/endpoints.py`. An engine that speaks `/v1/chat/completions` usually needs
only a new branch in `resolve()` and a card schema entry in `model_cards.validate_endpoint`.

## Pull requests

- `main` is protected: every change goes through a pull request, and the CI checks must pass before merging.
- Describe the host you tested on (`uv run dgxlab doctor`) and, if relevant, which backend (vLLM, Ollama, an
  endpoint).
- Do not commit `.env`, `.api_token`, model weights, run records, or lab data under `~/dgx-lab`.
- Update the matching doc (`README.md`, `docs/`, `.env.example`) when behaviour or configuration changes, and add a
  line to `CHANGELOG.md` under *Unreleased*.

## Releasing (maintainers)

1. Bump `version` in `pyproject.toml` and `src/dgx_lab/__init__.py`, move *Unreleased*
   notes under a new `## [x.y.z] - YYYY-MM-DD` heading in `CHANGELOG.md`, merge to `main`.
2. Actions → **Release** → *Run workflow* on `main` → enter `x.y.z`.
   It tests, builds, tags `vx.y.z`, and publishes the GitHub Release with wheel + sdist.
3. The Release workflow then starts **Publish to PyPI**, which re-checks the tag and
   uploads to PyPI with Trusted Publishing (approve the `pypi` environment if prompted).
   To retry an existing tag: Actions → **Publish to PyPI** → *Run workflow* → `vx.y.z`.
4. Release tags are protected and can't be moved or deleted. To fix a bad release,
   ship a new patch version.
