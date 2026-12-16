# Changelog

All notable changes to this project will be documented in this file.

## [Unreleased]

### Changed
- Documentation reorganised into Get started, Guides, Concepts and Reference (CLI, configuration, metrics, REST API),
  with a troubleshooting page.
- No model, dataset or hardware is assumed by default: `scripts/phase1` commands and the arena and smoke APIs need an
  explicit model id, the vLLM runtime candidates are named per platform (`vllm-arm64.yaml`, `vllm-amd64.yaml`), and
  training skips the memory check instead of assuming a GPU size when memory can't be read.
- `./startup.sh` no longer installs the `decision` extra (PyTorch, ~2 GB) just because an NVIDIA GPU is present; set
  `DGX_LAB_EXTRAS` to opt in. The base install is 37 packages instead of 74 and skips about 1 GB of PyTorch and CUDA
  downloads.
- README and docs link the public repository, list the three ways to run models side by side, and document
  `DGX_LAB_IMPORT_DIRS`.

### Security

- Dependency updates that clear all open Dependabot alerts: Pillow 13.0, filelock 4.6, certifi 2026.11.20, setuptools
  84.2; in the web UI react-router 7.18.7, vite 8.4.4, source-map-js 1.3.

### Fixed

- The Arena's "GPU busy" check read the default lab folder instead of the current one.

## [0.3.0] - 2026-12-05

The full lab: a local UI for downloading or connecting models, running model × dataset benchmarks, ranking them on a
leaderboard, and fine-tuning. The command-line harness from 0.2.x keeps working and is still what the PyPI package
installs; the UI runs from a clone (`./startup.sh` or `docker compose up`).

### Added

- **Lab UI and API** on 127.0.0.1:8080 with grouped navigation (Set up · Test · Results · Improve) and a Get started
  checklist on Overview.
- **Model backends:** vLLM on NVIDIA GPUs (`linux/arm64` DGX Spark and `linux/amd64`, digest-pinned image per
  platform), Ollama (the lab pulls models, no swapping), and any OpenAI-compatible endpoint (LM Studio, llama.cpp,
  vLLM/TGI clusters, OpenAI, OpenRouter). Remote hosts need `allow_remote: true` on the model card and https; keys
  are read only from the environment variable the card names. **Test connection** on the Models page.
- **Benchmarks:** N models × M datasets for classification, extraction and summaries, instruction following,
  probability estimates, tool use, grounded answers (RAG), writing quality and domain expertise, with one judge pass
  at the end and a per-benchmark ranking.
- **Leaderboard** (model × dataset matrix, weighted rankings, side by side with paired significance tests) and
  **Runs**, where every run is frozen with its config, dataset hash, prompt, answers, latency, tokens and energy.
- **Quick run** for one model with full control over prompt and generation settings; **Prompts** with a playground;
  **Arena** (Snake) for chat and decision models.
- **Datasets:** built-in sets for every task kind; add JSONL, CSV, Parquet or Hugging Face data with duplicate,
  leakage and imbalance checks.
- **Training:** LoRA or full fine-tune with data fixes, a learning-rate finder, grid search, seeds and learning
  curves; tuned models are registered and scored against their base.
- `dgxlab doctor` (what this machine can run), `score`, `download-model`, `serve`, `stop-serving` and `train`
  commands; `dgxlab-server` for the API and UI.
- Reasoning-model support: `<think>` blocks and server-side `reasoning_content` / `reasoning` are separated from the
  answer before scoring, kept on each case, and counted in `reasoning_cases`. Replies cut off mid-reasoning fail with
  a hint to raise `max_tokens`. Opt out with `eval.strip_reasoning: false`.
- `./startup.sh` for Linux and macOS, a Docker image and `docker-compose.yml` (with an optional Ollama profile), and
  CI jobs for the UI, browser tests and the Docker build.

### Security

- The lab API and UI listen on 127.0.0.1 only; the lab's vLLM container publishes on 127.0.0.1 only.
  `scripts/phase1 serve` refuses any other bind address.
- The vLLM API key is passed as `VLLM_API_KEY`, never on the command line, and `--trust-remote-code` is off unless a
  model card adds it (JEV, which ships custom code, keeps it).
- Expanded `SECURITY.md`: response targets, scope, security model, what run records contain, supply chain and an
  operator hardening checklist.
- API requests can only read experiment configs under `configs/` and `file:` dataset sources under the lab
  folder, the repo or `DGX_LAB_IMPORT_DIRS`. API responses carry short error messages, never stack traces.
- `.gitattributes` (LF line endings, scripts stay runnable from Windows checkouts), `CODEOWNERS`, and `.gitignore`
  patterns for model weights.

### Changed

- `dgxlab check-host` and the runtime candidate `requires:` block are shared by the CLI and the lab; vLLM admit checks
  both the candidate's `requires:` and the image platform.
- CI tests Linux and macOS × Python 3.11–3.13. The lab is not supported natively on Windows (use WSL);
  `startup.bat` starts the lab inside WSL.

## [0.2.1] - 2026-11-21

### Security

- Upgraded locked dependencies; `certifi` 2026.7.22 → 2026.11.20 fixes PYSEC-2026-4320.
- Dependabot version updates for `uv` and GitHub Actions.

### Added

- Manual `Release` workflow (Actions → Release → Run workflow) that tags `main`, builds, and publishes a GitHub Release from CHANGELOG notes.
- `Publish to PyPI` workflow (Trusted Publishing); the Release workflow triggers it, so new versions install with `pip install dgx-lab`.

## [0.2.0] - 2026-11-16

Public-readiness release: works from a plain `pip install`, connects to any
OpenAI-compatible backend, and hardens defaults.

### Added

- `dgxlab check-endpoint`: verifies URL, auth, and model id via `GET /v1/models`.
- `dgxlab init-config`: writes a starter experiment (`configs/experiments/local-example.yaml`).
- `--no-auth` for token-less **loopback** servers (Ollama, LM Studio, llama.cpp); rejected for remote hosts.
- `--model` flag, `DGX_LAB_BASE_URL` env var, and `serve.api_key_env` (name of the env var holding the token).
- Default golden set, KPI gates and starter config are bundled in the wheel.
- `docs/connecting.md` with per-backend recipes, SSH-tunnel pattern and troubleshooting.
- GitHub Actions CI (ruff + pytest on Linux/macOS/Windows × Python 3.11–3.13, wheel smoke test).
- Code of Conduct, issue templates, end-to-end tests against a real local HTTP server.

### Changed

- `dgxlab run` now reads `serve.base_url`, `serve.model_name`, `serve.max_tokens`,
  `serve.temperature`, `resources.timeout_s`, `eval.golden` and `kpis.config` from the
  experiment YAML (precedence: CLI flag > env > YAML > default).
- Clean one-line errors with exit code 2 instead of tracebacks (`DGX_LAB_DEBUG=1` restores them).
- Development status set to Alpha.
- Removed unused `promotion`, `resources.max_concurrent_requests` and `tracking` keys from `base.yaml`.

### Fixed

- Installed (non-editable) package crashed on `run --execute` because default eval files were not found.
- Base URLs ending in `/v1` produced `/v1/v1/chat/completions` requests.
- Failed executions left runs stuck in `running`; they are now marked `failed` with a note.
- `scripts/phase1` loopback check treated `1` or `:` as loopback (unquoted glob `[::1]`).

### Security

- Reject credential-like query parameters (`?api_key=`, `?token=`, …) in base URLs.
- Refuse to record experiment configs containing literal secrets.
- Treat all of `127.0.0.0/8` as loopback.
- Compose: token passed via `VLLM_API_KEY` env instead of `--api-key` argv; `--trust-remote-code` removed;
  `VLLM_IMAGE` / `DGX_LAB_API_TOKEN` now required at compose time.
- SECURITY.md now points to GitHub private vulnerability reporting.

## [0.1.0] - 2026-11-12

### Added

- Multi-OS host profile detection (`dgxlab check-host`) with CPU / memory / GPU / Docker capability recording.
- Secure endpoint validation for loopback HTTP and remote HTTPS + bearer token.
- Run provenance: each run stores `operator` and `host` profile (no secrets).
- Mandatory author credits (`dgxlab credits`) and SPDX headers.
- MIT license, security policy, contributing guide, and GitHub Actions CI.

### Changed

- DGX Spark / ARM64 constraints moved into the optional Spark runtime candidate.
- Compose publish host is configurable; defaults remain loopback-only.
