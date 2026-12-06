# DGX Lab

[![CI](https://github.com/shashidhanekula96/dgx-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/shashidhanekula96/dgx-lab/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)

**A local benchmark, eval and fine-tuning lab for open LLMs.** Bring models from Hugging Face, Ollama or any
OpenAI-compatible endpoint, run them on the same datasets, and rank them on one leaderboard: score, latency,
throughput, GPU memory and energy, with every answer one click away.

It runs on your own machine and keeps everything there. The reference box is an NVIDIA DGX Spark (GB10), but any
Linux or macOS machine works: an NVIDIA GPU for local vLLM, Ollama for CPU or Apple silicon, or a remote
endpoint (a vLLM server on a cloud cluster, OpenAI, OpenRouter) for anything bigger.

> Status: **alpha (0.3.0)**. Configs, the API and the run-record format may still change.

![Overview: get-started checklist and what this machine can run](docs/img/screenshot-overview.png)

## What you can do

| | |
|---|---|
| **Models** | Download from Hugging Face and serve with vLLM on your GPU, pull into Ollama, or connect any OpenAI-compatible URL. Test connection before you run. |
| **Datasets** | Built-in sets for classification, extraction, instruction following, tool calling, RAG, writing and domain expertise. Add your own JSONL or a Hugging Face dataset; the lab checks for duplicates, leakage and imbalance. |
| **Benchmarks** | Pick what to measure, the datasets and several models. Each model answers the same rows; GPU models load once each, Ollama and endpoint models need no loading; judged evals run a judge model once at the end. |
| **Leaderboard** | Every model on every dataset, rankings with weights for the datasets you care about, and side-by-side diffs of two runs. |
| **Runs** | Every run is frozen: config, prompt, dataset hash, each answer and its score, latency, tokens, GPU and energy. Re-run or re-judge any of it. |
| **Train** | Fine-tune with LoRA (or fully, for small models), with data checks, learning-rate finder, grid search and learning curves. The tuned model is registered and scored against its base. |
| **Arena** | Models play a Snake environment, scored over seeded series. |

## Quickstart

You need [uv](https://docs.astral.sh/uv/) and Node.js 20+ (for the UI build). Then pick how you will run models.

```bash
git clone https://github.com/shashidhanekula96/dgx-lab && cd dgx-lab
./startup.sh                 # installs, builds the UI, serves http://127.0.0.1:8080
uv run dgxlab doctor         # what this machine can run, and what to do next
```

Open <http://127.0.0.1:8080>. The Overview page walks you through four steps: add a model, pick datasets, run a
benchmark, read the leaderboard.

### Option A: Ollama (any laptop, no GPU needed)

```bash
ollama serve                 # https://ollama.com
```

On **Models**, the sample cards *Qwen3 0.6B (Ollama)* and *Qwen3 8B (Ollama)* are ready; click **Pull**. Or
**Add model → Ollama** and type any name from the Ollama library, such as `llama3.2:3b`.

### Option B: an OpenAI-compatible endpoint (LM Studio, llama.cpp, a cloud vLLM, OpenAI, OpenRouter)

**Add model → OpenAI-compatible endpoint**, then enter the base URL, the model name, and the *name* of the environment
variable that holds the key (for example `OPENROUTER_API_KEY`). Export that variable before `./startup.sh`.
Keys are read from the environment only and never written to disk. A server that is not on this machine needs
your explicit consent on the card (`allow_remote`) and https.

### Option C: vLLM on your NVIDIA GPU (DGX Spark, or any x86_64/arm64 CUDA 12+ host with Docker)

On **Models**, click **Download** and then **Serve** on any Hugging Face model, or from the shell:

```bash
./scripts/phase1 download-model qwen3-8b
./scripts/phase1 serve qwen3-8b
```

The vLLM image is digest-pinned per platform (`configs/runtime-candidates/`); override it with `VLLM_IMAGE`.
One GPU model is served at a time, and benchmarks swap between them automatically.

### Docker (no local Python or Node)

```bash
docker compose up                    # uses Ollama on this machine, or endpoints
docker compose --profile ollama up   # also runs Ollama in a container
```

The container covers Ollama and endpoint models. For local vLLM serving, use `./startup.sh` on the host.

### Command line only (PyPI, no UI)

The `dgx-lab` package on PyPI is the command-line harness: point it at any OpenAI-compatible server, run a golden
test set, apply KPI targets and keep a reproducible run record. The UI, the catalog and Benchmarks run from a clone.

```bash
uv tool install dgx-lab                      # or: pipx install dgx-lab · pip install dgx-lab
dgxlab init-config -o my-exp.yaml            # starter experiment; edit serve.base_url and serve.model_name
dgxlab check-endpoint --config my-exp.yaml   # URL, auth and model id via GET /v1/models
dgxlab run my-exp.yaml --execute             # golden eval + KPI targets
```

A local server with no API key (Ollama, LM Studio, llama.cpp) takes `--no-auth`, accepted for loopback addresses only.
Recipes for each backend, SSH tunnels and gateways: [docs/connecting.md](docs/connecting.md).

## The workflow

```
Set up                 Test                     Results                  Improve
Models  ─┐             Benchmarks (N models     Leaderboard (matrix,     Train (LoRA / full,
Datasets ├──────────▶  × M datasets)  ───────▶  rankings, side by side)  ──▶ registered as a model,
Prompts ─┘             Quick run · Arena        Runs (every answer)          back into Benchmarks
```

How one run is made (every Benchmark cell is one of these):

```mermaid
flowchart LR
  A[Model, dataset, split, prompt] --> B[Check data] --> C[Generate answers] --> D[Score each row]
  D --> E[Metrics and targets] --> F[Frozen run record] --> G[Leaderboard and Runs]
```

## Command line

```bash
uv run dgxlab doctor                               # host capabilities and next steps
uv run dgxlab check-host --json                    # OS, CPU, memory, GPU profile
uv run dgxlab check-endpoint --base-url http://127.0.0.1:11434 --model qwen3:0.6b --no-auth
uv run dgxlab download-model ollama-qwen3-tiny     # HF weights, or an Ollama pull for Ollama cards
uv run dgxlab score --model ollama-qwen3-tiny --dataset support-intent --split gold --limit 50
uv run dgxlab status                               # list runs
uv run dgxlab compare <run_a> <run_b>
uv run dgxlab train list | show <id> | start --config cfg.json | experiment --config cfg.json
```

## Configuration

Everything is config as code under `configs/`: model cards (`configs/models/*.yaml`), datasets, prompt templates,
scoring libraries, judges and KPI targets. The UI edits the same files. Runtime data (weights, datasets, runs, logs)
lives in `~/dgx-lab` (`DGX_LAB_ROOT`). See [.env.example](.env.example) for every environment variable.

A model card for an endpoint:

```yaml
id: my-cluster-qwen
name: Qwen3 32B on our cluster
engine: openai
served_name: qwen3-32b
endpoint:
  base_url: https://vllm.my-cluster.example.com
  model: Qwen/Qwen3-32B
  api_key_env: CLUSTER_API_KEY
  allow_remote: true
  server: vllm        # vllm accepts the thinking on/off switch; openai-style APIs do not
```

## Safety

- The lab API and UI listen on **127.0.0.1 only**; the local vLLM container is loopback and token-protected.
- Prompts and dataset rows leave the machine only for endpoint cards you mark `allow_remote: true`.
- API keys come from environment variables and never reach model cards, run records or logs.
- See [SECURITY.md](SECURITY.md).

## Docs

- [Connecting to your environment](docs/connecting.md): backend recipes, SSH tunnels, troubleshooting
- [Explainer](docs/explainer.md): what a run is and how to read a comparison
- [Datasets and tasks](docs/datasets-and-tasks.md): splits, tasks, adding your own data
- [Evaluation and KPIs](docs/evaluation-and-kpis.md): metrics, targets, energy, a repeatable test plan
- [Training](docs/training.md): data fixes, LoRA, experiments, learning-rate finder
- [Architecture](docs/lab-architecture.md) and [schemas](docs/lab-schemas.md)
- [Changelog](CHANGELOG.md)

## Development

```bash
uv sync --group dev                    # add --extra decision / train / vision as needed
uv run pytest -m "not live"            # no GPU or weights needed
uv run ruff check src tests && uv run ruff format --check src tests
cd web && npm ci && npm run lint && npm run build
PLAYWRIGHT_START_SERVER=1 npx playwright test
```

Live tests score real weights: `DGX_LAB_LIVE=1 uv run pytest -m live`. The model × dataset matrix for them is
`configs/testing/model-dataset-matrix.yaml`. See [CONTRIBUTING.md](CONTRIBUTING.md).

## Getting help

1. Run `uv run dgxlab doctor`, and see [docs/connecting.md](docs/connecting.md) for backend recipes and troubleshooting.
2. Re-run a CLI command with `DGX_LAB_DEBUG=1` for a full traceback.
3. Still stuck? [Open an issue](https://github.com/shashidhanekula96/dgx-lab/issues/new/choose) with `dgxlab --version`
   and `dgxlab doctor` output. **Redact tokens and private URLs.**
4. Security problems go to the [Security tab](https://github.com/shashidhanekula96/dgx-lab/security/advisories/new),
   never an issue.

## License and credits

[MIT](LICENSE). Contributions are welcome: see [CONTRIBUTING.md](CONTRIBUTING.md) and the
[code of conduct](CODE_OF_CONDUCT.md).

```text
$ dgxlab credits
dgx-lab 0.3.0
Copyright (c) 2026 Shashikanth Dhanekula
Author: Shashikanth Dhanekula
License: MIT (SPDX-License-Identifier: MIT)
```
