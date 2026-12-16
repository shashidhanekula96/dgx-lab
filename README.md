# DGX Lab

[![CI](https://github.com/shashidhanekula96/dgx-lab/actions/workflows/ci.yml/badge.svg)](https://github.com/shashidhanekula96/dgx-lab/actions/workflows/ci.yml)
[![License: MIT](https://img.shields.io/badge/License-MIT-blue.svg)](LICENSE)
![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue)

**A local benchmark, eval and fine-tuning lab for open LLMs.** Bring models from Hugging Face, Ollama or any
OpenAI-compatible endpoint, run them on the same datasets, and rank them on one leaderboard: score, latency,
throughput, GPU memory and energy, with every answer one click away.

It runs on Linux, macOS and Windows (WSL), and your data stays on your machine. You don't need a GPU: Ollama runs on CPU or Apple silicon, and endpoints reach any remote model. With an NVIDIA GPU, the lab also serves models with vLLM and fine-tunes them. The reference hardware is an NVIDIA DGX Spark.

> Status: **alpha (0.3.0)**. Configs, the API and the run-record format may still change.

![Overview: get-started checklist and what this machine can run](docs/img/screenshot-overview.png)

## Features

| | |
|---|---|
| **Models** | Serve Hugging Face models with vLLM on your GPU, pull Ollama models, or connect any OpenAI-compatible URL |
| **Datasets** | Built-in sets for classification, extraction, instruction following, tool calling, RAG, writing and domain expertise. Add your own JSONL, CSV, Parquet or Hugging Face data, with duplicate, leakage and imbalance checks. |
| **Benchmarks** | Several models × several datasets, with optional LLM judges |
| **Leaderboard** | Model × dataset matrix, rankings against your requirements, side-by-side significance tests |
| **Runs** | Every run saved with its config, prompt, dataset hash, answers and scores, and reproducible |
| **Train** | LoRA or full fine-tuning, data fixes, learning-rate finder, experiments. Tuned models are scored against their base. |

## Quickstart

You need [uv](https://docs.astral.sh/uv/) and Node.js 20+.

```bash
git clone https://github.com/shashidhanekula96/dgx-lab && cd dgx-lab
./startup.sh                 # installs, builds the UI, serves http://127.0.0.1:8080
uv run dgxlab doctor         # what this machine can run
```

Open <http://127.0.0.1:8080> and follow **Get started** on the Overview page:

1. **Add a model.** For example, start `ollama serve` and click **Pull** on an Ollama card.
2. **Pick datasets.** Several work offline right after install.
3. **Run a benchmark.** Choose what to measure, the datasets and the models.
4. **Read the leaderboard.**

### Pick how you run models

| You have | Use | First step |
|---|---|---|
| Any laptop or desktop, no GPU | **Ollama** | `ollama serve`, then **Pull** on a starter Ollama card (Qwen3 0.6B is about 500 MB) |
| An API key or a model server elsewhere (OpenAI, OpenRouter, LM Studio, a cloud vLLM) | **OpenAI-compatible endpoint** | **Models → Add model → OpenAI-compatible endpoint** |
| An NVIDIA GPU with Docker (CUDA 12+, arm64 or amd64) | **vLLM** | **Download**, then **Serve**, on a Hugging Face card |

Details for each: [Models guide](docs/guides/models.md) and [Connecting to your environment](docs/connecting.md).

### Other ways to run it

```bash
docker compose up                    # the lab in a container, for Ollama and endpoint models
docker compose --profile ollama up   # also runs Ollama in a container
```

**Command line only.** `pip install dgx-lab` (or `uv tool install dgx-lab`, `pipx install dgx-lab`) installs the
`dgxlab` harness without the UI: point it at any OpenAI-compatible server, run a golden test set and check KPI targets.

```bash
dgxlab init-config -o my-exp.yaml            # edit serve.base_url and serve.model_name
dgxlab check-endpoint --config my-exp.yaml   # URL, auth and model id
dgxlab run my-exp.yaml --execute --no-auth   # --no-auth only for a local server without a key
```

The full walkthrough is in the [Quickstart](docs/getting-started/quickstart.md).

## Documentation

| | |
|---|---|
| [Get started](docs/getting-started/install.md) | Install, Docker, first benchmark |
| [Guides](docs/README.md#guides) | Models, datasets, benchmarks, results, training, arena |
| [Reference](docs/README.md#reference) | CLI, configuration, metrics, REST API |
| [Troubleshooting](docs/troubleshooting.md) | Common problems and fixes |

## Privacy and safety

- The API, UI and the lab's vLLM server listen on `127.0.0.1` only.
- Prompts and data leave the machine only for endpoint models you mark `allow_remote: true`.
- API keys are read from environment variables and never written to disk.

See [SECURITY.md](SECURITY.md).

## Getting help

1. Run `uv run dgxlab doctor` and read [Troubleshooting](docs/troubleshooting.md).
2. Re-run a CLI command with `DGX_LAB_DEBUG=1` for a full traceback.
3. Still stuck? [Open an issue](https://github.com/shashidhanekula96/dgx-lab/issues/new/choose) with `dgxlab --version`
   and the `dgxlab doctor` output. **Redact tokens and private URLs.**
4. Report security problems privately through the
   [Security tab](https://github.com/shashidhanekula96/dgx-lab/security/advisories/new), never in an issue.

## Contributing

```bash
uv sync --group dev && uv run pytest -m "not live"   # no GPU, weights or network needed
```

See [CONTRIBUTING.md](CONTRIBUTING.md) and the [code of conduct](CODE_OF_CONDUCT.md). Changes are listed in the
[changelog](CHANGELOG.md).

## License

[MIT](LICENSE). Copyright (c) 2026 Shashikanth Dhanekula. Run `dgxlab credits` for details.
