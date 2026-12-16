# Install

This page covers installing DGX Lab, starting it, and checking what your machine can run.

DGX Lab runs on Linux, macOS, and Windows (through WSL or Git Bash). A GPU is optional: without one, you benchmark models through Ollama or an OpenAI-compatible endpoint.

## Requirements

| You want to | You need |
|---|---|
| Run the lab | [uv](https://docs.astral.sh/uv/), Python 3.12 (uv installs it), Node.js 20+ to build the UI |
| Benchmark models on CPU or Apple silicon | [Ollama](https://ollama.com) |
| Benchmark a remote model | Its base URL and an API key in an environment variable |
| Serve models with vLLM on your GPU | An NVIDIA GPU (CUDA 12+), Docker with the NVIDIA container toolkit, linux/amd64 or linux/arm64 |
| Fine-tune models | An NVIDIA GPU and the `train` extra (see [Extras](#extras)) |

## Install and start

```bash
git clone https://github.com/shashidhanekula96/dgx-lab
cd dgx-lab
./startup.sh
```

On Windows, run `startup.bat`. It starts the same script through Git Bash or WSL.

`./startup.sh` installs the Python dependencies, creates the data folder `~/dgx-lab`, generates the built-in datasets, builds the UI, and starts the server on <http://127.0.0.1:8080>. Run it again any time to restart the lab.

Open <http://127.0.0.1:8080>. The **Overview** page shows a **Get started** checklist.

## Check what your machine can run

```bash
uv run dgxlab doctor
```

The output lists each backend (vLLM, Ollama, OpenAI-compatible endpoints) as `OK` or `WAIT` with the reason, then suggests next steps. The **Overview** page shows the same checks.

## Run with Docker instead

If you don't want Python or Node on the host:

```bash
docker compose up                                              # Ollama on the host, or endpoints
OLLAMA_HOST=http://ollama:11434 docker compose --profile ollama up   # also run Ollama in a container
```

Data is stored in `./lab-data`. The container covers Ollama and endpoint models. To serve models with vLLM on your own GPU, use `./startup.sh` on the host.

## Extras

The base install needs no PyTorch, so the first start is quick. Some features need optional Python packages (the first two download PyTorch, about 2 GB). Set `DGX_LAB_EXTRAS` before `./startup.sh`:

```bash
DGX_LAB_EXTRAS="decision train" ./startup.sh
```

| Extra | Adds |
|---|---|
| `decision` | Decision-head models (Laya, JEV) |
| `train` | Fine-tuning on the **Train** page |
| `vision` | Hugging Face image datasets for vision experiments |

## Optional startup settings

| Variable | Effect |
|---|---|
| `BUILD_PUBLIC=1` | Also download the small public task sets (AG News, SAMSum, SQuAD, Banking77) |
| `START_UI=1` | Also start the Vite dev UI with hot reload on port 5173 |
| `DGX_LAB_ROOT` | Keep data somewhere other than `~/dgx-lab` |

All variables are listed in [Configuration](../reference/configuration.md).

## Next

[Quickstart](quickstart.md): score your first model.
