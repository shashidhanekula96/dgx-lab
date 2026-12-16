# CLI reference

This page lists every `dgxlab` command and the helper scripts. Run commands from the repo folder with `uv run dgxlab <command>`. Every command accepts `--help`.

| Command | Purpose |
|---|---|
| [`doctor`](#dgxlab-doctor) | What this machine can run, and what to do next |
| [`score`](#dgxlab-score) | Score one model on one dataset split |
| [`status`](#dgxlab-status) | List runs, or show one |
| [`compare`](#dgxlab-compare) | Diff two runs |
| [`download-model`](#dgxlab-download-model) | Download weights, or pull an Ollama model |
| [`serve`](#dgxlab-serve), [`stop-serving`](#dgxlab-stop-serving) | Start or stop the lab's vLLM server |
| [`train`](#dgxlab-train) | Fine-tuning runs and experiments |
| [`run`, `rerun`](#legacy-run-and-rerun) | Legacy experiment configs |

## dgxlab doctor

```bash
uv run dgxlab doctor [--probe-docker-gpu]
```

Checks the platform, the NVIDIA GPU, Docker, Ollama and every Ollama or endpoint card, then prints next steps. `--probe-docker-gpu` also starts a CUDA container to test GPU access from Docker.

## dgxlab score

```bash
uv run dgxlab score --model <model-id> --dataset <dataset-id> [options]
```

Same as one **Quick run**. Prints the run as JSON.

| Option | Default | Meaning |
|---|---|---|
| `--model` | required | Model card id |
| `--dataset` | required | Dataset id |
| `--split` | `gold` | `gold`, `test` or `train` |
| `--runner` | from the model | `endpoint` (chat model), `decision`, `oracle` (perfect answers), `baseline` (simple rule) |
| `--library` | from the task | Scorer id from `configs/libraries/` |
| `--limit` | all rows | Row limit |
| `--temperature`, `--max-tokens`, `--top-p` | model defaults | Generation settings |
| `--frequency-penalty`, `--presence-penalty` | model defaults | Generation settings |
| `--thinking` | model default | `on` or `off`, for reasoning models |
| `--concurrency` | model default | Requests in flight |
| `--system-prompt` | model default | System prompt text |
| `--prompt-id` | model default | Template id from `configs/prompts/` |
| `--judge-model` | none | Judge for the `judge` scorer |
| `--decision-adapter` | `auto` | `auto`, `none` or `reference-choice` (decision models) |
| `--token`, `--base-url` | env | Override the vLLM token and URL |

Examples:

```bash
uv run dgxlab score --model <model-id> --dataset <dataset-id> --runner oracle         # ceiling
uv run dgxlab score --model <model-id> --dataset <dataset-id> --limit 100 --thinking off
```

## dgxlab status

```bash
uv run dgxlab status [run_id]
```

With no id, lists all runs as JSON. With an id, shows that run.

## dgxlab compare

```bash
uv run dgxlab compare <left_run_id> <right_run_id>
```

Diffs the configs and metrics of two runs.

## dgxlab download-model

```bash
uv run dgxlab download-model <model-id>
```

For a vLLM or Laya card, downloads the Hugging Face snapshot at the pinned commit into `~/dgx-lab/models/`. For an Ollama card, pulls the model into Ollama. Set `HF_TOKEN` for gated repos.

## dgxlab serve

```bash
uv run dgxlab serve <model-id> [--timeout SECONDS] [--no-wait]
```

Swaps the lab's vLLM server to this model: stop, start, wait until it answers, run a short check. `--no-wait` returns once the container is started.

## dgxlab stop-serving

```bash
uv run dgxlab stop-serving
```

## dgxlab train

```bash
uv run dgxlab train list
uv run dgxlab train show <run_id>
uv run dgxlab train start --config run.json [--stop-server]
uv run dgxlab train start --run <run_id> [--stop-server]       # re-run a past run's config
uv run dgxlab train resume <run_id> [--stop-server]
uv run dgxlab train experiment --config experiment.json [--stop-server]
uv run dgxlab train compare <run_id> <run_id> [...]            # 2 to 6 runs
uv run dgxlab train clean <run_id> [--preview]                 # keep only the best checkpoint
```

`--stop-server` stops the vLLM server to free the GPU. An experiment config is a training config with `variants`, `grid`, `seeds` or `learning_curve` beside it. The format is in [Schemas](schemas.md#training-frozen-contract).

## Legacy: run and rerun

```bash
uv run dgxlab run <experiment.yaml> [--execute]
uv run dgxlab rerun <run_id> [--execute]
```

These freeze an experiment YAML from `configs/experiments/` into a run, and with `--execute` run a smoke eval against the served vLLM model. For new work, use `score` or **Benchmarks**.

## Scripts

| Script | Purpose |
|---|---|
| `./startup.sh` (`startup.bat` on Windows) | Install, build the UI, prepare `~/dgx-lab`, start the server |
| `./scripts/lab-server` | Start only the API and built UI on `DGX_LAB_API_PORT` |
| `./scripts/lab-ui` | Start the Vite dev UI on `DGX_LAB_UI_PORT` |
| `./scripts/build-datasets [--id <id>]` | Build one dataset card, or the small public sets |
| `./scripts/build-large-datasets` | Download the large Hugging Face sets, then score perfect-answer and baseline runs on them |
| `./scripts/phase1 <command> <model-id>` | Low-level vLLM lifecycle: `init`, `check-host`, `download-model`, `admit`, `serve`, `stop`, `smoke`, `lock` |
