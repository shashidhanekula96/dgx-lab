# Configuration reference

This page lists the environment variables and the config files you can edit. Everything you configure lives under `configs/`, and the UI edits the same files.

## Environment variables

All are optional. The defaults work on a single machine. A commented template is in [.env.example](../../.env.example).

| Variable | Default | Purpose |
|---|---|---|
| `DGX_LAB_ROOT` | `~/dgx-lab` | Where models, datasets, runs and logs are kept |
| `DGX_LAB_API_PORT` | `8080` | API and built UI |
| `DGX_LAB_UI_PORT` | `5173` | Vite dev UI (`START_UI=1`) |
| `DGX_LAB_MODEL_PORT` | `8000` | The lab's vLLM container |
| `DGX_LAB_EXTRAS` | none | Python extras installed by `./startup.sh`: `decision`, `train`, `vision` |
| `VLLM_IMAGE` | the pinned image for your platform | vLLM image, as `image@sha256:<digest>` |
| `DGX_LAB_API_TOKEN` | generated into `$DGX_LAB_ROOT/.api_token` | Token for the lab's vLLM server |
| `DGX_LAB_SERVE_TIMEOUT_S` | `900` | How long to wait for a vLLM model to load |
| `HF_TOKEN` | none | Gated or private Hugging Face repos |
| `OLLAMA_HOST` | `127.0.0.1:11434` | Ollama server |
| *any name* | none | API keys for endpoint cards. Each card names its variable in `endpoint.api_key_env`. |
| `DGX_LAB_MODEL_BASE_URL` | `http://127.0.0.1:8000` | Point the vLLM runner somewhere else |
| `DGX_LAB_ALLOW_REMOTE` | unset | Set to `1` if `DGX_LAB_MODEL_BASE_URL` is not loopback |
| `DGX_LAB_TRUSTED_HOSTS` | unset | Extra hosts treated as local (used by Docker Compose) |
| `DGX_LAB_IMPORT_DIRS` | unset | Extra folders `file:` dataset sources may read (`:`-separated). `~/dgx-lab` and the repo are always allowed. |
| `DGX_LAB_TRAIN_PYTHON` | unset | A separate Python for training jobs |
| `DGX_LAB_ALLOW_LAYA_CPU` | unset | Let Laya run on CPU |
| `DGX_LAB_CUDA_PROBE_IMAGE` | unset | CUDA image for `doctor --probe-docker-gpu` |

Startup-only: `BUILD_PUBLIC=1` downloads the small public task sets, and `START_UI=1` starts the dev UI.

## Config folders

| Folder | Holds |
|---|---|
| `configs/models/` | [Model cards](#model-cards) |
| `configs/datasets/` | [Dataset cards](#dataset-cards) |
| `configs/prompts/` | Prompt templates ([Benchmarks](../guides/benchmarks.md#prompt-templates)) |
| `configs/libraries/` | Scorers: which metrics a task reports, and which targets apply |
| `configs/judges/` | Judge rubrics |
| `configs/kpis/tasks.yaml` | Target values ([Metrics](metrics.md#targets)) |
| `configs/requirements/` | Requirement profiles ([Results](../guides/results.md#requirement-profiles)) |
| `configs/runtime-candidates/` | The pinned vLLM image for each platform (`vllm-arm64.yaml`, `vllm-amd64.yaml`) |
| `configs/experiments/` | Legacy experiment configs for `dgxlab run` |

## Model cards

`configs/models/<id>.yaml`. All cards need `id`, `name`, `engine` and `served_name`.

**vLLM:**

```yaml
id: my-model                 # lowercase letters, digits, _ or -
name: My model
engine: vllm
role: serve
repo: org/model-name         # Hugging Face repo
revision: <40-hex commit>    # optional: pin the download
local_dir: my-model          # folder under ~/dgx-lab/models
served_name: my-model
params_b: 8                  # used for estimates and requirement profiles
reasoning: true              # enables the thinking on/off setting
serve:
  max_model_len: 8192
  gpu_memory_utilization: 0.85
  extra_args: ["--enable-prefix-caching"]
```

`serve.extra_args` can't set flags the lab controls (`--host`, `--port`, `--api-key`, `--served-model-name`, `--max-model-len`, `--gpu-memory-utilization`).

**Ollama:**

```yaml
id: my-ollama-model
name: My Ollama model
engine: ollama
served_name: llama3.2:3b
endpoint:
  model: llama3.2:3b         # the Ollama model name
```

**OpenAI-compatible endpoint:**

```yaml
id: my-endpoint-model
name: My endpoint model
engine: openai
served_name: my-model
endpoint:
  base_url: https://api.example.com
  model: org/model-name      # the name the server expects
  api_key_env: MY_PROVIDER_KEY   # the variable that holds the key, never the key itself
  allow_remote: true         # required for any host other than this machine
  insecure_http: false       # allow http:// to a remote host (private network, SSH tunnel)
  server: openai             # vllm | openai | other. Only vllm gets the thinking switch.
```

An inline `api_key` is refused.

**Per-model defaults** (any chat card): a `defaults:` block holds the base prompt, default template and generation settings shown under **Models → Settings**. Its fields are in [Schemas](schemas.md#model-defaults-defaults-block-in-configsmodelsidyaml).

## Dataset cards

`configs/datasets/<id>.yaml`. Cards created from **Datasets → Add dataset** have a `build:` block:

```yaml
id: my-dataset               # lowercase letters, digits, _ or -
name: My dataset
task: categorize             # categorize | route | extract | summarize | probability | instruct | toolcall
license: cc-by-4.0
source: hf:org/name
local_dir: my-dataset
build:
  source: hf:org/name        # or file:/abs/path.jsonl | .csv | .parquet (see DGX_LAB_IMPORT_DIRS)
  config: default            # Hugging Face config name
  hf_splits: [train, test]   # pooled, then sampled
  sample: 12000              # rows kept before splitting; omit to keep all
  seed: 1
  ratios: {train: 0.8, test: 0.1, gold: 0.1}
  fields:                    # lab field -> your column
    text: text
    label: label
    context: null
    question: null
    answer: null
  label_names: [World, Sports, Business, Sci/Tech]   # optional, maps integer labels
  prompt: "Reply with exactly one category from: {labels}.\n\n{text}"
```

Build it with **Build** on the Datasets page or `./scripts/build-datasets --id <id>`.
