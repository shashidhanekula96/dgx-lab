# Architecture

This page is for contributors. It shows how the parts of the lab fit together. For how to use the lab, start at the [docs index](README.md).

```mermaid
flowchart LR
  subgraph you[Your machine, 127.0.0.1]
    UI[React UI] -->|/api| API[FastAPI control plane :8080]
    CLI[dgxlab CLI] --> API
    API --> JOBS[Background jobs]
    JOBS --> PIPE[pipeline: predict, score, targets]
    PIPE --> REC[(~/dgx-lab: datasets, models, runs)]
    PIPE --> EP{endpoints.resolve}
    EP -->|vllm, jev: swap one at a time| VLLM[vLLM container :8000]
    EP -->|ollama: no swap| OLL[Ollama :11434]
    EP -->|laya| LAYA[in-process decision head]
  end
  EP -->|openai: allow_remote + https| REMOTE[OpenAI-compatible endpoint: cluster, OpenAI, OpenRouter]
  JOBS -->|downloads| HF[Hugging Face, Ollama library]
```

## Where model calls go

`src/dgx_lab/endpoints.py` resolves each card's `engine` to a base URL: the lab's vLLM container (`vllm`, `jev`, one model at a time), `OLLAMA_HOST` (`ollama`), the card's `endpoint.base_url` (`openai`), or an in-process decision head (`laya`).

Policy: loopback (and `DGX_LAB_TRUSTED_HOSTS`, for Docker) is always allowed; any other host needs `allow_remote: true`
on the card and https (or `insecure_http: true`). Keys come from the env var `endpoint.api_key_env` names. vLLM-only
request fields (`chat_template_kwargs`) are dropped unless `endpoint.server: vllm`. `dgxlab doctor` and the Overview
page report which backends the host supports (`host.py`).

## Packages

| Module | Role |
|--------|------|
| `api` | Local HTTP control plane and static UI. One router per area, shared helpers in `api/common.py` |
| `jobs` | Background jobs: thread per job, state in `~/dgx-lab/jobs/<id>.json`, one active job per resource |
| `catalog` | Model and dataset cards, phase board |
| `dataset_builder` | Config-driven `build:` cards (HF or local file → train/test/gold), inspect, card create/update |
| `checks` | Dataset schema, hashes, contamination, label skew, prompt length, dataset card |
| `model_cards` | Create/update model cards from the UI |
| `model_server` | Download (HF revision recorded, or Ollama pull), serve swap, stop, status, provenance |
| `endpoints` | Where each card's chat calls go, the remote-URL policy, Ollama pulls, Test connection |
| `audit` | Append-only `~/dgx-lab/audit.jsonl` for catalog and serving changes |
| `pipeline` | Score a model × dataset × split × runner and store KPI metrics |
| `prompts` | Versioned prompt templates (`configs/prompts`) re-rendered at run time |
| `sweeps` | Models × datasets as one job (Quick run batch), ordered to swap each vLLM model once |
| `eval_suites` / `judging` / `rag_metrics` | Benchmarks: N models × M datasets of one kind, one judge pass at the end |
| `energy` | GPU power/memory sampling during a run |
| `judge` | Opt-in LLM-as-judge scorer for free-text tasks |
| `scoring` / `insights` | Per-case scoring, aggregation, bootstrap intervals, run telemetry |
| `matrix` | Newest comparable run per (model, dataset) |
| `requirements` | Requirement profiles → ranked recommendation |
| `significance` | Paired bootstrap and McNemar between two runs |
| `settings` | Per-model defaults, the settings resolver, `settings_label` |
| `run_details` | The data behind the Run page: timing, diagnosis, quality |
| `playground` | One-off try of a row or free text on the served model |
| `arena` / `games` / `players` | Snake matches, editable rules, series, replay, leaderboard |
| `report` | Run report, leaderboard, comparable groups |
| `tracking` | Run registry under `records/runs/<id>` |
| `kpis` / `promotion` | Target (KPI gate) evaluation and local promotability |
| `host` / `runtime` / `monitoring` | Host capability checks (`dgxlab doctor`), vLLM admit/smoke/lock, snapshots |
| `training` | Data checks, preflight, Laya and LoRA trainers, experiments, registration |
| `vision` | Image → state → decision compound experiments |
| `corpus` / `large_corpus` / `rlcd_corpus` / `arena_corpus` | Built-in dataset builders |
| `endpoint` / `evals` | Command-line harness: URL and token rules, `check-endpoint`, golden eval with reasoning split |
| `cli` | `dgxlab doctor\|score\|status\|compare\|serve\|stop-serving\|download-model\|train\|run\|rerun\|check-endpoint\|init-config\|check-host\|credits` |

The frozen config shapes and file ownership are in [Schemas](reference/schemas.md).

## Vision to decision compound experiment

The `/vision` workflow uses the existing job, model-server, runtime dataset catalog, and evaluation pipeline. Hugging Face downloads the configured source records; image bytes are sent only to the loopback vLLM endpoint. Local image folders and generated artifacts stay under the DGX Lab data root.

```mermaid
flowchart LR
  UI[Vision experiment UI] --> API[POST /api/vision/experiments]
  API --> JOB[Serialized pipeline job]
  HF[Hugging Face image dataset] --> INGEST[Image source reader]
  LOCAL[Local folder + optional manifest] --> INGEST
  JOB --> INGEST
  INGEST --> VISION[Vision model serving stage]
  VISION -->|image payload to 127.0.0.1 only| VLLM[Single digest-pinned vLLM container for this platform]
  VLLM --> STATE[JSON state + text rendering + row status]
  STATE --> PROV[Experiment manifest: source/split hashes, model revision, prompt/schema hash, settings]
  STATE --> CHILD[Runtime dataset cards and JSONL splits]
  CHILD --> PIPE[Existing run_pipeline task scorer]
  PIPE --> SWAP[Existing one-model-at-a-time swap lifecycle]
  SWAP --> VLLM
  PIPE --> RUNS[Linked run IDs and KPI artifacts]
  CHILD -->|references present| KPI[Reference-based scores]
  CHILD -->|no reference| PRED[Prediction-only; no KPI score]
```

A vision model (a card with `modality: vision`) must pass the `POST /api/vision/smoke` check using a local sample on this host's platform (`linux/arm64` or `linux/amd64`). The check records the downloaded model revision and pinned image digest. The model server refuses vision serving until that exact revision and image pass; changing either requires a new smoke run. Install the optional image-dataset dependency with `uv sync --extra vision` to ingest Hugging Face datasets (`HF_TOKEN` is used for private sources).

## Benchmarks (eval suites)

**Benchmarks** (`/benchmark`, API `/api/evals`) score several models on one kind of eval: classification, extraction and summaries, instruction following, probability estimates, tool calling, grounded answers (RAG), writing quality or domain expertise. Ollama and endpoint models run first and are never swapped; vLLM models are served once each. Only one vLLM model is served at a time, so a judged eval runs in two phases. Every candidate answers first and its predictions are saved, then the judge model is served once and grades every saved run. Each model × dataset cell is an ordinary run, so Run detail, Leaderboard and Runs need nothing new.

```mermaid
flowchart LR
  UI[Benchmarks hub + new-benchmark wizard] --> API[POST /api/evals/suites]
  API --> JOB[eval-suite job on the pipeline resource]
  JOB --> SERVE1[Ollama / endpoint models, then swap_model per vLLM model]
  SERVE1 --> PIPE["run_pipeline(defer_judge) per dataset"]
  PIPE --> RUNS[Runs saved as awaiting_judge]
  RUNS --> SERVEJ[judge: swapped in once if it is a vLLM model]
  SERVEJ --> REJ[rejudge_run: judging.apply_judge]
  REJ --> RUB[configs/judges rubrics: score, RAG claims, criteria, pairwise]
  REJ --> GATES[aggregate_metrics + targets]
  GATES --> SUITE[eval-suites/id/suite.json matrix]
```

Libraries that need no judge (tool calls, multiple choice) finish in the first phase. RAG metrics are computed natively in `rag_metrics.py` with no ragas dependency. The schemas are in [Schemas](reference/schemas.md#eval-suites-frozen-contract).

## Live view of a running score

`GET /api/pipeline/progress` carries the counts plus, for model runs, a `live` block written by `dgx_lab/live.py`
(`LiveTracker`): rows scored, running accuracy, latency mean/p50/p95/max/last, token totals and tokens/s, current GPU
power and memory with a short trail, and the last 8 rows. It also names the mode, task, scorer, settings label and
concurrency. Writes are throttled to one per 0.5 s. Quick run shows it as the live panel; other pages show a compact
strip with a Details link. Decision and Perfect-answer/baseline runs report counts only.

## Training

`src/dgx_lab/training/` holds the config schema, run store, worker subprocess, trainers (`laya`, `lora`, shared step loop in `trainers/common.py`), preflight and registration. `api/routes_training.py` serves `/api/training/*`; the Train tab is `web/src/pages/train/`. A run is a folder under `<lab>/training/`; training holds the `gpu` job resource so it never overlaps serving or scoring. See [Training](guides/training.md).
