# Lab schemas (frozen contract)

The config shapes and API contracts that the dataset, model, compare and pipeline workstreams share. If you change a shape here, update every consumer.

## Ownership

| Area | Python | API router | Web |
|---|---|---|---|
| Jobs (shared) | `jobs.py` | `api/routes_jobs.py` | `web/src/api/jobs.ts`, `components/JobStatus.tsx` |
| Datasets | `dataset_builder.py`, `checks.py` | `api/routes_datasets.py` | `web/src/api/datasets.ts`, `pages/DatasetsPage.tsx` |
| Models | `model_server.py`, `endpoints.py`, `catalog.py` (model cards), `audit.py` | `api/routes_models.py`, `api/routes_runs.py` (repro) | `web/src/api/models.ts`, `pages/ModelsPage.tsx`, `pages/ModelForm.tsx` |
| Leaderboard | `matrix.py`, `requirements.py`, `significance.py` | `api/routes_compare.py` | `web/src/api/compare.ts`, `pages/ComparePage.tsx` |
| Quick run | `pipeline.py`, `sweeps.py`, `prompts.py` | `api/routes_pipeline.py` | `web/src/api/pipeline.ts`, `pages/RunPage.tsx` |
| Benchmarks | `eval_suites.py`, `judging.py`, `rag_metrics.py` | `api/routes_evals.py` | `web/src/api/evals.ts`, `pages/evals/` |
| Host | `host.py`, `runtime.py` | `api/routes.py` (`/health`, `/host`) | `pages/HomePage.tsx` |

`api/common.py` holds `_mutate_error`, `_dataset_or_404` and `GenerationBody`. `_mutate_error` maps `JobBusy` and `CatalogLockedError` to 409, `FileNotFoundError` and `KeyError` to 404, and `ValueError` to 400.

## Jobs

```python
from dgx_lab.jobs import submit, Job, JobBusy
state = submit(kind, resource, fn, params={...})   # fn(job) runs in a thread; its return value is stored as result
job.progress(done, total, "message"); job.log("line"); job.raise_if_cancelled()
```

- `kind` is one of `dataset-build`, `model-download`, `serve`, `serve-stop`, `sweep`, `pipeline-run`, `eval-suite`, `rejudge`, `vision-smoke`, `compound-experiment` or a training kind (`train`, `train-experiment`, …).
- `resource` is the exclusivity key: `dataset:<id>`, `model:<id>`, `serve`, `pipeline` or `gpu`. A second active job on the same key raises `JobBusy`, which the API returns as 409.
- Routes: `GET /api/jobs?kind=`, `GET /api/jobs/{id}`, `POST /api/jobs/{id}/cancel`.
- Statuses: `queued`, `running`, `succeeded`, `failed`, `cancelled`, `interrupted`. A job that was still active when the server stopped reads back as `interrupted`.
- Long-running POST endpoints return the job state (`{"id", "status", ...}`) with status 200. In the UI, `useJob(id)` together with `<JobStatus job={...} />` polls the job until it finishes.

## Dataset card `build:` block

Cards with no `build:` block keep their hard-coded builders.

```yaml
id: ag-news-large            # ^[a-z0-9][a-z0-9_-]{0,63}$
name: AG News (large)
task: categorize             # categorize | route | extract | summarize | probability | instruct | toolcall
license: unspecified-public
source: hf:fancyzhx/ag_news  # shown in the UI
local_dir: ag-news-large
description: Four-way news topic.
build:
  source: hf:fancyzhx/ag_news        # or file:/abs/path.{jsonl,csv,parquet} under ~/dgx-lab, the repo or $DGX_LAB_IMPORT_DIRS
  config: default                    # HF config name (hf: only)
  hf_splits: [train, test]           # pooled, then sampled (hf: only)
  sample: 12000                      # rows kept before splitting; omit to keep all
  seed: 1
  ratios: {train: 0.8, test: 0.1, gold: 0.1}
  fields:                            # record field -> source column
    text: text
    label: label                     # categorize/route/probability reference
    context: null                    # extract
    question: null                   # extract
    answer: null                     # extract/summarize reference
  label_names: [World, Sports, Business, Sci/Tech]   # optional: maps int labels; else derived from train
  prompt: "Reply with exactly one category from: {labels}.\n\n{text}"
```

Every built row has the same shape as the existing records, so `checks.check_dataset` and `run_pipeline` take it as-is:

```json
{"id": "<dataset>-<split>-<i>", "task": "...", "split": "...", "source": "...", "license": "...",
 "reference": "<string>", "messages": [{"role": "user", "content": "<rendered prompt>"}],
 "fields": {"text": "...", "label": "...", ...}}
```

`fields` holds the raw mapped values so that `prompt_id` templates can re-render the row at run time.

## Model card `serve:` block

```yaml
serve:
  max_model_len: 8192
  gpu_memory_utilization: 0.85
  extra_args: ["--enable-prefix-caching"]
```

Model cards created from the UI need at least `id`, `name`, `engine` (`vllm`, `ollama` or `openai`) and `served_name`. A `vllm` card also needs `repo`, `role: serve` and `local_dir`; `ollama` and `openai` cards need an `endpoint:` block (below) and take no `serve:` block. An optional `revision` on the card pins a 40-hex HF commit for download. The download step records the resolved commit in `<model dir>/.dgx-lab-download.json`, and `list_models` exposes it as `revision` (with `revision_pin` and `downloaded_at`).

`serve.extra_args` entries must be plain flags or values. Flags the lab controls (`--host`, `--port`, `--api-key`, `--served-model-name`, `--max-model-len`, `--gpu-memory-utilization`) are refused. All compose files share the project `deployments` and container `dgx-lab-vllm`, so one `down` stops whichever model is serving.

## Model card `endpoint:` block (Ollama and OpenAI-compatible)

```yaml
engine: openai                 # or ollama
endpoint:
  base_url: https://vllm.my-cluster.example.com   # openai: required; ollama: defaults to OLLAMA_HOST
  model: Qwen/Qwen3-32B        # the name the server expects (qwen3:8b for Ollama); default served_name
  api_key_env: CLUSTER_API_KEY # the variable holding the key; never the key itself
  allow_remote: true           # required for any host other than loopback / DGX_LAB_TRUSTED_HOSTS
  insecure_http: false         # allow http:// to a remote host (private clusters, SSH tunnels)
  server: vllm                 # vllm | openai | other; only vllm receives chat_template_kwargs
```

An inline `api_key` is refused. `endpoints.check_url` enforces the remote policy on save and again before every call. `GET /api/models` adds `endpoint` (the block plus `base_url`, `key_set`, `remote`, and `server_up` for Ollama; never the key) and `needs_swap` to each card.

| Route | Purpose |
|---|---|
| `POST /api/models/{id}/download` | vLLM/Laya: Hugging Face snapshot. Ollama: `/api/pull` streamed into the job. OpenAI-compatible: 400 |
| `POST /api/models/{id}/probe` | Test connection (Ollama and OpenAI-compatible only): `{ok, base_url, model, remote, models[], reply, latency_ms}` or `{ok: false, error, …}` |
| `GET /api/host` | `{ok, hostname, platform, summary, checks[{name, ok, detail}]}`; the same checks as `dgxlab doctor` |

## Requirements profile: `configs/requirements/<id>.yaml`

```yaml
id: support-triage
name: Support triage
split: gold
row_limit: all            # all | <int>, must match the runs being compared
constraints:
  - {dataset: support-category, metric: exact_match, op: ">=", value: 0.85}
  - {task: route, metric: mean_f1, op: ">=", value: 0.8}       # every dataset with that task
  - {dataset: "*", metric: p95_latency_ms, op: "<=", value: 800}
  - {model: params_b, op: "<=", value: 10}                      # model-card field
weights: {support-category: 2, support-intent: 1}               # dataset -> weight for ranking (default 1)
```

`op` is one of `>=`, `<=`, `>`, `<`, the same operators `kpis._cmp` accepts.

## Prompt template: `configs/prompts/<id>.yaml`

```yaml
id: categorize-terse
task: categorize
system: "You are a precise classifier."
user: "Labels: {labels}\nText: {text}\nAnswer with one label."
```

The run meta stores `prompt_id` and `prompt_sha` (sha256 of the system and user strings). Runs that use the record's own `messages` store `prompt_sha: null`.

## Matrix cell key

A cell is comparable with another only when these all match: `model_id`, `dataset_id`, `split`, `library_id`, `row_limit`, `dataset_sha256` and `prompt_sha`. The matrix shows the newest comparable run for each (model, dataset).

## Run meta additions

These are written into `meta.json` through `create_run(extra_meta=...)`: `prompt_id`, `prompt_sha`, `config_sha` (sha256 of generation, system prompt, judge model and decision adapter), `decision_adapter_mode`, `model_revision`, `vllm_image`, `git_commit`, `energy_j`, `j_per_1k_tokens`, `peak_mem_gb` and `load_s`. A missing value is `null`.

## Sweep request

`POST /api/sweeps` body: `{models[], datasets[], split, limit, generation?, prompt_id?, library_id?, judge_model?, skip_existing}`. Optional `cells: [{model_id, dataset_id}]` replaces the models × datasets product. Compare's "Run missing" uses it. The job result is `{cells:[{model_id, dataset_id, status: done|skipped|failed|unsupported, run_id?, error?}], swaps:[{model_id, load_s}]}`. Pipeline progress phases are `starting`, `scoring` and `judging`.

## Lab files

| Path | Written by | Content |
|---|---|---|
| `~/dgx-lab/jobs/<id>.json` | `jobs.py` | Job state, progress, log tail |
| `~/dgx-lab/serving.json` | `model_server.py` | Current model, image, started_at, `load_s` |
| `~/dgx-lab/audit.jsonl` | `audit.py` | One line per `model.create\|update\|delete\|download\|settings`, `serve`, `serve.stop`, `dataset.delete`, `arena.play` |
| `~/dgx-lab/models/<dir>/.dgx-lab-download.json` | `model_server.download_model` | repo, revision, files, bytes, finished_at |

## Model settings, run details, playground, arena rules (contract for the settings/details work)

### Model defaults (`defaults:` block in `configs/models/<id>.yaml`)

```yaml
defaults:
  system_prompt: ""          # the model's base prompt, sent as the system message
  prompt_id: null            # default prompt template (configs/prompts/<id>.yaml) or null
  generation:                # any subset; missing = the server/endpoint default
    temperature: 0
    max_tokens: 128
    top_p: 1
    frequency_penalty: 0
    presence_penalty: 0
    thinking: false          # reasoning models only
    concurrency: 1           # requests in flight during a score; not sent to the model
```

- `GET /api/models` cards carry `defaults` (always an object; empty fields when unset).
- `PUT /api/models/{id}/settings` body `{system_prompt?, prompt_id?, generation?}` replaces the block and audits it. Chat models (`vllm`, `ollama`, `openai`) take settings.
- **Resolution:** an explicit value on a run or batch request wins; otherwise the model's default; otherwise the built-in default (`temperature 0`, `max_tokens` 1024 for thinking reasoning models else 128, `concurrency 1`). Blank in the UI means "inherit".
- Run meta and `config_sha` use the **effective** values, so the same effective settings give the same `config_sha` however they were chosen.
- `concurrency` is part of `config_sha`. Latency per request under concurrency includes queueing at the server; `rows_per_s` is the throughput number.

### Run details: `GET /api/runs/{id}/details`

Built from the stored run plus fields newly stored at score time (older runs return `null` for those).

```jsonc
{
  "run_id": "...",
  "settings": {
    "model": {"id","name","engine","reasoning","params_b","served_name","revision","image"},
    "generation": {"temperature","max_tokens","top_p","thinking","concurrency", ...},   // effective
    "system_prompt": "...",                    // effective base prompt, "" if none
    "prompt": {"id","task","system","user"} | null,   // template used, if any
    "request_example": {"messages":[{"role","content"}], "params":{...}} | null,   // exactly what row 0 sent (no secrets)
    "scorer": {"id","name","description","primary","definitions":{metric: text}},
    "dataset": {"id","task","split","rows","sha256"}
  },
  "timing": {
    "started_at","finished_at",
    "wall_s",                  // scoring wall time
    "model_time_s",            // sum of per-request latencies
    "overhead_s",              // wall_s - model_time_s / concurrency, floor 0: time not spent waiting on the model
    "rows","rows_per_s","concurrency",
    "parallelism",             // model_time_s / wall_s; ~1.0 means requests ran one at a time
    "load_s",                  // last serve swap load time when this model was just served, else null
    "latency_ms": {"mean","p50","p95","p99","max"},
    "tokens": {"prompt_total","completion_total","prompt_mean","completion_mean","tokens_per_second_wall"},
    "ms_per_completion_token": number | null,   // least-squares slope of latency vs completion tokens
    "ms_per_100_prompt_tokens": number | null,
    "series": [[row_index, latency_ms], ...],   // <= 300 points, evenly sampled
    "by_prompt_tokens": [{"lo","hi","n","mean_ms"}],
    "by_completion_tokens": [{"lo","hi","n","mean_ms"}],
    "slowest": [{"id","latency_ms","prompt_tokens","completion_tokens","ok","prompt"}],   // top 10
    "diagnosis": [{"level":"info"|"warn","text":"..."}]   // plain-language findings, see rules below
  },
  "energy": {"energy_j","mean_power_w","peak_mem_gb","j_per_1k_tokens",
             "power_timeline": [[t_s, watts, mem_gb|null], ...] | null},   // <= 200 points
  "quality": {
    "summary": "719 of 1000 correct (71.9%, 95% CI 69.1 to 74.5)",
    "primary": {"name","value","ci":[lo,hi] | null},
    "gates": [{"name","ok","actual","threshold","comparator","description"}],
    "lift": {"over_floor": number|null, "gap_to_ceiling": number|null},
    "confusions": [{"gold","pred","n"}],              // top 10 off-diagonal pairs, label tasks
    "by_class": [{"label","support","precision","recall","f1"}],   // weakest first
    "miss_reasons": [{"name","n"}],
    "worst_cases": [{"id","prompt","reference","prediction","reason"}]   // up to 10 misses, hardest first
  }
}
```

**Diagnosis rules** (each is one `diagnosis` line; thresholds are starting points):
- `parallelism < 1.3` and `concurrency == 1`: warn, "Requests ran one at a time. The server was idle between them (GPU averaged X W). Set concurrency 8 or more to score faster."
- mean completion tokens <= 4 and mean latency mostly flat: info, "Each request is short (N output tokens). Time is per-request overhead, not generation."
- `ms_per_completion_token` present and mean completion tokens > 32: info, "Generation dominates: about X ms per output token (Y tokens/s)."
- `thinking` true on a reasoning model: warn, "Thinking is on. Outputs average N tokens, M times a no-thinking run."
- p95 / p50 > 2: warn, "Latency is uneven (p95 is X times p50). The slowest rows have long prompts / long outputs / are all the same size" (pick what the data shows).
- `ms_per_100_prompt_tokens` large relative to mean latency: info "Long prompts add X ms per 100 tokens."
- Energy missing: no line.

**New fields stored at score time** (in `cases.json` and `profile.json`; additive):
- per case: `raw_prediction` (only when it differs from `prediction`, e.g. thinking stripped).
- `profile.json`: `request_example`, `power_timeline`, `concurrency`, `scoring_wall_s`, `rows_per_s`.
- Settings summary on every run meta: `settings_label`, e.g. `"thinking off · temp 0 · 128 tokens · concurrency 8"`.

### Playground: `POST /api/playground`

Try one row (or free text) on any ready chat model (the served vLLM model, a pulled Ollama model, or a reachable endpoint) with any settings. Never writes a run.

```jsonc
// body
{"model_id","dataset_id"?,"split"?:"gold","index"?:0,
 "user"?: "free text instead of a dataset row",
 "system_prompt"?, "prompt_id"?, "generation"?: {...}}      // overrides; blank = the model's defaults
// result
{"messages":[...], "params":{...}, "raw":"...", "prediction":"...", "reference":"..."|null,
 "scored": {"ok":bool,"f1":number,...}|null,
 "latency_ms", "prompt_tokens", "completion_tokens", "tokens_per_second",
 "effective": {"system_prompt","prompt_id","generation"}}
```
Errors: 400 for a model that is not ready (with the same wording as Quick run), 409 while a score or serve swap is running.

### Matrix variants by settings

`kpi_matrix` variants for one (model, dataset) now differ by `prompt_sha` **or** `config_sha`. Each variant carries `settings_label`. The cell shows the newest; `variants` lists the others, so changing thinking or a system prompt shows up as separate entries instead of silently replacing the cell.

### Arena rules (editable)

- `GET /api/arenas/rules` → `{"game":"snake","rules": "...", "default": "...", "edited": bool, "sha": "..."}`
- `PUT /api/arenas/rules` body `{"rules": "..."}` (non-empty, <= 4000 chars); `DELETE /api/arenas/rules` restores the default.
- Rules live in `~/dgx-lab/arena/rules.json`. Matches log `rules_sha`, so the leaderboard separates rule variants.

### Arena endpoints (as built)

- Rules: `GET/PUT/DELETE /api/arenas/rules` (`?model_id=` on GET shows that model's view); stored in `<lab>/arena/rules.json`; one edited text replaces both board views and the move-format line is always appended. Edited rules never reach Laya fitting.
- Model play settings: `GET/PUT /api/arenas/models/{id}/play` (thinking, temperature, max tokens, board view; `null` clears a value; scripted players get 400).
- Matches: `POST /api/arenas/match` (optional `seed`), `POST /api/arenas/series` `{model_id, count 1..20, seed?}` streaming `match_start`, `step`, `match_done`, `series_done` (match i uses seed+i), `GET /api/arenas/matches?limit=&model_id=`, `GET /api/arenas/matches/{id}` (replay trace).
- A match the user stops is returned with `logged: false` and is not saved or ranked. Every saved match records `rules_sha`, `rules_edited`, `settings` and `settings_label`.
- Leaderboard rows are grouped by (model, rules variant) and add matches, mean and best score, survival, decision latency and invalid-move rate.

## Training (frozen contract)

Code lives in `src/dgx_lab/training/`. Runs are folders under `<lab>/training/<id>/` (`id` has the run-id shape `20261005T144352Z-1a2b3c4d`).

### Config (`training.config.validate_config`)

```json
{
  "name": "laya-bitext-v3",            // result model id; must differ from base_model
  "base_model": "laya",
  "dataset_id": "bitext-category",
  "trainer": "laya",                    // derived from the base card's engine: laya -> "laya", vllm/jev -> "lora" ("stub" for tests)
  "method": "full",                     // "full" (Laya, or chat models up to 1B) | "lora"
  "data":  {"limit": null, "val_fraction": 0.05, "seed": 1},
  "hyper": {"epochs": 2, "micro_batch": 8, "grad_accum": 8, "lr_encoder": 2.5e-5, "lr_head": 1e-4,   // LoRA/full chat: "lr"
            "warmup_ratio": 0.0, "scheduler": "cosine", "weight_decay": 0.01, "grad_clip": 1.0,
            "max_len": 512, "precision": "bf16", "grad_checkpointing": true,
            "eval_every": 0, "early_stop_patience": 0, "save": "last"},
  "laya": {"noise_start": 0.4, "noise_end": 0.1, "group_size": 4, "calib_rows": 400},              // Laya only
  "lora": {"rank": 16, "alpha": 32, "dropout": 0.05, "targets": "all-linear", "merge": true}       // LoRA only
}
```

`DEFAULTS`, `DATA_DEFAULTS`, `LIMITS`, `PRESETS`, `TRAINER_TASKS` in `config.py` are the source of truth for defaults, ranges, presets and which tasks each trainer can learn. The Laya defaults reproduce `scripts/fit-laya`. `eval_every` is in optimizer steps; 0 means once per epoch. `validate_config` raises `ValueError` with a message to show to people.

### Run folder

| File | Written by | Shape |
|---|---|---|
| `config.json` | `store.create` | `{"config": <above>, "provenance": {config_sha, dataset_sha256{train,test,gold}, base_revision, git_commit, packages{}}}` |
| `status.json` | worker (`store.update_status`) | `{id, state, phase, step, total_steps, epoch, created_at, started_at, finished_at, error, pid, best{step,epoch,val_loss,val_score}\|null, result_model_id, job_id}` |
| `metrics.jsonl` | `ctx.log_step` / `ctx.log_eval` | step: `{kind:"step", t, step, epoch, loss, lr, grad_norm?, tokens_per_s?, rows_per_s?, gpu_w?, mem_gb?}`; eval: `{kind:"eval", t, step, epoch, val_loss?, val_score?, metric}` |
| `train.log` | runner (worker stdout) | text |
| `result.json` | worker | `{seconds, best, metric, checkpoints[{name,step,best,size_mb,val_loss?}], model_id, model_dir, adapter_dir, notes[], energy_j, peak_mem_gb, stopped}` |
| `checkpoints/<name>/` | trainer | weights; layout is the trainer's business |

`state`: `queued | running | succeeded | failed | cancelled | interrupted` (a dead worker reads back as `interrupted`). `phase`: `preparing | training | evaluating | saving | merging | registering | done`.

Finished weights go to `<lab>/models/<name>/` (Laya, or LoRA merged) and the adapter to `<lab>/adapters/<name>/`. `register.register` then writes a model card with `trained_from: {base_model, run_id, dataset_id, dataset_sha256, method}`. `GET /api/models` returns `trained_from` on every card (null for others).

### Trainer contract (`training/context.py`)

`trainers/<laya|lora|stub>.py` exposes `train(ctx) -> {"stopped", "model_dir", "adapter_dir", "metric", "notes"}`. It reports only through `ctx` (`phase`, `set_total`, `log_step`, `log_eval`, `add_checkpoint`, `hardware`), checks `ctx.should_stop()` between steps and saves a checkpoint before returning `stopped: true`, and resumes from `ctx.resume`. The worker (`python -m dgx_lab.training.worker <run_dir> [--resume]`) owns all status changes.

### GPU exclusivity

Training holds jobs resource `gpu` (job kind `train`). While a run is `queued` or `running`: `model_server.serving_busy()` returns a reason (so scoring and the playground refuse), and `start_model_server` / swaps refuse. Starting a run refuses (409) while a model is served unless `stop_server` is true, and while a score is running.

### API (`api/routes_training.py`, prefix `/api`)

| Route | Body / query | Returns |
|---|---|---|
| `GET /training/options` | | `{models[{id,name,engine,trainer,methods[],params_b,installed,blocker}], datasets[{id,name,task,train_rows,trainers[]}], presets[{id,name,description}], defaults{laya,lora}, limits{}, packages{peft,accelerate,laya}, gpu{serving,scoring,training}}` |
| `POST /training/preflight` | config (+ optional `preset`) | `{ok, blockers[str], warnings[{level:"info"\|"warn"\|"block", text}], config(normalized), data{train_rows,val_rows,labels{},imbalance,duplicate_share,leak{test,gold},length{p50,p95,max}}, estimate{effective_batch,steps_per_epoch,total_steps,memory_gb,fits,time_s,overhead_s,time_basis:"measured"\|"heuristic"}}`; `overhead_s` is the part of `time_s` that does not grow with the rows (loading, checks, finishing) |
| `POST /training/runs` | `{config, stop_server?}` | `{run: summary, job}` (400 validation, 404 unknown model or dataset, 409 busy) |
| `GET /training/runs` | | `[summary]`, newest first |
| `GET /training/runs/{id}` | | `{summary, config, provenance, status, result\|null, repro_command, settings_label}` |
| `GET /training/runs/{id}/metrics` | | `{steps[], evals[]}` (steps thinned to 600 points) |
| `POST /training/runs/{id}/cancel` / `resume` | `{stop_server?}` for resume | `{run, job}` |
| `POST /training/runs/{id}/rerun` | | `{run, job}` with the same config under `name` + a numeric suffix |
| `POST /training/runs/{id}/evaluate` | `{split:"test"\|"gold", rows?}` | `{job}` (a Batch of base and tuned on that dataset split) |
| `GET /training/runs/{id}/verdict` | `?split=` | `{ready, base, tuned, metric, delta, significant, p_value, text}` once both runs exist |
| `GET /training/runs/{id}/classes` | `?split=test\|gold&rows=` | see "Per-class report" below |
| `DELETE /training/runs/{id}` | `?preview=true` lists paths; `?with_model=true` also removes the model this run registered | `{deleted, paths, model: {id, name, paths[], blocker\|null}\|null}`; `model` is set only when the card's `trained_from.run_id` is this run, and its paths (card, `models/<name>`, the adapter from `result.json`) are in `paths` only with `with_model`. `with_model` is refused (409) while `blocker` is set (the model is served or being scored) |

`summary` is `store.summary`: `{id, name, base_model, dataset_id, method, trainer, state, phase, step, total_steps, epoch, created_at, finished_at, seconds, best, result_model_id, error}`.

CLI: `dgxlab train list`, `dgxlab train show <id>`, `dgxlab train start --config file.json [--stop-server]`, `dgxlab train resume <id>`.

### Per-class report (`training/classes.py`)

`GET /training/runs/{id}/classes` reads `cases.json` of the base and tuned scored runs the verdict picks (`gold_label` and `pred_label` per row; rows without a gold label are skipped, an empty `pred_label` counts as wrong).

```json
{"ready": true, "labels": true, "split": "test",
 "tuned": {"run_id": "...", "model_id": "...", "n": 1000, "accuracy": 0.94, "macro_f1": 0.86,
           "labels": [{"label": "contact", "support": 40, "precision": 0.6, "recall": 0.45, "f1": 0.51}]},  // worst F1 first
 "base":  {...same shape...},
 "confused": [{"true": "contact", "predicted": "feedback", "count": 18}],   // tuned model, top 10, most frequent first
 "worst_first": ["contact", "..."]}                                         // every label by tuned F1, then base-only labels
```

Not ready: `{"ready": false, "labels": bool, "reason"}`; `labels` is false when the dataset task is not categorize or route (nothing to show).

### Test hooks

`DGX_LAB_TRAINER_STUB=1` allows `"trainer": "stub"`: a fake loss curve in about a second, no weights, no model card. `"stub": {"delay_s": 0.0, "overfit": true}` tunes it. `DGX_LAB_TRAIN_PYTHON` overrides the worker interpreter.

## Training, round 2 (frozen contract)

Everything here is additive. A round-1 config validates unchanged and behaves the same.

### New config fields (`training.config`)

```json
{
  "mode": "train",                           // "train" | "lr_find" (a short learning-rate range test; saves nothing)
  "data": {
    "limit": null, "val_fraction": 0.05, "seed": 1,
    "val_split": "random",                   // random | stratified (each label's share held back; categorize and route only, others split at random).
                                             // Left out of the normalised config while "random", so older configs and their config_sha are unchanged.
    "fixed_val": false,                      // true: limit caps the training rows only and validation stays whole (learning curves set it); stored only when true
    "recipe": {                              // every key optional; the defaults below keep every row as it is
      "drop_empty": false, "min_chars": 0, "tidy_whitespace": false,
      "duplicates": "keep",                  // keep | one (keep one copy) | cap (keep at most max_copies)
      "max_copies": 2,
      "near_duplicates": "keep",             // keep | one (one row per group; groups ignore case, spacing, digits, {{placeholders}})
      "conflicts": "keep",                   // keep | drop (all rows of a prompt with different labels) | majority (keep the most common label)
      "overlap": "keep",                     // keep | drop_from_train (prompt also appears in test or gold)
      "balance": "none",                     // none | cap (cap each class at balance_ratio x the smallest) | oversample (raise small classes toward the median, up to balance_ratio x)
      "balance_ratio": 3.0,
      "too_long": "truncate"                 // truncate | drop (rows over about max_len tokens, estimated as characters / 4)
    },
    "extra_datasets": [{"dataset_id": "...", "limit": null, "weight": 1.0}]   // up to 5, same task, train splits only
  },
  "hyper": {
    "optimizer": "adamw", "adam_beta2": 0.999,           // adamw | adafactor
    "stop_metric": "val_loss", "min_delta": 0.0,         // val_loss | val_score; an improvement smaller than min_delta does not count
    "label_smoothing": 0.0, "class_weights": "none",     // Laya only. none | balanced
    "freeze_layers": 0,                                  // Laya only. Freeze the first N encoder layers (a large N = head only)
    "scheduler": "cosine"                                // cosine | linear | constant | lr_range (lr_find only)
  },
  "lora": {"targets": "all-linear", "rslora": false},    // targets: all-linear | attention | mlp | [layer names]
  "after": {"evaluate": null, "keep_checkpoints": "all"},// evaluate: null | "test" | "gold" -> score tuned vs base when the run succeeds; keep_checkpoints: all | best
  "lr_find": {"lr_find_steps": 100, "lr_find_min": 1e-7, "lr_find_max": 1e-2}   // only when mode is lr_find
}
```

`LAYA_ONLY` settings sent for a chat model are a validation error. Starting from a tuned model needs no new field: `base_model` may be any model card, including one with `trained_from`; the new run's card records the chain.

### Recipe order (`training/recipe.py`)
Applied to the training rows and, except oversampling and the class cap, to validation rows: tidy whitespace, drop empty/short rows, drop rows over length (if `too_long: drop`), resolve conflicting labels, exact duplicates, near-duplicates, drop rows whose prompt is in test/gold (if `overlap: drop_from_train`), then class balance (training rows only). Extra datasets are cleaned the same way and mixed in (each capped at `limit`, repeated or thinned to `weight` times its size). The validation split is carved by prompt **after** cleaning. Validation rows are never oversampled.

### Data report (`<run>/data_report.json`, also returned by preflight as `data_report`)

```json
{"rows_in": {"train": 11872, "extra": 0}, "rows_out": {"train": 11000, "val": 590},
 "sampling": {"mode": "proportional", "requested": null, "selected": 11000, "classes": {"A": 5600, "B": 5400}},
 "steps": [{"fix": "duplicates", "setting": "one", "removed": 721, "added": 0, "examples": [{"prompt": "...", "label": "..."}]}],
 "classes_before": {"A": 10}, "classes_after": {"A": 8}}
```

### Issues (`POST /api/training/data/issues`, body = a config like preflight)

Returns `{"issues": [{"id": "duplicates", "title": "...", "severity": "info|warn", "count": 721, "share": 0.06, "examples": [{"prompt": "...", "label": "..."}], "recommended": "one", "fixes": [{"setting": {"duplicates": "one"}, "label": "Keep one copy", "removes": 721, "adds": 0, "rows_after": 11151}]}], "recommended_recipe": {...}, "rows": {"train": 11872, "val": 594}}`. Issue ids: `duplicates`, `near_duplicates`, `conflicts`, `overlap`, `balance`, `too_long`, `empty`, `validation_small`, `val_classes`. `validation_small`'s fix sets `data.val_fraction` instead of a recipe key (`"setting": {"val_fraction": 0.1}` under key `"data"`: fixes carry `"target": "recipe"|"data"`). `val_classes` (categorize and route): labels with training rows but none in a random validation split; `count` is their training rows, and its fix is `{"target": "data", "setting": {"val_split": "stratified"}}` with removes/adds/rows_after measured against the random split. It is judged on the random split, so it stays listed after `val_split` is stratified.

`POST /api/training/data/preview` takes `{config}` (with the recipe to try) and returns the data report for it without starting anything. `POST /api/training/preflight` additionally returns `issues` (same shape), `data_report` and `baselines`, and its `data` facts are computed after the recipe. `baselines` (`training/baselines.py`) is `{"majority": 0.236, "naive_bayes": 0.98, "n_train": 11278, "n_val": 594}` for categorize and route, `null` otherwise: accuracies on the run's validation rows of always guessing the most common training label and of a bag-of-words multinomial naive Bayes (add-one smoothing; words in every training prompt and words unseen in training are ignored) learned from the first 20,000 (seed-shuffled) training rows.

### Experiments

`<lab>/training/experiments/<id>.json`: `{id, name, created_at, state: "queued|running|succeeded|failed|cancelled|interrupted", base_config, variants: [{label, overrides}], run_ids: [], current: <run id>|null, job_id}`; `overrides` is a partial config deep-merged onto `base_config` (for example `{"hyper": {"lr_head": 5e-5}}`); each run's `provenance.experiment = {id, label}` and its summary carries `experiment_id` and `variant`. At most 12 variants, run one after another under one job (kind `train-experiment`, resource `gpu`).

A learning curve also stores `learning_curve: {fractions, total_rows}`, and each variant carries `fraction` and `rows`. `total_rows` is the training rows of the base config after the recipe (and its own `data.limit`, if any): the same count as preflight's `data.train_rows`, counted at create time. A variant's `data.limit` is `round(fraction * total_rows)`; the 1.0 variant keeps the base config's limit (normally `null`). Every variant sets `data.fixed_val: true` (one validation set for all sizes) and `after.evaluate: "test"`. Labels read `10% (96 rows)`. A preset in the base config is applied at create time and `base_config` is stored resolved. Fractions: 2 to 6 different numbers in (0, 1], sorted; `{}` means `[0.1, 0.25, 0.5, 1.0]`. A slice under the `limit` minimum (20 rows) rejects the request.

| Route | Body | Returns |
|---|---|---|
| `POST /training/experiments` | `{name, config, variants[]}` or `{name, config, grid: {"hyper.lr_head": [..], "lora.rank": [..]}}` or `{name, config, seeds: [1,2,3]}` or `{name, config, learning_curve: {fractions: [0.1, 0.25, 0.5, 1.0]}}` (exactly one) | `{experiment, job}`; a grid expands to the cross product and labels each variant (`lr_head=5e-05, rank=8`) |
| `GET /training/experiments` / `{id}` | | experiment(s) with each run's summary under `runs` |
| `GET /training/experiments/{id}/curve` | | learning curve only (400 for another kind): `{points: [{fraction, rows, run_id, val_loss, val_score, test_score\|null, seconds}], score: "test"\|"validation", trend: "rising"\|"flattening"\|null, verdict}`; points are the succeeded runs sorted by rows, scores are best validation and the tuned model's newest Test score. `score` is `test` when every point has one. `verdict` ("Going from X to Y rows added +Z points; the curve is flattening / still rising") reads the last two steps: flattening when the last step added under 1 point (scores x 100), or, with 3 or more points, its gain per row is under half that of the step before |
| `POST /training/experiments/{id}/cancel` | | experiment; the current run checkpoints, the rest become `cancelled` |
| `GET /training/presets` | | `[{id, name, description, created_at}]` |
| `POST /training/presets` | `{name, description?, config}` (only `hyper`, `laya`, `lora`, `data.recipe`, `data.extra_datasets`, `after` are kept) | the preset |
| `GET /training/presets/{id}` / `DELETE` | | the preset (`{id, name, description, settings}`) / `{deleted}` |
| `GET /training/compare?ids=a,b,c` | 2 to 6 run ids | `{runs: [{id, name, summary, settings_label, best, seconds, energy_j, peak_mem_gb, test: {value, metric, run_id}|null}], diff: [{path, label, values: {runId: value}}], curves: {runId: {steps: [...], evals: [...]}}}`; `diff` lists only settings that differ |
| `POST /training/runs/{id}/clean` | `{preview?: bool}` | `{freed_mb, removed: [names]}` keeps `best` and the final weights, removes other checkpoints; `preview` only measures |
| `POST /training/lr-find` | a config (mode forced to `lr_find`) | `{run, job}` |

Run detail additions: `GET /training/runs/{id}` also returns `data_report` (or null), `disk_mb`, and for an `lr_find` run `lr_find: {curve: [[lr, smoothed_loss], ...], suggested_lr}` from `result.json`. `result.json` gains `lr_find` and `after: {evaluate_job_id|null}`. Auto-evaluate: when `after.evaluate` is set and the run succeeds, the runner starts the existing Batch of [base, tuned] on that split (skip existing runs on) after the GPU is released.

CLI: `dgxlab train experiment --config f.json` (the API body as is, or a config plus `variants`, `grid`, `seeds` or `learning_curve`), `dgxlab train compare <id> <id> ...`, `dgxlab train clean <id>`.

## Vision-to-decision compound experiments

The UI/API selects a local image folder or Hugging Face dataset, a vision model and JSON-state prompt (optionally a `state_schema` JSON Schema that constrains the answer; otherwise any JSON object), then downstream tasks and models. A per-split row limit takes a seeded sample that keeps every label (one row each, the rest in proportion), so a source grouped by class never yields a one-label split. Hugging Face splits are downloaded once into the HF cache and images load only when sent; images over about 1M pixels are downscaled so their patches fit the 8192-token context. Vision requests run 8 at a time. Local folders can include `manifest.csv` or `manifest.jsonl` with image paths, optional labels, and split names. Without labels, successful rows are prediction-only and do not contribute KPI scores. Local data paths must resolve under the configured lab data root; Hugging Face credentials are read from `HF_TOKEN`.

| Route | Purpose |
|---|---|
| `POST /api/vision/smoke` | Start a one-image multimodal compatibility smoke for a downloaded vision model |
| `GET /api/vision/smoke/{model_id}` | Read the smoke gate result: `not_run`, `passed`, `failed`, or `stale` (passed, but the model revision or vLLM image changed since) |
| `POST /api/vision/experiments` | Validate and start a compound experiment; response includes the parent job/experiment ID |
| `GET /api/vision/experiments` | List experiment summaries |
| `GET /api/vision/experiments/{id}` | Read stage progress, generated datasets, and linked child runs |
| `POST /api/vision/experiments/{id}/cancel` | Request cancellation of the parent job |

Each experiment writes `vision-experiments/<id>/experiment.json`, `train.jsonl`, `test.jsonl`, `gold.jsonl`, and `manifest.json` under the lab root. Records include image reference and SHA-256 (of the source file), parsed state and text form, optional reference label, and row status (`succeeded`, `parse_failed`, `failed`). The manifest captures source/split hashes, vision model revision, prompt hash, schema hash (null without a schema), generation settings, row status counts and label counts per split. `experiment.json` carries `warnings`, such as unusable images or a one-label evaluation split. Rows without a reference get prediction-only answers with the model's saved settings. Generated text datasets are registered through their `card.json`; labeled records flow through the existing pipeline and scorer, while unlabeled records use prediction-only inference. The parent record links every generated dataset ID and downstream run ID. Only Qwen2.5-VL cards with a successful smoke on this host's platform (`linux/arm64` or `linux/amd64`) for the same model revision and digest-pinned project vLLM image can start a compound job.

## Eval suites (frozen contract)

Shown in the UI as **Benchmarks**. An eval suite scores several models on one kind of eval. Kinds live in `eval_suites.KINDS`:

| Kind | Task | Default library | Judge | Starter set |
|---|---|---|---|---|
| `classify` | `categorize`, `route` | the dataset's own | no | `support-intent` |
| `extract` | `extract`, `summarize` | the dataset's own | no | `squad-v2` |
| `instruct` | `instruct` | the dataset's own | no | `instruct-checks` |
| `probability` | `probability` | the dataset's own | no | `support-csat` |
| `tools` | `toolcall` | `tool-call` | no | `tool-calls-v2` |
| `rag` | `rag` | `rag` | yes (`judge_mode: rag`) | `rag-sample` |
| `generation` | `generate` | `gen-rubric` | yes (`judge_mode: criteria`) | `writing-tasks` |
| `expertise` | `expert` | `expert-mcq` (opt-in `expert-judge`) | only with `expert-judge` | `expert-sample` |

| Route | Purpose |
|---|---|
| `GET /api/evals/kinds` | The registry above, plus each kind's metric definitions |
| `POST /api/evals/suites/plan` | Validate a request; returns `{config, warnings, needs_judge, estimate{cells, model_swaps, candidate_calls, judge_rows}}`. Starts nothing |
| `POST /api/evals/suites` | Start one `eval-suite` job on the `pipeline` resource; the suite id is the job id |
| `GET /api/evals/suites` | Summaries (no slice tables) |
| `GET /api/evals/suites/{id}` | Full record |
| `POST /api/evals/suites/{id}/cancel` | Cancel the job |
| `POST /api/runs/{run_id}/rejudge` `{judge_model}` | Serve the judge and rerun one saved run's judge pass, as a `rejudge` job. Predictions are not regenerated |

Request body: `{name?, kind, dataset_ids[], models[], judge_model?, eval_split: test|gold, limit?, library_id?}`. Candidates and the judge must be installed chat models (`vllm`, `ollama` or `openai`): a vLLM model downloaded, an Ollama model pulled, an endpoint reachable. Each cell's task comes from its dataset. `judge_model` is required when any dataset's library has a `judge_mode`, and is dropped otherwise.

Order of work (`serving_order`): Ollama and endpoint candidates first, with no swap; then each vLLM candidate is served once (the one already serving goes first) and runs every dataset. `estimate.model_swaps` counts vLLM swaps only, and the judge is swapped in only when it is a vLLM model. Judged libraries save the run with `defer_judge=True`, which gives status `awaiting_judge`, `metrics.primary_value: null`, `metrics.pending_judge: true` and `kpi: {ok: null, pending: true}`. After the last candidate, the job serves the judge once and calls `pipeline.rejudge_run` for each waiting run. That re-aggregates the metrics, applies the KPI gates and records judge provenance in `meta.json` (`judge_model`, `judge_rubric`, `judge_rubric_sha`, `judge_rubrics{id: sha}`, `judged_at`, and a recomputed `config_sha`). A cell whose judge pass fails stays `awaiting_judge`, and reading the suite later picks up a re-judge of its run.

`<lab>/eval-suites/<id>/suite.json`: `{id, name, kind, status: running|succeeded|failed|cancelled|interrupted, created_at, finished_at, config, warnings[], estimate, progress{phase: generating|judging|complete, done, total, model_id?, dataset_id?, serving?}, runs[], error?}`. Each `runs[]` cell is `{model_id, dataset_id, task, status: queued|running|awaiting_judge|judging|passed|failed_kpi|failed|cancelled, run_id, primary, primary_value, metrics{headline metric: value}, by_slice[], criteria{}, kpi_ok, error}`.

Sweeps refuse datasets whose library has a `judge_mode`. Those go through a suite, so that no candidate grades itself by accident.

### Judge rubrics (`configs/judges/<id>.yaml`)

`{id, kind: score|json, description, prompt}`. `prompt` is a `str.format` template. `kind: score` replies `{"score": 1-5, "reason"}`, mapped to 0..1 as (score-1)/4. `kind: json` replies with the object named in the prompt. The original `summarize`, `extract` and `generic` rubrics moved here unchanged, and their SHA-256 values are pinned by a test. A library opts into a judge pass with `judge_mode: score|rag|criteria`. A `score` library may also set `judge_rubric`, and a `criteria` library may set `criteria[]` and `pairwise: true`.

### Row shapes

- `toolcall`: `tools: [OpenAI function schemas]`, plus `reference` as a JSON list of `{name, arguments}`. `[]` means the model should call nothing, and a single object is still accepted. `fields.category`: `simple|multiple|parallel|irrelevance`. A card with `serve.tool_parser` (for example `hermes`) gets `tool_calling: native`, and vLLM then starts with `--enable-auto-tool-choice --tool-call-parser=<p>`. Rows go out with `tools`/`tool_choice: auto`, and `message.tool_calls` is read back. Otherwise the tools are described in the system prompt and the model replies with a JSON list.
- `rag`: `fields.question`, plus `fields.contexts[]` (or one `fields.context`). The prompt already numbers the contexts. `reference` is the ground-truth answer.
- `generate`: an open prompt and a reference response. The row may add `checks[]` (instruction checks) and `fields.criteria[]`.
- `expert`: multiple choice with `fields.choices[]` and `reference` = the letter, or a short answer with `reference` = the answer. `fields.domain` is the slice.

Case fields added by the new scorers: `calls_expected`, `calls_made`, `arg_accuracy`, `missing_required`, `abstain_expected`, `tool_mode`, `slice`. RAG adds `faithfulness`, `answer_relevancy`, `context_precision`, `context_recall`, `answer_correctness`, `claims[{text, supported, context}]` and `contexts_useful[]`. Generation adds `criteria_scores{}`, `criteria_reasons{}`, `rubric_score`, `pairwise` and `pairwise_verdicts[]`. A library with `slice_by: <field>` adds `metrics.by_slice[{name, n, primary, value}]`.
