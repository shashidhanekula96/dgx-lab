# Concepts

This page defines the terms used across the lab, explains how a run is made, and shows where files live.

## Terms

| Term | Meaning |
|---|---|
| **Model** | A card in `configs/models/`: a vLLM model, an Ollama model, an OpenAI-compatible endpoint, or a decision model |
| **Dataset** | A card in `configs/datasets/` with `train`, `test` and `gold` files |
| **Task** | What a dataset asks for: `categorize`, `route`, `extract`, `summarize`, `probability`, `instruct`, `toolcall`, `rag`, `generate`, `expert`, `decide`. The task decides the scorer. |
| **Example** | One row in a dataset: a prompt and a known answer (the **reference**) |
| **Prediction** | What the model answered for an example |
| **Scorer** | The rules that compare a prediction with the reference. In config files it is called a *library*. |
| **Target** | A minimum or maximum a metric must meet. In config files it is called a *gate*. |
| **Run** | One model scored on one dataset split. Saved with everything needed to reproduce it, and never changed afterwards. |
| **Benchmark** | Several models × several datasets of one task kind, run together and ranked |
| **Batch** | Several Quick runs started together |
| **Judge** | A model that grades other models' answers against a rubric |
| **Mode** | How a run gets predictions: **Model** (call the model), **Perfect answers** (copy the reference, the ceiling) or **Simple baseline** (a cheap rule, the floor). On the CLI these are runners: `endpoint`, `decision`, `oracle`, `baseline`. |

## How a run is made

```mermaid
flowchart LR
  A[Model, dataset, split, prompt] --> B[Check data] --> C[Get predictions] --> D[Score each row]
  D --> E[Average into metrics] --> F[Check targets] --> G[Save the run]
```

1. **Check data.** The dataset must pass its quality checks ([Datasets](guides/datasets.md#quality-checks)).
2. **Get predictions.** Each prompt is sent to the model. Chat calls go to `/v1/chat/completions` on vLLM, Ollama or the endpoint.
3. **Score each row.** The task's scorer compares each prediction with its reference.
4. **Average.** The row scores become metrics, with a bootstrap confidence interval.
5. **Check targets.** If every target passes, the status is `passed`. Otherwise it is `failed_kpi`.
6. **Save.** The config, prompt, dataset hash, settings, every prediction and every score are saved. GPU power, memory and energy are recorded too, when available.

## Where files live

| Path | Contents |
|---|---|
| `configs/` (in the repo) | Everything you configure: `models/`, `datasets/`, `prompts/`, `libraries/` (scorers), `judges/`, `kpis/` (targets), `requirements/` |
| `~/dgx-lab/` (`DGX_LAB_ROOT`) | Everything the lab produces |
| `~/dgx-lab/models/`, `adapters/` | Downloaded and trained weights |
| `~/dgx-lab/datasets/<id>/` | `train.jsonl`, `test.jsonl`, `gold.jsonl`, `manifest.json` |
| `~/dgx-lab/records/runs/<run_id>/` | One run: `config.yaml`, `meta.json` (status), `metrics.json`, `cases.json` (every row) |
| `~/dgx-lab/training/` | Training runs |
| `~/dgx-lab/logs/` | Server logs and Arena matches |
| `~/dgx-lab/audit.jsonl` | An append-only record of catalog and serving changes |

Every number in `metrics.json` can be recomputed from `cases.json`.

## Local-only by design

- The API, UI and the lab's vLLM server listen on `127.0.0.1` only. The vLLM server also requires a token.
- Prompts and dataset rows leave the machine only for endpoint models whose card says `allow_remote: true`, and only over https unless `insecure_http` is set.
- API keys are read from environment variables at call time. They are never written to cards, runs or logs.

See also [SECURITY.md](../SECURITY.md).
