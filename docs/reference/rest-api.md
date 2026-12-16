# REST API

Everything the UI does goes through a local HTTP API on `http://127.0.0.1:8080/api`. You can script the lab with it.

## Interactive docs

While the lab is running, open:

- <http://127.0.0.1:8080/docs> to browse and try every endpoint
- <http://127.0.0.1:8080/openapi.json> for the machine-readable OpenAPI spec

The API listens on `127.0.0.1` only.

## Common calls

**Score one model** (same as Quick run). This starts a background job:

```bash
curl -s -X POST http://127.0.0.1:8080/api/pipeline/run \
  -H 'Content-Type: application/json' \
  -d '{"model_id": "<model-id>", "dataset_id": "<dataset-id>", "split": "gold", "limit": 100}'

curl -s http://127.0.0.1:8080/api/pipeline/progress     # live progress
```

**Start a benchmark:**

```bash
curl -s -X POST http://127.0.0.1:8080/api/evals/suites \
  -H 'Content-Type: application/json' \
  -d '{"kind": "classify", "dataset_ids": ["<dataset-id>"], "models": ["<model-a>", "<model-b>"]}'
```

Kinds: `classify`, `extract`, `instruct`, `probability`, `tools`, `rag`, `generation`, `expertise` (`GET /api/evals/kinds`). Judged kinds also take `judge_model`.

**Read results:**

```bash
curl -s http://127.0.0.1:8080/api/runs                      # all runs
curl -s http://127.0.0.1:8080/api/runs/<run_id>             # one run
curl -s http://127.0.0.1:8080/api/runs/<run_id>/cases       # every row
curl -s http://127.0.0.1:8080/api/runs/<left>/compare/<right>
curl -s http://127.0.0.1:8080/api/matrix                    # model × dataset
```

## Endpoints by area

| Area | Prefix | Examples |
|---|---|---|
| Host | `/api/host`, `/api/monitor` | Backend checks (same as `dgxlab doctor`), GPU readings |
| Models | `/api/models` | List, create, `/{id}/download`, `/{id}/serve`, `/{id}/probe` (Test connection), `/{id}/settings` |
| Datasets | `/api/datasets` | List, create, `/inspect`, `/{id}/build`, `/{id}/checks`, `/{id}/preview` |
| Scoring | `/api/pipeline`, `/api/sweeps` | `/run`, `/progress`, `/stop`. Sweeps are Quick run batches. |
| Benchmarks | `/api/evals` | `/kinds`, `/suites`, `/suites/plan`, `/suites/{id}/cancel` |
| Runs | `/api/runs` | `/{id}`, `/cases`, `/details`, `/report`, `/repro`, `/rejudge`, `/export` |
| Comparison | `/api/matrix`, `/api/leaderboard`, `/api/requirements` | Matrix and export, rankings, requirement profiles |
| Prompts | `/api/prompts`, `/api/playground` | Templates, one-off tries |
| Training | `/api/training` | `/runs`, `/preflight`, `/data/issues`, `/lr-find`, `/experiments`, `/presets` |
| Arena | `/api/arenas` | `/match`, `/series`, `/leaderboard`, `/matches/{id}` |
| Jobs | `/api/jobs` | Every background job, `/{id}/cancel` |

Long-running work (downloads, serving, scoring, benchmarks, training) returns a job. Poll `/api/jobs/{id}`.

Response shapes that other code depends on are documented in [Schemas](schemas.md).
