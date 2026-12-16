# Results

This page covers reading runs, comparing models, and ranking them against your own requirements.

## Runs

Every score is saved as a run that does not change afterwards. **Runs** lists them all. Open one to see these tabs:

| Tab | Shows |
|---|---|
| **Overview** | The score, which targets passed, and where the misses and time went |
| **Prompt** | The settings, the template, and the exact request sent for the first row, walked through prompt → raw output → parsed answer → expected |
| **Speed** | Wall time, rows per second, latency percentiles, latency by prompt and output length, tokens, GPU power over time, and the slowest rows |
| **Quality** | Targets, top confusions, per-class precision and recall, miss reasons, and the hardest misses |
| **Cases** | Every row with filters, and the raw output for each |
| **Reproduce** | The command that reruns it, version hashes, and exports |

When a number looks wrong, open **Cases** and read a failing row before you change anything.

## Leaderboard

| Tab | Use it to |
|---|---|
| **Model × dataset** | See every model against every dataset. Switch the heatmap between score, p95 latency, tokens per second, energy per 1k tokens, peak memory and pass/fail. Click an empty cell to run it. |
| **Rankings** | Rank the runs on one dataset |
| **Side by side** | Compare two runs metric by metric |

Each matrix cell shows the newest comparable run. If the same model was also run with other settings, a `+N` badge lists those runs.

You can also tick two rows on **Runs** and click **Compare**.

## Comparing fairly

Two runs are **comparable** only when they share the dataset, split, task, scorer and dataset file hash. **Side by side** says so and refuses to call a winner otherwise.

- Change one thing at a time: the model, the prompt template or a setting.
- Compare runs with the same row count. A 20-row run is a pilot and is not compared with a full run.
- Report `gold`. Use `test` while tuning.
- Small samples are noisy. On 20 rows, one case moves the score by 0.05.
- When two comparable runs are close, **Side by side** runs a paired bootstrap and McNemar's test on the shared rows. If the interval includes zero, treat the two as tied and decide on cost, speed or size.
- Latency depends on concurrency. Compare latency only between runs with the same concurrency, and use rows per second for throughput.
- GPU power and memory are measured for the whole device. Other GPU work on the machine is included, so compare them only between runs made under the same load.

## Requirement profiles

A requirement profile says what "good enough" means for you, and ranks models against it. Profiles are YAML in `configs/requirements/` and editable on **Leaderboard → Model × dataset**, below the matrix.

```yaml
id: support-triage
name: Support triage
split: gold
row_limit: all
constraints:
  - {dataset: support-category, metric: exact_match, op: ">=", value: 0.85}
  - {dataset: "*", metric: p95_latency_ms, op: "<=", value: 800}
  - {model: params_b, op: "<=", value: 10}
weights: {support-category: 2}
```

Evaluating a profile:

1. Lists models that meet every constraint first, then sorts by weighted mean score, then by fewest missing runs.
2. Shows each model's failed constraints (actual vs. required) and missing runs. **Run missing** scores exactly those.
3. Says whether the top two differ significantly, or are tied.

A `"*"` dataset applies a constraint to every dataset the profile names, or to all datasets with runs if it names none.

## Passed vs. promoted

- **Passed** means a run met all its targets (see [Metrics](../reference/metrics.md#targets)). Its status is `passed`. Otherwise it is `failed_kpi`.
- **Promotable** means a passed run may become the lab's current winner. That also needs a runtime lock, which is written only after a served vLLM model passes its smoke check. A perfect-answer run can pass, but it is never promotable.

## Export

- Matrix as CSV or JSON from **Leaderboard**.
- One run as a zip, or an MLflow-style zip, from **Reproduce**.
- Files on disk: see [Concepts](../concepts.md#where-files-live).
