# Evaluation and KPIs

How a run becomes a number, how the targets judge it, and how to compare two runs. Dataset contents are in [datasets and tasks](datasets-and-tasks.md). The tour is in [the explainer](explainer.md).

## The experiment you are running

An experiment in this lab is one cell of a grid:

```text
library  ×  model  ×  dataset  ×  split  ×  runner
```

The library is the metric pack. `label-exact` scores categorize and route (accuracy, macro-F1, per-class precision and recall, confusion counts). `span` scores extract. `token-overlap` scores summarize and reports token F1 and ROUGE-1 unigram overlap. Both overlap numbers use the same whitespace tokens. `probability` scores a number from 0 to 1; the primary is one minus the Brier score, so higher is better. `episode` scores one Courier or Snake life (success, return, invalid-action rate, survival steps, levels cleared, score, and per-action decision latency). `constraint` scores verifiable instruction checks. `tool-call` scores one function call.

Quick run (or one cell of a Benchmark) fills that cell, scores it, and stores the cell as a run. A comparison is two cells. The useful comparisons hold three factors still and change one:

| Question | Hold still | Change |
|----------|------------|--------|
| Did the model improve? | dataset, split, prompt, runner `endpoint` | model id (base vs LoRA, or a second served model) |
| Is this dataset harder? | model, split, runner | dataset |
| Did the prompt change help? | model, dataset, runner | you would encode the prompt in the dataset build, then rescore |
| Is the bench wired correctly? | dataset, split | runner `oracle` vs `baseline` |

`oracle` vs `baseline` on the same gold file is the wiring check. `endpoint` vs `baseline` on the same gold file is the model check, once the model is ready. The Arena page also plays an installed Laya or a served JEV decision model, each through its own interface.

YAML files under `configs/experiments/` are the older freeze-a-config path (`uv run dgxlab run …`). They have no UI tab. The live path is Quick run and Benchmarks; each run writes its own frozen YAML under `~/dgx-lab/pipeline/` and a run under `~/dgx-lab/records/runs/`.

The Arena page plays one regular game of Snake. Pick a ready model and press Play: a fresh random board and random pellets are drawn for every match, there is no seed picker, and the seed is stored in the log only so a match can be reproduced. The model picker labels each model's RLCD/RLHF alignment and native interface; unavailable models remain visible with the reason they cannot play. Ready chat models (the served vLLM model, pulled Ollama models, reachable endpoints), installed Laya models (every subfolder), and served JEV decision models can play, plus three scripted controls (`control-oracle` body-aware pathfinder heuristic, `control-random`, `control-straight`) that calibrate the leaderboard. The pathfinder is a strong reference, not a guaranteed optimum. Courier is no longer an Arena; it stays a Pipeline campaign dataset. Instruction checks and tool calls are scored from Quick run and Benchmarks.

## From cases to metrics

For a split of `n` cases the run stores:

| Metric | Definition |
|--------|------------|
| `success_rate` | Fraction of cases whose task rule passed. |
| `exact_match` | Fraction of cases with an exact (or, for extract, contained) match. |
| `mean_f1` | Mean of per-case F1. Labels are 1 or 0. Summaries are token F1. |
| `format_validity_rate` | Fraction of predictions that are non-empty. |
| `mean_latency_ms` | Mean time to produce one prediction. |
| `n` | Number of cases scored. |

Per-case detail is in `cases.json` (`id`, `prompt`, `reference`, `prediction`, `ok`, `exact`, `f1`, `latency_ms`, and pack fields such as `gold_label` or `rouge1`). `aggregate_metrics` is the only writer of quality KPIs, length slices, confusion counts, and the bootstrap interval. The interval resamples the per-case primary score with seed `0`. When a metric looks wrong, open that file for the run and read one failing row before changing a target. Rebuilding the aggregates from `cases.json` must match `metrics.json`.

`mean_latency_ms` is the mean of the per-case latencies. `tokens_per_second` is stored only when the endpoint log includes `completion_tokens` on the cases.

A live arena match is a separate test from the campaign score. The game is classic Snake on a 10x10 board with a wall border. It ends when the snake hits a wall or its own body (`wall`, `body`), when it goes 500 moves without eating (`starved`), when the board is full (`won`), or when you press Stop (`stopped`). A level advances every two pellets; later levels shorten the board animation while the model still chooses one action per move. There is no real-time response deadline. Pipeline still scores a campaign of 2 Courier goals or 2 Snake foods, which can end `cleared`.

Every decision model receives the same coordinate-first state: board dimensions and coordinate directions, playable bounds, heading, head-to-tail body coordinates, food coordinates and food offset, the immediate safe-move set, score, level, and length. The safe-move set excludes a wall, body, or neck collision on the next move; longer-term planning remains the model's responsibility. The visual ASCII screen remains in the replay. Chat models receive the state as `user` text; Laya and JEV receive it as the choice state plus four move labels. Served chat models and general Laya default to `observation_format: structured`. The retained `laya-snake` checkpoint uses `screen` input because that is what it was trained on. Chat models receive a one-word move protocol and are configured for at most 16 output tokens at temperature 0. A **control** reads the board directly. If a model answers nothing parseable, or the call fails, the match logs a fault and the snake keeps its heading, so it is judged by what it can do, not by the harness. YAML `play:` selects a model's `observation_format` and chat decode; `campaign:` keeps the one-word decode used by the Pipeline campaign.

**Teaching the choice head.** Laya and JEV ship without Snake training. They receive valid moves, but a general decision head has not learned to parse a board and plan several turns. `./scripts/fit-snake` creates body-aware pathfinder demonstrations on random boards, with 25% safe off-path moves, then fits the retained Laya Snake model using the same state and question builder as the arena. The existing fit reached 94% held-out move agreement and reports held-out action accuracy plus mean score, median score, survival, legal-action rate, and crash rate across 20 fixed-seed matches. Use episode results to compare policies; move accuracy alone does not measure survival. JEV's decision head is not fitted for Snake yet. A vLLM chat model appears in the dropdown once it is served (`./scripts/phase1 serve qwen3-8b`); Ollama and endpoint models appear as soon as they are reachable.

When a match ends, one schema-2 row is appended to `logs/arena-sessions.jsonl` and the full frame trace (including each raw model reply) is saved under `logs/arena-matches/<match_id>.json`. Level fields were added without changing the schema, so existing rows remain readable; their level is derived from score. `GET /api/arenas/leaderboard` aggregates schema-2 rows per model.

| Field | What it is |
|-------|------------|
| `model_id` / `interface` | The player and its adapter: `chat`, `choice`, or `control` |
| `seed` | Auto-generated board seed, kept to reproduce the match |
| `end_reason` | `wall`, `body`, `starved`, `won`, or `stopped` |
| `score` / `length` / `steps` | Pellets eaten, final snake length, moves made |
| `level` / `levels_cleared` | Highest level reached and levels completed; one level per two pellets |
| `episode_return` | Sum of step rewards (pellet +1, step -0.02, crash -1) |
| `unparsable_moves` / `faults` | Replies with no usable move, and failed calls |
| `reversal_attempts` | Moves straight back into the neck, which are ignored |
| `legal_action_rate` | One minus (unparsable + reversals) over moves |
| `mean_decision_latency_ms` / `p50` / `p95` | Per-move serving latency |
| `completion_tokens` / `prompt_tokens` / `tokens_per_second` | Serving throughput when the endpoint reports usage |

Leaderboard columns are matches, best score, best/mean level, mean survival steps, mean legal-action rate, unparsable rate, and p50/p95 latency. Do not treat Laya tok/s as Qwen decode tok/s: a choice head returns a label in one forward pass, while a chat model decodes tokens. Compare models on score, level, survival, and action validity, and read the controls first: if `control-straight` and a model score the same, the model is not playing.

Episode campaign scores (Pipeline) also store survival, levels, score, decision latency, crash rate, legal-action rate, time to first action, and steps per second. `mean_survival_steps` is the mean number of actions until a crash or a missed step budget, the same idea as an Arcade Learning Environment episode length. `mean_levels_cleared` counts goals reached for Courier and one level per two foods for Snake, in the spirit of Procgen and Obstacle Tower. `mean_score` is foods eaten or goals reached. `mean_decision_latency_ms`, `p50_decision_latency_ms`, and `p95_decision_latency_ms` average the time of each action. They are separate from `mean_latency_ms`, which is the sum of those times for the whole life. A slow action is recorded. It does not skip the turn. Primary success is still clearing the campaign target: 2 Courier goals or 2 Snake foods inside the step budget.

## Targets

Targets (called `gates` in the config files) live in `configs/kpis/tasks.yaml`. A run applies only the targets its library lists. Every applied target must pass or the run status is `failed_kpi`.

| Target | Bar | What failing usually means |
|------|-----|----------------------------|
| `success_rate` | ≥ 0.50 | Fewer than half the cases met the task rule. |
| `exact_match` | ≥ 0.35 | Labels or spans are mostly wrong. |
| `mean_f1` | ≥ 0.35 | Summaries do not overlap the references enough, or labels are wrong. |
| `format_validity_rate` | ≥ 0.90 | The runner returned empty text. |
| `mean_latency_ms` | ≤ 30000 | Average call took longer than 30 seconds. |
| `mean_return` | ≥ 0.50 | Episodes missed the goal or crashed. A courier step costs 0.05 and the goal adds 1. A Snake step costs 0.02, food adds 1, and a crash subtracts 1. |
| `invalid_action_rate` | ≤ 0.15 | Too many moves hit a wall, left the board, or reversed into the snake's neck. |
| `instruction_accuracy` | ≥ 0.50 | Fewer than half of the instruction checks held. |

`oracle` should pass the targets for the pack in use. `baseline` often fails the quality targets and still passes format and latency. That split is useful: a format failure means the runner produced nothing; a success-rate failure means it produced something and the something was wrong.

`configs/kpis/default.yaml` is the older smoke-suite bar used by `dgxlab run`. Task runs from Quick run and Benchmarks use `tasks.yaml`.

## Side by side

**Leaderboard → Side by side** (or two ticked rows on **Runs**) loads two runs and shows each metric on one row. `comparable` is true only when dataset, split, task, library, and `dataset_sha256` match. When they match, the response also counts paired win, loss, and tie on shared example ids (`ok` on the left and not the right is a win). A leaderboard lists runs that share one dataset, split, and file hash, ordered by the pack primary.

The run report also looks up the newest baseline and oracle on that same hash. Lift is this run's primary minus the baseline. Gap is the oracle primary minus this run.

- Same `dataset_id`, `split`, `library_id`, and file hash, different `model_id` or `runner`: the delta is the thing you changed.
- Different `dataset_id` or file hash: the pair is not comparable. Report them separately.
- `kpi.ok` true on one side and false on the other: one cell cleared the pack's targets and the other did not.

A higher `success_rate` is better. A lower `mean_latency_ms` is better. The UI prints both as left vs right; check the target direction in the table above before calling a delta a win.

## Matrix, requirements, and the recommendation

The **Leaderboard** page (**Model × dataset** tab) puts every model against every dataset. Each cell is the newest comparable run: same model, dataset, split, library, row limit, dataset file hash, and prompt hash. A metric toggle switches the heatmap between the primary metric, p95 latency, tokens per second, J per 1k tokens, peak memory, and KPI pass. Empty cells link to a run.

A **requirement profile** (`configs/requirements/<id>.yaml`, editable on the page) states what you need, for example: exact match at least 0.85 on support-category, p95 latency at most 800 ms everywhere, at most 10B parameters. Evaluating it ranks the models:

1. Models that meet every constraint come first, then by weighted mean primary score, then by fewest missing runs.
2. Each model lists its failed constraints (actual vs threshold) and the runs it is missing. **Run missing** sweeps exactly those cells.
3. When the top two both pass, the page shows whether the gap is real: a paired bootstrap interval on the shared cases, and McNemar for binary outcomes. If every interval includes zero, the two are marked a **tie**. Pick on cost, latency, or size instead.

A `*` dataset constraint applies to the datasets the profile already names, or to every dataset with runs when it names none. Exports: matrix CSV/JSON, and a per-run MLflow-style zip.

## Benchmarks

**Benchmarks** is the multi-model flow: pick what to measure, one or more datasets of that kind, and several models. Every model answers the same rows, each model × dataset cell is saved as an ordinary run, and the benchmark page ranks the models.

| What to measure | Tasks | Headline metrics | Sample dataset | Judge |
|---|---|---|---|---|
| Classification | categorize, route | accuracy, macro-F1, format validity | `support-intent` | no |
| Extraction and summaries | extract, summarize | mean F1, exact match, ROUGE-1 | `squad-v2` | no |
| Instruction following | instruct | success rate, instruction accuracy | `instruct-checks` | no |
| Probability estimates | probability | 1 − Brier, format validity | `support-csat` | no |
| Tool use | toolcall | exact match, name and argument accuracy, irrelevance | `tool-calls-v2` | no |
| Grounded answers (RAG) | rag | faithfulness, relevancy, context precision and recall, correctness | `rag-sample` | yes |
| Writing quality | generate | rubric mean, win rate, checks passed | `writing-tasks` | yes |
| Domain expertise | expert | accuracy | `expert-sample` | optional |

Ollama and endpoint models run first and are never swapped. vLLM models are served once each. Judged kinds run in two phases: every candidate answers, then the judge grades every saved run once. The review step shows the estimate (cells, model swaps, model calls) before anything starts.

## Sweeps

A sweep scores many models on many datasets as one background job. It serves each vLLM model once (stop → up → wait → smoke), scores all of that model's datasets, then moves on. Cells that already have a run with the same dataset hash, library, row limit, runner, prompt, and run config (generation, system prompt, decision adapter, recorded as `config_sha`) are skipped, so a sweep can be stopped and resumed. A failed cell is recorded and the sweep continues. Stop, from the job or the live-run banner, ends the whole sweep. While a sweep runs it owns the model server, so manual Serve and Stop wait for it. The judge library is not available in sweeps. In the UI this is a **Batch**: pick several models or datasets on **Quick run**. The Leaderboard's empty cells and "Run missing" open Quick run prefilled. For ranking several models, prefer **Benchmarks**: it covers every task kind, including judged ones, and ranks the models on its own leaderboard. Ollama and endpoint models are never swapped. The API is `POST /api/sweeps`.

## Prompt templates

`configs/prompts/<id>.yaml` holds a system and user template for one task. A run with a `prompt_id` re-renders each row from its `fields` (or wraps the original prompt as `{input}` for older sets). The run stores `prompt_sha`, so two templates on the same model are two separate matrix cells and can be compared like two models.

## LLM-as-judge

The `judge` library is opt-in, for summarize and extract. A judge model (any ready chat model: vLLM, Ollama or endpoint) rates each prediction 1–5 against the reference with a versioned rubric. Metrics are `judge_score_mean` (the primary), `judge_pass_rate` (score at least 4), and `judge_format_rate`. The run stores `judge_model` and `judge_rubric_sha`. Only one vLLM model is served at a time, so a vLLM judge is the served model unless you swap to it first. **Benchmarks** handle this for you: every candidate answers first, then the judge grades every saved run in one pass. Sweeps refuse the judge library. A model judging its own output is biased toward itself. Prefer a different judge when the result matters.

## Reading a run

Open a run from **Runs**. The tabs answer one question each:

- **Overview:** the score, targets met, and where the time and the misses are, with links to the rest.
- **Prompt:** what the model was told: its settings (thinking, temperature, max tokens, concurrency), the base prompt, the template, and the exact request sent for the first row. A worked example steps through prompt → raw output → parsed answer → expected.
- **Speed:** why it was fast or slow. Plain-language findings first ("Requests ran one at a time", "Generation dominates: about 74 ms per output token"), then wall time, rows per second, latency percentiles, latency per row, latency by output and prompt length, tokens, GPU power over time, and the slowest rows. The slope figures ignore the slowest 1% of requests, and token buckets under 3 rows are left out.
- **Quality:** why it scored that way: targets, the top confusions, per-class precision and recall (weakest first), miss reasons, the hardest misses, and how the scorer defines each metric.
- **Cases:** every row with filters, and a detail view with the raw output.
- **Reproduce:** the rerun command, version hashes, and exports.

Runs scored before these fields existed show what they have. The request example, raw output and power timeline appear only on newer runs.

## Settings to experiment with

Each chat model (vLLM, Ollama or endpoint) has saved defaults (**Models → Settings**): a base prompt, a default template, and generation settings: thinking (reasoning models), temperature, max tokens, top-p, penalties and concurrency. A blank field inherits. A value typed on **Quick run** overrides it for that run or batch, and a batch uses each model's own defaults. The run records the effective settings and a label (`thinking off · temp 0 · 128 tokens · concurrency 8`); the same effective settings always give the same `config_sha`.

Settings that differ make separate matrix entries: the cell shows the newest run and a `+N` badge lists the others with their settings and scores. A template that is a model's default cannot be deleted.

**Prompts** has two parts. *Templates* are edited with a live preview on a real dataset row. The *Playground* sends one row, or free text, to any ready chat model with any settings and shows the messages sent, the raw output, the parsed answer and the latency. It never writes a run, and it keeps the last 8 trials so settings can be compared quickly. Free text uses the model's default template with your text as `{input}`.

**Concurrency** sends several requests at once. vLLM batches them: 1,000 Qwen3-8B label rows took 273 s one at a time and 45 s at concurrency 8, with the same accuracy (0.719 and 0.720; batching can flip a borderline row) and about a fifth of the energy per token. Latency per request includes queueing, so compare latency only between runs with the same concurrency; use rows per second for throughput. Stopping a score waits for the requests already in flight.

## Efficiency and provenance

During scoring the run samples GPU power and memory. It stores `energy_j`, `mean_power_w`, `j_per_1k_tokens`, and `peak_mem_gb`, plus `load_s` from the last serve swap. On GB10 unified memory some readings can be unavailable and are stored as null. `peak_mem_gb` and power are device-wide: other GPU users on the box (an Ollama container, another server) are included. Compare them only between runs made under the same background load. J per 1k tokens is not comparable between runners: a decision model emits one token per row, a chat model many. Each run also records `model_revision`, `vllm_image`, `git_commit`, the dataset sha, and the prompt sha. `GET /api/runs/{id}/repro` returns the command that reruns it.

## Passed versus promoted

Two different decisions:

1. **Passed** — this run’s metrics cleared `tasks.yaml`. Status in `meta.json` is `passed`.
2. **Promotable** — this run is allowed to become the lab’s current winner.

Promotion (`src/dgx_lab/promotion.py`) requires a passed status, KPI ok, and a runtime lock (`~/dgx-lab/records/runtime.lock.json`) unless the frozen config turns that check off. The lock is written only after vLLM smoke succeeds. So an oracle run can pass its targets today and still be **not promotable**, because no served model has been locked. That is the intended order: a perfect copy of the answer is not a model release.

## Where model calls go

`endpoint` posts each example to `<base URL>/v1/chat/completions` with `temperature: 0`. The base URL depends on the card's engine (`src/dgx_lab/endpoints.py`):

| Engine | Base URL | Key |
|---|---|---|
| `vllm` | `DGX_LAB_MODEL_BASE_URL` (default `http://127.0.0.1:8000`), the lab's own container | `DGX_LAB_API_TOKEN` |
| `ollama` | `OLLAMA_HOST` (default `http://127.0.0.1:11434`) | none |
| `openai` | the card's `endpoint.base_url` | the variable named in `endpoint.api_key_env` |

A host other than this machine needs `allow_remote: true` on the card and https (or `insecure_http: true`). Keys are read from the environment and never stored. The `thinking` switch (`chat_template_kwargs`) is sent only to vLLM servers.

Reasoning models request `max_tokens: 1024` and drop a leading `<think>` block before scoring. Other chat models stay at 128 tokens. A vLLM card must already be serving its `served_name`: a single run does not start or swap the container. Serve from **Models**, or use a Benchmark or batch, which swaps for you. Serving stops whatever was serving, waits until the model answers, and runs a smoke check. Ollama and endpoint cards are never swapped.

With no model ready, leave the runner on Perfect answers or Simple baseline, or pick Laya for `decision`. The quickest real model is an Ollama card: the sample *Qwen3 0.6B (Ollama)* pulls in a minute.

## A small testing plan you can repeat

1. **Perfect answers (ceiling).** Dataset SAMSum, split gold, runner oracle. Expect `success_rate` 1.0 and status `passed`.
2. **Simple baseline (floor).** Same dataset and split, runner baseline. Expect a failed quality target. If the baseline ever passes summarize, the success rule is too loose for that sample.
3. **Second task.** Dataset AG News, split gold, runner baseline. Expect a low `exact_match` (one label, four classes).
4. **Swap back and compare.** Compare step 1 with step 2. `dataset_id` matches, `runner` differs, `success_rate` should separate them.
5. **Real model.** With a ready chat model (a pulled Ollama model, or a vLLM model after serve), repeat step 1’s dataset and split with runner `endpoint`. Compare that run with step 2. The model result should land between the floor and the ceiling. If it ties the oracle, read `cases.json` before celebrating: temperature 0 can still parrot a short label set, and 20 rows is a small sample.
6. **Second model.** Repeat step 5 with another chat model on the same gold file, or pick both models in one **Benchmark**. Compare the two runs on the Leaderboard.
7. **RLCD** (the `decision` extra). Dataset AG News, split gold, model Laya. The runner attaches as `decision`. Compare with the oracle on the same hash. Laya does not use the vLLM container.

Record the run ids from the Leaderboard's side-by-side dropdowns when you keep a result. The ids are the reproducibility handle.
