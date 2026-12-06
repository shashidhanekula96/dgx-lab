# What this lab is doing

Read this first. The other docs go deeper on [datasets and tasks](datasets-and-tasks.md) and [evaluation and KPIs](evaluation-and-kpis.md).

This repository is a **local model-comparison bench** for your own machine (the DGX Spark is the reference box). It answers one question:

> If I change the model or the dataset, do the scores get better, and did they meet the targets?

The UI at [http://127.0.0.1:8080](http://127.0.0.1:8080) is that question as four steps, listed under **Get started** on the Overview page: add a model, pick datasets, run a benchmark, read the leaderboard. **Benchmarks** scores several models on the same datasets; **Quick run** (described below) scores one model with full control over prompt and settings.

## One pass through the system

```text
public dataset
    → train.jsonl / test.jsonl / gold.jsonl
    → runner writes a prediction for each gold example
    → scorer compares prediction to the known answer
    → averages become metrics
    → targets mark the run passed or failed_kpi
    → the run is frozen so a later run can be compared to it
```

Nothing in that loop sends data off the machine unless you add an endpoint model whose card says `allow_remote: true`. The API, the UI, and the lab's own vLLM server bind to `127.0.0.1` only.

## Words used everywhere


| Word       | Meaning here                                                                                              |
| ---------- | --------------------------------------------------------------------------------------------------------- |
| Example    | One row in a JSONL file. It has a prompt and a known answer.                                              |
| Reference  | The known answer. For SAMSum that is the human summary. For AG News it is the topic label.                |
| Prediction | Whatever the runner produced for that example.                                                            |
| Task       | The kind of job: summarize, categorize, extract, or route.                                                |
| Split      | Which file you score: `train`, `test`, or `gold`. Benchmarks and Quick run default to `gold`.                   |
| Model      | A model card: vLLM weights such as `qwen3-8b`, an Ollama model, or an OpenAI-compatible endpoint.          |
| Runner     | The thing that actually produces predictions. See below.                                                  |
| Run        | A frozen record of one score: config, metrics, and every case.                                            |
| Target     | A minimum or maximum the averaged metrics must meet (a KPI gate in `configs/kpis/`).                      |




## What you can change, and what that changes

**Quick run** defines a run with these controls:

1. **Models** and **Datasets.** Pick one of each for a single run, or several for a **Batch**. The dataset list only offers tasks the chosen models can score. A vLLM model uses the loopback vLLM server, one model at a time; serve it from **Models** first. Ollama and endpoint models need no serving. Laya scores in-process. A batch swaps vLLM models in for you.
2. **Split**: `gold` (the official score), `test` (a second held-out slice), or `train`.
3. **Rows**: 20, 100, 500, 1000 or All. The count is stored on the run, and runs with different counts are not compared.
4. **Mode**: Model, Perfect answers (ceiling) or Simple baseline (floor). The last two show the possible score range without calling a model.
5. **Scorer**: only shown when a task has more than one, e.g. the opt-in LLM judge.
6. **Advanced**: prompt template, generation settings (including Thinking for reasoning models), system prompt, and judge model.

Click **Run** on **Quick run**. While it scores, the page shows a live panel (rows done, time left, correct so far, latency, GPU power, the latest rows) with a **Stop** button, and every other page shows a strip at the top with a **Details** link. When it finishes, a result card shows the score, the targets and a link to the run; the page stays where it is. To compare, use **Leaderboard**: **Model × dataset** for every model and dataset, **Rankings** for one dataset, **Side by side** for two runs. You can also tick two rows on **Runs** and click **Compare**.

Change one control at a time when you want a fair comparison. A choice-label run and a probability run answer different questions, so a higher number on one does not mean that setup is better in general.

## Runners


| Runner     | What it does                                                               | When to use it                                                 |
| ---------- | -------------------------------------------------------------------------- | -------------------------------------------------------------- |
| `oracle`   | Copies the reference answer into the prediction.                           | Proves the scorer and the targets can pass. Perfect answers.   |
| `baseline` | Uses a cheap rule and ignores the neural model.                            | Simple baseline: the number a real model has to beat.          |
| `endpoint` | Sends each prompt to the model's OpenAI-compatible server: the lab's vLLM on `127.0.0.1:8000`, Ollama, or the card's endpoint URL. | Every chat-model score. |
| `decision` | Asks Laya or JEV System 1 for a label or a probability.                     | RLCD models. Laya is in-process. JEV needs `jev-decision` on loopback. |


JEV and Laya score labels and probabilities in-process or through the `jev-decision` LoRA. The telemetry sets are marketplace customer-support data, not lab-written rows: `bitext-category` (Bitext, 11 categories, 8,961 gold after removing train overlap), `support-sentiment`, and `support-csat` (customer tickets, 10,000 gold). JEV accepts at most 16 labels, so the 21-way and 85-way ticket sets stay off the decision runner. The smaller generated sets (`rlcd-*-large`, 100 gold) are only for a quick check. Use **Rows = all** on the 10,000-row gold splits when you want a latency histogram. Chat models use `endpoint`: a vLLM card must be served first (**Models → Serve**), an Ollama or endpoint card only needs to be reachable.

The baseline rule depends on the task:

- **categorize** and **route** — predict the most common label in the train split, for every example.
- **summarize** — take the last line of the dialogue, clipped to 240 characters.
- **extract** — predict an empty string.

`oracle` and `baseline` need no GPU and no model. A second run is rejected while one is scoring. `endpoint` fails immediately when the model is not ready: a vLLM card must be the one being served (the lab's token comes from `./scripts/phase1 init`), an Ollama card needs Ollama running and the model pulled, and an endpoint card needs its key variable set and its server reachable. **Test connection** on **Models** checks the last two. `decision` loads Laya for that run only (the `decision` extra), or posts one-token completions to `jev-decision`.

## A concrete example

SAMSum gold row `samsum-gold-0` is a chat about getting a puppy. The reference summary is:

> A will go to the animal shelter tomorrow to get a puppy for her son. They already visited the shelter last Monday and the son chose the puppy.

- **Oracle** predicts that sentence exactly. Token F1 is 1.0. The case counts as a success.
- **Baseline** predicts the last line of the chat (`He said he'd name it after his dead hamster…`). That barely overlaps the summary, so F1 is low and the case fails the summarize rule (token F1 at least 0.35).
- **Endpoint** sends the same prompt to the chosen model and scores whatever it writes.

A run averages every case in the split. On a 20-row gold file, one failed case moves `success_rate` by 0.05.

## What the first two runs should look like

Score these on a fresh lab before you add any model. Neither needs a GPU:

| Run                        | Setup                                | success_rate | Status     |
| -------------------------- | ------------------------------------ | ------------ | ---------- |
| Perfect answers · samsum   | Perfect copy of the SAMSum summaries | 1.0          | passed     |
| Simple baseline · ag-news  | Majority news label on AG News       | near 0      | failed_kpi |

That pattern is expected. The oracle is built to pass. A single majority label on a four-way news task misses most gold items, so it fails `success_rate` (minimum 0.5) and `exact_match` (minimum 0.35). A SAMSum baseline also fails `success_rate` and passes `format_validity_rate`, because the extractive line is non-empty and still a poor summary.

These runs prove the bench is wired correctly. They say nothing about any model; a real model's score should land between the two.

## Where a run is saved

Each run writes a directory under `~/dgx-lab/records/runs/<run_id>/` (`DGX_LAB_ROOT` moves it):

- `config.yaml` — the frozen dataset, library, file hash, model, split, and runner
- `meta.json` — status (`passed` or `failed_kpi`) and ids
- `metrics.json` — averages, slices, the bootstrap interval, and the target report. Every quality number is recomputed from `cases.json`
- `cases.json` — prompt, reference, prediction, and the per-case scores

The same ids show up on the Runs page and in the Leaderboard's side-by-side dropdowns.

## How to operate it

```bash
./startup.sh                 # install, build the UI, serve http://127.0.0.1:8080
uv run dgxlab doctor         # which backends this machine can run
```

Open [http://127.0.0.1:8080](http://127.0.0.1:8080). Rebuild the public JSONL files from Hugging Face when you want a fresh copy:

```bash
./scripts/build-datasets
```

## Training a model

The **Train** tab (NVIDIA GPU and the `train` extra) fine-tunes Laya fully or chat models such as Qwen3-8B with LoRA on a dataset's training split, with validation on a held-out subset of that split. The tuned model is registered as a new card in the catalog and can be scored immediately on test or gold. The Data step identifies and fixes issues in the training rows (duplicates, class imbalance, overlap with test or gold). You can run experiments (grid search or repeated runs with different seeds) and compare their curves side by side. See [docs/training.md](training.md) for the full setup and CLI reference.

## How to read a result without fooling yourself

- Compare runs that share the **same dataset, same split, and same runner family**. Swapping SAMSum for AG News changes the task, so the metrics are not on one scale.
- Treat `gold` as the number you report. Use `test` while you are still changing prompts. `train` is for fitting, and for the baseline’s majority label.
- The RLCD gold files have **100 examples**. The large public gold files have **10,000**. A row cap of 20 is a pilot. Report the full gold split, and do not compare it with a capped run.
- A met target means “cleared the lab bar in `configs/kpis/tasks.yaml`.” Promoting a run to be the lab’s current winner also requires a locked runtime. See [evaluation and KPIs](evaluation-and-kpis.md).

