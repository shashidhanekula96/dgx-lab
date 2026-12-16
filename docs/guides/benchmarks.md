# Benchmarks and Quick run

This page covers the two ways to score models: **Benchmarks** compare several models on the same datasets, and **Quick run** scores one model with full control over the prompt and settings. It also covers prompt templates, the Playground, and LLM judges.

## Benchmarks

A benchmark scores several models on one kind of task and ranks them.

1. Open **Benchmarks → New benchmark**.
2. Choose what to measure:

   | Kind | Tasks | Headline metrics | Needs a judge |
   |---|---|---|---|
   | Classification | categorize, route | accuracy, macro-F1, format validity | no |
   | Extraction and summaries | extract, summarize | mean F1, exact match, ROUGE-1 | no |
   | Instruction following | instruct | success rate, instruction accuracy | no |
   | Probability estimates | probability | 1 − Brier, format validity | no |
   | Tool use | toolcall | exact match, name and argument accuracy | no |
   | Grounded answers (RAG) | rag | faithfulness, relevancy, context precision and recall, correctness | yes |
   | Writing quality | generate | rubric mean, win rate, checks passed | yes |
   | Domain expertise | expert | accuracy | optional |

3. Pick the datasets. Only datasets whose task fits the kind are offered.
4. Pick the models, and a judge model if the kind needs one.
5. Check the estimate (cells, model swaps, model calls) and click **Start benchmark**.

How it runs:

- Ollama and endpoint models run first and are never swapped.
- Each vLLM model is served once, answers all its datasets, and then the next one is swapped in.
- For judged kinds, every model answers first. Then the judge grades all saved answers in one pass.
- Each model × dataset cell is saved as an ordinary run, so it also appears on **Runs** and **Leaderboard**.

## Quick run

**Quick run** scores one model on one dataset with every setting exposed.

| Control | What it does |
|---|---|
| **Models**, **Datasets** | Pick one of each, or several of either for a **Batch** |
| **Split** | `gold` (default), `test` or `train` |
| **Rows** | 20, 100, 500, 1000 or All. Runs with different row counts are not compared. |
| **Mode** | **Model**, **Perfect answers (ceiling)** or **Simple baseline (floor)**. The last two need no model. |
| **Scorer** | Shown only when a task has more than one, such as the opt-in LLM judge |
| **Advanced** | Prompt template, generation settings, system prompt, judge model |

Click **Run**. A live panel shows rows done, time left, accuracy so far, latency and GPU power, with a **Stop** button. Other pages show a strip at the top with a **Details** link.

A vLLM model must be served before a single run (**Models → Serve**). A **Batch** swaps vLLM models for you. Only one score runs at a time.

From the shell, `dgxlab score` does the same as a single Quick run:

```bash
uv run dgxlab score --model <model-id> --dataset <dataset-id> --split gold --limit 100
```

All flags are listed in the [CLI reference](../reference/cli.md#dgxlab-score).

## Prompt templates

A template is a system and user prompt for one task, stored in `configs/prompts/<id>.yaml`:

```yaml
id: categorize-terse
task: categorize
system: "Reply with exactly one label from the list you are given and nothing else."
user: "{input}\n\nAnswer with the label only."
```

Edit templates on **Prompts → Templates**, with a live preview on a real dataset row. Pick one on **Quick run → Advanced**, or set it as a model's default. A run stores the template's hash, so two templates on the same model are compared like two models.

## Playground

**Prompts → Playground** sends one dataset row, or your own text, to any ready chat model with any settings. It shows the messages sent, the raw output, the parsed answer and the latency. It never saves a run, and it keeps your last 8 tries so you can compare settings side by side.

## LLM judges

Some tasks can't be scored by string matching, so a judge model grades the answers. Rubrics are versioned YAML files in `configs/judges/`.

- **Benchmarks** handle judging for you: all models answer first, then the judge grades every run.
- On **Quick run**, pick the `judge` scorer and a judge model. It is opt-in for summarize and extract. It rates each answer 1–5 against the reference and reports `judge_score_mean`, `judge_pass_rate` (4 or higher) and `judge_format_rate`.
- If a benchmark stops before the judge pass, its runs wait as "awaiting judge". Click **Judge now** on the benchmark page to grade them. The API can also re-grade any run: `POST /api/runs/{id}/rejudge`.

A model judging its own answers tends to favour them. Use a different judge model when the result matters.
