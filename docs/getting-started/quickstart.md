# Quickstart

This page takes you from a fresh install to a ranked comparison of two models. It assumes the lab is running ([Install](install.md)).

## 1. Check the bench without a model

Score a dataset twice: once with perfect answers (the ceiling) and once with a simple rule (the floor). Neither needs a GPU or a model server.

```bash
uv run dgxlab score --model <any-model-id> --dataset rlcd-choice-large --runner oracle
uv run dgxlab score --model <any-model-id> --dataset rlcd-choice-large --runner baseline
```

`<any-model-id>` is any id from `configs/models/`, such as `ollama-qwen3-tiny`. These runs never call the model, but each run records one.

In the UI, open **Quick run**, pick the dataset, and set **Mode** to **Perfect answers** or **Simple baseline**.

You should see:

| Run | `success_rate` | Status |
|---|---|---|
| Perfect answers (`oracle`) | 1.0 | `passed` |
| Simple baseline (`baseline`) | about 0.22 | `failed_kpi` |

A real model should score somewhere between these two. If the perfect-answer run does not pass, the dataset or the scoring config is broken. Fix that before you trust any model score.

## 2. Add a model

Pick one way to run models:

- **Ollama (any machine).** Start `ollama serve`. On **Models**, find an Ollama card and click **Pull**, or use **Add model → Ollama** and enter any Ollama model name.
- **OpenAI-compatible endpoint.** Use **Add model → OpenAI-compatible endpoint**. Enter the base URL, the model name, and the *name* of the environment variable that holds the key. Export that variable, then restart the lab.
- **vLLM on your NVIDIA GPU.** On **Models**, click **Download** and then **Serve** on a Hugging Face model card.

Click **Test connection** on an Ollama or endpoint card to confirm it answers. Each option is covered in detail in [Models](../guides/models.md).

## 3. Run a benchmark

1. Open **Benchmarks → New benchmark**.
2. Choose what to measure, for example **Classification**.
3. Pick one or more datasets. Datasets that work offline on a fresh install include `rlcd-choice-large`, `instruct-checks`, `tool-calls-v2` and `rag-sample`.
4. Pick two or more models.
5. Review the estimate (cells, model swaps, model calls) and click **Start benchmark**.

Every model answers the same rows. A progress strip at the top of each page links to the live view.

## 4. Read the results

- The benchmark page ranks the models on that benchmark.
- **Leaderboard → Model × dataset** shows every model against every dataset.
- **Leaderboard → Side by side** compares two runs metric by metric and says whether the difference is significant.
- **Runs** lists every run. Open one to see each prompt, answer and score.

Read [Results](../guides/results.md) before you draw conclusions from small differences.

## Next

- [Datasets](../guides/datasets.md): add your own data.
- [Benchmarks](../guides/benchmarks.md): judges, prompt templates and settings.
- [Concepts](../concepts.md): the terms used across the lab.
