# Training

This page covers fine-tuning a model on a dataset's train split with the **Train** page. The tuned model is registered as a new card and scored against its base. Every setting on the page has an explanation: hover the dotted-underlined terms, or open **Glossary**.

## Requirements

- An NVIDIA GPU and the `train` extra: `DGX_LAB_EXTRAS="decision train" ./startup.sh`, or `uv sync --extra train`.
- A base model with local weights (a vLLM or Laya card). Ollama and endpoint models can't be trained here, but a tuned model can be benchmarked against them.

## What you can train

| Base model | Method | Tasks | Result |
|---|---|---|---|
| Any chat model with a vLLM card | LoRA | categorize, route, extract, summarize, instruct, toolcall | Trains an adapter and merges it into a copy of the base, so it can be served like any model. Writes `adapters/<name>` and `models/<name>`. |
| Chat model of 1B parameters or fewer | Full fine-tune | as LoRA | Writes `models/<name>` |
| Laya (decision head) | Full fine-tune | categorize, route | Writes `models/<name>` |

Training from scratch isn't supported. A model over 1B is LoRA-only, because a full fine-tune needs several times its weight memory.

## Rules the page enforces

- Training, serving and scoring never share the GPU. A run needs the lab's vLLM server stopped (the page offers **Stop the server and start**), and nothing can be served or scored while it runs. Other GPU users, such as Ollama, are not stopped for you.
- Test and gold rows are never trained on. Validation rows are taken from train by prompt, so a prompt never appears on both sides.
- The new model's name must differ from the base, and the base is never overwritten.

## Start a run

1. Open **Train → New training run**. On **Goal**, pick the base model and dataset.
2. **Data**: review the issues found in the training rows and pick fixes (see below).
3. **Settings**: keep the defaults for a first run. Use **Find a learning rate** if you're unsure about the learning rate.
4. **Review**: check the time and memory estimate, and the baseline scores to beat, then start.

Watch progress on the run page. **Stop** saves a checkpoint, and **Resume** continues from it.

## Data fixes

Fixes are stored in the run config and re-applied every time the run loads its data. The dataset files on disk are never changed.

| Issue | Meaning | Fixes offered |
|---|---|---|
| Empty | Prompt or label is empty | Drop them |
| Exact duplicates | Same prompt and label more than once | Keep one, or keep at most N |
| Near-duplicates | Rows differ only in case, spacing, numbers or placeholders | Keep one per group (categorize, route) |
| Conflicting labels | Same prompt, different labels | Drop them, or keep the most common label (categorize, route) |
| Overlap with test or gold | A training prompt also appears in test or gold | Drop those rows |
| Class imbalance | Largest class is many times the smallest | Cap each class, or oversample small classes (training rows only) |
| Rows too long | Rows exceed about `max_len` tokens | Truncate or drop |
| Validation too small | Fewer than 200 rows after cleaning | Raise the validation share |
| Classes missing from validation | A label has no validation rows | Use a stratified split (categorize, route) |

You can also add up to 5 more datasets of the same task (train splits only), each with a row cap and weight. For categorize and route, **Balanced labels** sampling spreads the row budget evenly across labels.

## Baselines to beat

For categorize and route, the **Review** step scores two cheap baselines on the validation rows, in under a second: always guessing the most common label, and a bag-of-words naive Bayes classifier. If naive Bayes already scores about 95%, the task is mostly keywords and a large model may add little.

## Find a learning rate

The learning-rate test runs about 100 steps with the rate rising exponentially, and plots smoothed loss against rate. It suggests the rate at the lowest loss divided by 10. Click **Use this** to apply it. The test saves no checkpoints.

## Experiments

| Type | What it does |
|---|---|
| Grid | Up to 12 combinations of settings, run one after another |
| Seeds | The same settings with different random seeds |
| Learning curve | 2–6 training sizes (default 10%, 25%, 50%, 100%) with the same validation rows. The chart says whether more data still helps or the curve is flattening (the last step added under 1 point). |

You can also clone a past run's settings, save presets, overlay 2–6 runs' curves, and delete old checkpoints. **Clean checkpoints** keeps the best checkpoint and the final weights. After cleaning, a stopped run can't be resumed.

## Reading a run

- **Loss** should fall. If **validation loss** rises while training loss falls, the model is memorising. The coach box on the **Progress** tab says what to try.
- **Best** marks the checkpoint with the lowest validation loss. With **Keep: best**, the final model uses it.
- **Evaluate vs base** (on the **Results** tab) scores the base and tuned models on the same test rows and gives a verdict with significance. The test score is the result. The validation score is not.
- **By class** (categorize, route) lists each label's recall, precision and F1 for the tuned and base models, weakest first, and the 10 most common confusions.

## Time and memory

The estimate uses measured speed from your own past runs of the same model. With no history, it falls back to figures measured once on the reference hardware. If the lab can't read GPU memory, it skips the memory check and says so.

## Delete a run

**Delete** removes the run folder. If the run registered a model, you can also tick **Also delete the model it made**. That removes the card, the weights and any adapter. It is refused while that model is being served or scored, and it never removes a base model or a model made by another run.

## Command line

```bash
uv run dgxlab train list
uv run dgxlab train start --config run.json [--stop-server]
uv run dgxlab train experiment --config grid.json
```

All subcommands are in the [CLI reference](../reference/cli.md#dgxlab-train). The config format is in [Schemas](../reference/schemas.md#training-frozen-contract).

## Limits

The newer trainer options (class weights, label smoothing, layer freezing, Adafactor, LoRA target presets, rsLoRA, the learning-rate test) have been tested on small models and stub runs, but not yet on full-size weights.
