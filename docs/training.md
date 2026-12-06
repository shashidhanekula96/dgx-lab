# Training

The **Train** tab fine-tunes a model you already have on a lab dataset's train split, shows the run as it happens, registers the result as a model, and scores it against its base. Every setting has a plain-language explainer in the UI (dotted-underline terms and the Glossary button).

## What you can train

| Base model | Method | Learns | Notes |
|---|---|---|---|
| Laya (and its tuned copies) | Full fine-tune | categorize, route | Updates every weight (0.42B). Writes `models/<name>`. |
| Qwen3-8B, DeepSeek-R1-Distill-Qwen-7B | LoRA | categorize, route, extract, summarize, instruct, toolcall | Trains a small adapter, then merges it into a copy of the base so the lab can serve it like any model. Writes `adapters/<name>` and `models/<name>`. |
| Chat models up to 1B | Full fine-tune | as LoRA | Not shipped in the lab today. |
| JEV | not trainable here | | It is served through a LoRA on vLLM. |

Training needs an NVIDIA GPU and the `train` extra (`DGX_LAB_EXTRAS="decision train" ./startup.sh`, or `uv sync --extra train`). The base must be local weights (a vLLM or Laya card); Ollama and endpoint models cannot be trained here, but the tuned model can be benchmarked against them.

Training from scratch is not offered. A model above 1B cannot be fully fine-tuned here (it needs several times the weight memory), so it is LoRA only.

## Rules the tab enforces

- Training, serving and scoring never share the GPU. Starting a run needs the lab's vLLM server stopped (the wizard offers "Stop the server and start"), and while it runs nothing can be served or scored. Other GPU users on the machine, such as Ollama, are not stopped for you.
- Test and gold are never trained on. Validation is cut from train **by prompt**, so the same prompt never sits on both sides.
- The result name must differ from the base, and the base is never overwritten.

## Fixing data problems

The Data step lists issues found in the training rows. Each issue shows the affected rows and a selection of fixes; you can also keep everything unchanged. Applying a fix stores it in the run config and reapplies it every time the run loads its data. The dataset on disk is never changed, and test and gold splits are never altered.

| Issue | Meaning | Fixes offered |
|---|---|---|
| Empty | Prompt or label is empty | Drop them |
| Exact duplicates | The same prompt and label appear more than once | Keep one copy, or keep at most N copies |
| Near-duplicates | Rows differ only in case, spacing, numbers, or placeholder text | Keep one row per group (categorize and route tasks only) |
| Conflicting labels | The same prompt has different labels on different rows | Drop all rows of those prompts, or keep the most common label (categorize and route only) |
| Overlap with test or gold | A training row's prompt appears in test or gold | Drop those rows from training |
| Class imbalance | Largest class is many times the smallest | Cap each class at a multiple of the smallest, or oversample small classes toward the median (training rows only) |
| Rows too long | Rows exceed about max_len tokens (estimated as characters / 4) | Truncate them, or drop them |
| Validation too small | Fewer than 200 rows after cleaning | Raise the validation share |
| Classes missing from validation | A label has training rows but none in a random validation split | Use a stratified split (categorize and route only) |

**Validation rows** (next to the validation share, categorize and route only): picked at random (the default), or stratified, which holds back each label's share of rows, at least one row for every label with two or more different prompts, and always leaves one prompt of each label in training. Rows with the same prompt still stay on one side. The "Classes missing from validation" card judges a random split, so it stays visible (with its fix on) after you choose stratified.

The cap on class size is only recommended when it discards less than 30% of the rows (keeps at least 70%). Near-duplicates are only recommended for categorize and route tasks; in extract, summarize and other tasks, numbers and variants often distinguish real rows.

The Data tab shows a data report saved with the run: rows in by dataset, per-fix removed and added with examples, rows out (train and validation). Extra datasets are cleaned the same way.

Add more data: connect up to 5 other datasets of the same task (train splits only), each with a row cap and weight.

## What a simple model scores

For categorize and route runs, the Review step shows two baselines scored on the run's validation rows (after the fixes): always guessing the most common training label, and a bag-of-words naive Bayes learned on the CPU from up to 20,000 of the run's training rows (words found in every training prompt, such as the instruction and label list, are skipped). They take well under a second and give the fine-tune's validation score something to beat. If naive Bayes already reaches 95% the task is mostly keywords and a large model may not add much; if it barely beats the majority guess, the words alone say little about the label. On the lab data (default config, seed 1): bitext-category majority 23.6%, naive Bayes 98.0%; support-category majority 14.6%, naive Bayes 95.5%.

## More settings

Settings not in the basic panel:

**Start from:** Any model card, including a tuned one (the new run records the chain in its model card).

**Loss:** Label smoothing (makes the model less certain about its labels) and class weights (balanced makes rare classes count more during training). Laya only.

**What to train:** Freeze the first N encoder layers, so only the head learns. Laya only.

**Optimizer:** AdamW (the standard) or Adafactor (uses less memory). Includes Adam beta2 setting when AdamW is chosen.

**LoRA targets:** Which linear layers to train (all-linear by default, or attention only, MLP only, or a custom list of layer names). Chat models only. rsLoRA (rank-stabilised scaling) is also available.

**Stopping:** Stop by validation loss (the default) or validation score. Set a minimum improvement per check; smaller gains do not count. Set patience to stop early if validation does not improve for N checks.

**After training:** Score the tuned model against the base on test or gold automatically when the run finishes. Keep all checkpoints or only the best (the best is always kept; this only affects resume). For LoRA, merge the adapter into the model (Merged) or keep it separate (Adapter only).

## Find a learning rate

The learning-rate range test runs about 100 steps with the learning rate growing exponentially from a minimum to a maximum. It does not save checkpoints and stops early if loss blows up. The graph shows smoothed loss against learning rate; the suggestion is the rate at the lowest smoothed loss divided by 10. Click "Use this" to fill in the learning rate and run field. The test cannot be resumed.

## Experiments

Try variations: define a grid of settings (up to 12 combinations), and run each one after another on the GPU, starting fresh each time. Stop cancels the rest.

Repeat with seeds: run the same settings multiple times with different random seeds.

Learning curve: answers "is more data worth it?". Pick 2 to 6 sizes (default 10%, 25%, 50% and 100% of the training rows after the data fixes, the same count the Data step shows; a row limit in the setup counts as all of them). The lab counts the rows when the experiment is created, so each run is labelled exactly ("10% (900 rows)"). Every run keeps the same held-back rows for checking (a row limit normally shrinks them too; the curve turns that off with `data.fixed_val`), and is scored on the Test split when it finishes, if the dataset has one. The builder's time is the sum of each run's estimate: the fixed part (loading, checking, finishing) plus the training time scaled to the share. The experiment page charts score against rows (the Test score when every run has one, otherwise the validation score) with a one-line verdict: "Going from X to Y rows added +Z points; the curve is still rising" or "flattening". The rule looks at the last two steps: the curve is flattening when the last step added under 1 point, or its gain per row is under half that of the step before.

Use these settings: clone and edit settings from a previous run.

My presets: save and load settings (including the data recipe) to reuse across runs.

Compare runs: pick 2 to 6 runs to overlay their training curves, see only the settings that differ, check their best validation scores, timing, energy use, and test-split scores.

Clean checkpoints: keep only the best checkpoint and the final weights; remove the rest (including the resume point, so a stopped run can no longer be resumed). Preview first to see the disk space freed.

## Time and memory

The estimate panel uses measured speed when you have past runs of the same model, otherwise the numbers measured once on the reference DGX Spark (one run each): Laya about 2.1 s per step at batch 64 (13 GB peak); Qwen3-8B LoRA r16 about 2.2 s per step at batch 16 and 256 tokens (18 GB peak), plus about 95 s to load the model, about 22 s per validation pass and about 5 minutes to merge and verify the full model.

## Training sample size and class balance

The data step keeps the row limit and seed and adds a sampling mode for `categorize` and `route`:

- **Source proportions** preserves the existing seeded row cap after the prompt-disjoint validation split. The preview shows requested and actual counts and selected rows per label.
- **Balanced labels** allocates the budget as evenly as possible across labels, without inventing rows. With no row limit it uses the smallest class size as the per-class target. Rare classes cap the actual count when the requested budget cannot be filled evenly.

The row cap and balanced sampling only select training rows. Validation remains prompt-disjoint and stratified when requested and supported; test and gold source splits are unchanged. The overlap check still compares training prompts with both held-out splits.

The normalized config uses `data.sampling: "proportional" | "balanced"`; omission means `proportional` for older saved configs.

## Reading a run

- **Loss** is the error on the training batches; it should fall. **Validation loss** is the same measure on rows the model has not trained on. If validation rises while training keeps falling, the model is memorising (overfitting); the coach box on the Progress tab says so and what to try.
- **Best** marks the checkpoint with the lowest validation loss. With *Keep: best*, the finished model uses it.
- **Stop** saves a checkpoint; **Resume** continues exactly where it stopped.
- **Evaluate vs base** (Results tab) scores base and tuned on the same test rows and gives a verdict with significance. The score on the validation rows is not the result; the test split is.

## Reading the per-class report

For categorize and route datasets, the Results tab adds **By class** once base and tuned are both scored on the chosen split (the same two scores the verdict uses). Before that it says the run is not evaluated and offers the evaluate button.

- The table lists every label, weakest first by the tuned model's F1, with its row count, recall and F1 for tuned and base, the tuned precision, and a bar of the tuned F1.
- **Recall**: of the rows that truly have the label, the share the model found. **Precision**: of the rows the model gave the label, the share that truly had it. **F1** balances the two. A label with low recall is being sent elsewhere; one with low precision is used too freely.
- **Macro-F1** averages F1 over labels, each counting the same, so rare labels weigh as much as common ones. High accuracy with low macro-F1 means some small labels do badly.
- **Most confused labels** lists the tuned model's 10 most common mistakes (correct label → label it gave, count). "No clear label" means the answer was not one of the labels.

Rows without a correct label are left out, so the row count can be a little below the scored rows.

## Deleting a run

Delete removes the run folder (settings, curves, checkpoints). If the run registered a model, the confirmation names it and offers **Also delete the model it made** (off by default): that also removes its model card, its weights under `models/` and, for LoRA, its adapter under `adapters/`. It is only offered for a model whose card says this run made it, so a base model or a model made by another run is never removed, and it is refused while that model is being served or scored.

## From the command line

`dgxlab train list | show <id> | start --config file.json [--stop-server] | start --run <id> | resume <id> | experiment --config file.json | compare <id> <id> ... | clean <id> [--preview]`. `scripts/fit-laya` still works and uses the same defaults. `experiment` takes the API body as is (`{name, config, learning_curve: {fractions: [...]}}`) or a plain config with `variants`, `grid`, `seeds` or `learning_curve` beside it.

The API and file shapes are in `docs/lab-schemas.md` ("Training").

## Limits

The round-2 trainer options (class weights, label smoothing, freezing, Adafactor, LoRA target presets, rsLoRA, the learning-rate test) were verified on tiny CPU models and with mocked or stub runs only, not on real Laya or Qwen weights. Experiments ran with a stub trainer. Data checks (exact duplicates, near-duplicates, conflicts, overlap, class imbalance, length, empty rows, validation size) were tested on the real bitext-category, support-category and snake datasets (read-only). Preflight validation on an 80,000-row dataset takes a few seconds.
