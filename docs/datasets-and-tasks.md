# Datasets and tasks

This is the data side of the bench. The scoring rules that consume these files are in [evaluation and KPIs](evaluation-and-kpis.md). The short tour is in [the explainer](explainer.md).

## Why three files per dataset

Each public corpus is cut into three JSONL files under `~/dgx-lab/datasets/<id>/`:

| File | Role in this lab |
|------|------------------|
| `train.jsonl` | 80 examples. This is the fit set for a later LoRA/SFT run. The baseline runner also reads it to pick the majority label for categorize and route. |
| `test.jsonl` | 20 examples, disjoint from gold. Use this while you are still changing a prompt or an adapter. |
| `gold.jsonl` | 20 examples, disjoint from test. Benchmarks and Quick run score this by default. This is the number you compare across models. |

`manifest.json` next to those files records the source dataset, license, task, and row counts. A score also stores the SHA-256 of the split file on the run. Rebuilding the JSONL changes that hash, and runs scored on the old file are not comparable with runs scored on the new one.

Before a score, the lab checks the files: gold is non-empty, every row has an id, a prompt, and a reference, no reference is empty, and no example id appears in more than one split. The Datasets page shows those checks, a preview of gold prompts and references, a link to the Hugging Face dataset card, and a download of the local JSONL. Label sets also show how many gold rows carry each reference.

The slices are small on purpose: they make an end-to-end score finish in seconds and keep the data root light. They are a **pipeline fixture** drawn from real public data. A paper-style eval would use the full official splits; that is a size change in `src/dgx_lab/corpus.py`, not a different design.

Gold and test never share rows:

- SAMSum gold comes from the HF `validation` split; test comes from HF `test`.
- AG News and Banking77 take HF `test` rows 0–19 as test and rows 20–39 as gold.
- SQuAD has no public test labels, so both slices come from HF `validation`: rows 0–19 as test and rows 20–39 as gold.

## Large sets

`./scripts/build-large-datasets` keeps 100,000 rows and writes an 80/10/10 split: 80,000 train, 10,000 test, 10,000 gold. The rows are shuffled with seed 1 before the cut, so a class-sorted source does not dump one topic into train and another into gold. Gold is still the split scored by default. DBpedia draws those 100,000 rows from the full train file with sample seed 0 (the file is grouped by topic). The ticket and SQuAD sets use the first 100,000 usable rows, then the same shuffle.

| Id | Task | Source | What the model must produce |
|----|------|--------|------------------------------|
| `support-sentiment` | categorize | `Saif7800/customer_qa_dataset` (CC0) | The ticket sentiment label. |
| `support-category` | categorize | same tickets | The issue category. |
| `support-intent` | route | same tickets | The intent label. |
| `support-csat` | probability | same tickets | CSAT / 5, a probability from 0 to 1. |
| `dbpedia-14` | categorize | `fancyzhx/dbpedia_14` | One of 14 topic labels. |
| `squad-v2` | extract | `rajpurkar/squad_v2` | The answer span, or `unanswerable`. |

The four support ids share one ticket sample. The customer message is the input. The agent reply is not included in the prompt.

## Episode, instruction, and tool sets

These are generated locally (`source: generate:…`) at 80/20/20. No download. The two games are campaign sets for Quick run; the Arena page plays its own random Snake and does not read these files. Instruction checks and tool calls are scored from Quick run and Benchmarks.

| Id | Task | What the model must produce |
|----|------|------------------------------|
| `courier` | decide | One move at a time (`north`, `south`, `east`, `west`) until the courier reaches the goal. |
| `snake` | decide | One move at a time. A campaign is two pellets. A live life runs until a crash, with no step budget. |
| `instruct-checks` | instruct | A reply that satisfies every listed check (JSON, word cap, phrase, ending). |
| `tool-calls` | toolcall | One function call as JSON `{"name","arguments"}` or `name(key=value)`. |

Courier boards start 5×5 with a wall directly north of the start, so a north-only policy never arrives. Reaching a goal loads a larger map. Snake boards are 8×8 with a border wall and a pellet off the eastward ray, so an east-only policy crashes. The body starts inside the border. Eating a pellet places the next one. The reference on a game row is a path for the opening board. A live life replans after each new pellet or map.

## The four tasks

Every row is one chat-style example: `messages[0].content` is the prompt, `reference` is the known answer, `task` is the scorer to use.

| Id | Task | Public source | License | What the model must produce |
|----|------|----------------|---------|------------------------------|
| `samsum` | summarize | `knkarthick/samsum` | CC-BY-NC-4.0 | One-sentence summary of a dialogue. |
| `ag-news` | categorize | `fancyzhx/ag_news` | public, license unspecified upstream | Exactly one of World, Sports, Business, Sci/Tech. |
| `squad` | extract | `rajpurkar/squad` (`plain_text`) | CC-BY-SA-4.0 | The shortest answer span copied from the context. |
| `banking77` | route | `mteb/banking77` | CC-BY-4.0 | One banking-intent label, such as `card_arrival`. |

SAMSum is **non-commercial**. Keep these files inside the lab. SQuAD’s CC-BY-SA terms apply if you redistribute derived text. Banking77 is CC-BY-4.0.

There is also a tiny local file, `lab-smoke`, used by the vLLM serve smoke check. It is not one of the four task sets.

JEV System 1 needs small label sets (at most 16 options) and a yes/no probability set. Tiny fixtures stay in the repo for unit tests. `./scripts/lab-start` (run by `./startup.sh`) generates the score sets locally (800/100/100, no download):

| Id | Task | What the model must produce |
|----|------|------------------------------|
| `rlcd-choice` | categorize | Smoke fixture: 8/4/4 news labels. |
| `rlcd-choice-large` | categorize | 800/100/100 news labels for JEV and Laya. |
| `rlcd-noul` | probability | Smoke fixture: 8/4/4 yes/no probabilities. |
| `rlcd-noul-large` | probability | 800/100/100 yes/no probabilities. |
| `rlcd-sentiment` | categorize | Smoke fixture: 8/4/4 support tones. |
| `rlcd-sentiment-large` | categorize | 800/100/100 five-way tones. |

AG News gold is also four labels. The latency sets are downloaded from Hugging Face, not written by the lab:

| Id | Task | Source | Gold | Labels |
|----|------|--------|------|--------|
| `bitext-category` | categorize | `bitext/Bitext-customer-support-llm-chatbot-training-dataset` (CDLA-Sharing-1.0) | 8,961 | 11 support topics; test and gold exclude prompts that appear in train |
| `support-sentiment` | categorize | `Saif7800/customer_qa_dataset` (CC0) | 10,000 | 5 tones |
| `support-csat` | probability | same ticket sample | 10,000 | satisfaction as a probability |

`support-category` (21) and `support-intent` (85) are over the JEV cap of 16. `dbpedia-14` is 14 labels and fits. Build them with `./scripts/build-large-datasets`.

## Which benchmark uses which task

A **Benchmark** offers the datasets whose task fits what you chose to measure:

| What to measure | Tasks |
|---|---|
| Classification | categorize, route |
| Extraction and summaries | extract, summarize |
| Instruction following | instruct |
| Probability estimates | probability |
| Tool use | toolcall |
| Grounded answers (RAG) | rag |
| Writing quality | generate |
| Domain expertise | expert |

A dataset you add on **Datasets** shows up in the matching kind as soon as it is built. The row shapes for the judged tasks are in [lab schemas](lab-schemas.md#row-shapes).

## What a row looks like

Summarize (`samsum-gold-0`), shortened:

```json
{
  "id": "samsum-gold-0",
  "task": "summarize",
  "split": "gold",
  "source": "knkarthick/samsum",
  "license": "cc-by-nc-4.0",
  "reference": "A will go to the animal shelter tomorrow to get a puppy for her son. ...",
  "messages": [
    {"role": "user", "content": "Summarize the dialogue in one sentence.\n\nA: Hi Tom, ..."}
  ]
}
```

Categorize turns the AG News integer label into a name before it is stored. The prompt lists the four allowed labels and asks for exactly one. Extract prompts ask for a span from the passage and nothing else. Route prompts ask for the intent label only.

Rows with an empty reference are dropped at build time, so a file can be slightly under the requested length if the source row had no answer.

## How the files are built

`src/dgx_lab/corpus.py` reads the Hugging Face datasets-server rows API and writes JSONL. No company data is involved.

```bash
./scripts/build-datasets
```

That command rewrites `train.jsonl`, `test.jsonl`, `gold.jsonl`, and `manifest.json` for all four ids. Re-running it changes the bytes on disk if upstream rows move, so treat a rebuilt gold file as a new dataset version and do not compare runs scored on the old file with runs scored on the new one.

## Adding a dataset without code

Open **Datasets → Add dataset**:

1. Enter a source: `hf:<org>/<name>` (with a config name if the set has several) or `file:/abs/path.jsonl|csv|parquet`. A `file:` source must sit under the lab folder (`~/dgx-lab`) or the repo; to read from other folders, list them in `DGX_LAB_IMPORT_DIRS` (separated by `:`).
2. **Inspect.** It shows the columns, a few sample rows, and the available splits.
3. Pick the task and map columns to `text`, `label`, `context`, `question`, `answer`. Closed-label tasks can map integer labels through `label_names`.
4. Write the prompt template. `{labels}`, `{text}`, `{context}`, `{question}`, `{answer}` are filled per row, and the first sample row previews live.
5. Set `sample`, `seed`, and the train/test/gold ratios, then **Save** and **Build**. The build is a background job. The checks run when it finishes.

This writes `configs/datasets/<id>.yaml` with a `build:` block ([schema](lab-schemas.md)). The same build runs from the shell with `./scripts/build-datasets --id <id>`. Every built row keeps its raw mapped values under `fields`, so a prompt template can re-render it at run time without a rebuild. `configs/datasets/ag-news-large.yaml` is the worked example.

Built-in datasets (no `build:` block) can be rebuilt from the same page. They use their original builders.

### Quality checks

Besides schema, hashes, and empty references, `check_dataset` reports:

| Check | Fails when | Warns when |
|---|---|---|
| `contamination_train_gold`, `contamination_train_test` | more than 1% of eval prompts also appear in train, for `build:` cards | the same, for built-in sets |
| `label_skew` | never | the largest train class is more than 70% (categorize, route) |
| `prompt_length` | never | a prompt is empty or over 16,000 characters |

A failed check blocks scoring. The dataset card in the UI shows source, license, per-split sha256, and the build config.

## How a task decides “this case succeeded”

The scorer is `score_case` in `src/dgx_lab/scoring.py` (string tasks still go through `score_pair`). The pack you select has to list the dataset's task. Summarize uses `token-overlap`, categorize and route use `label-exact`, extract uses `span`, a probability from 0 to 1 uses `probability`, games use `episode`, instruction checks use `constraint`, and tool calls use `tool-call`.

| Task | Case success | Exact match | F1 |
|------|----------------|-------------|-----|
| summarize | Token F1 ≥ 0.35 | Normalized strings are equal | Word-level token F1 |
| categorize | Predicted label equals the reference | Same as success | 1 if exact, else 0 |
| route | Predicted label equals the reference | Same as success | 1 if exact, else 0 |
| extract | Exact match, or the reference string is contained in the prediction | Same as success | 1 if exact or contained, else token F1 |
| decide | Courier reaches 2 goals, or Snake eats 2 foods, inside the step budget | The action trace equals the stored opening path | 1 if the campaign target is met, else 0 |
| instruct | Every listed check passes (JSON object, word cap, phrase, ending) | Normalized strings are equal | Fraction of checks that passed |
| toolcall | Function name and arguments match | Same as success | 1 if the call matches, else 0 |

Text is lowercased, underscores become spaces, and whitespace is collapsed before those comparisons. A prediction counts as format-valid when it is non-empty after that cleanup.

Token F1 here is overlap of whitespace-separated words, not a model tokenizer. ROUGE-1 in this lab is that same unigram F1. It is stable and local. It will score a paraphrased summary lower than a summary that reuses the reference’s words.

## What you should not do with these splits

- Score `train` and then report it as the model’s quality. The model, or the baseline, has already seen that slice’s labels.
- Tune a prompt on `gold` and then quote the same `gold` number. Move the tuning to `test`, and leave `gold` for the final comparison.
- Mix cases from two datasets into one average. Report one metric block per dataset.
