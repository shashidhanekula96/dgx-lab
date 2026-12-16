# Datasets

This page covers the built-in datasets, how splits work, and how to add your own data. Every dataset is a card in `configs/datasets/`. Its files live in `~/dgx-lab/datasets/<id>/`.

## Splits

Every dataset has three JSONL files:

| Split | Use it for |
|---|---|
| `train` | Fine-tuning, and the majority label for the simple baseline |
| `test` | Trying prompts and settings while you iterate |
| `gold` | The number you report. **Benchmarks** and **Quick run** score `gold` by default. |

`test` and `gold` never share rows. A run stores the SHA-256 of the split file it scored, and rebuilding a dataset changes that hash. Runs scored before and after a rebuild are not compared with each other.

Don't tune a prompt on `gold` and then report the same `gold` score. Tune on `test`.

## Built-in datasets

**Available offline after install.** These are generated locally, with no download:

| Id | Task | Gold rows |
|---|---|---|
| `rlcd-choice-large` | categorize (news topic) | 100 |
| `rlcd-sentiment-large` | categorize (five-way tone) | 100 |
| `rlcd-noul-large` | probability (yes/no) | 100 |
| `instruct-checks` | instruct | 20 |
| `tool-calls`, `tool-calls-v2` | toolcall | 20, 40 |
| `rag-sample` | rag | 48 |
| `writing-tasks` | generate | 12 |
| `expert-sample` | expert | 24 |
| `snake`, `courier` | decide (games) | 20 |

**Downloaded from Hugging Face on request.** Build these from the **Datasets** page (**Build**), or all at once with `./scripts/build-large-datasets`:

| Id | Task | Source |
|---|---|---|
| `support-category`, `support-intent`, `support-sentiment` | categorize / route | `Saif7800/customer_qa_dataset` (CC0) |
| `support-csat` | probability | same tickets |
| `bitext-category` | categorize | `bitext/Bitext-customer-support-llm-chatbot-training-dataset` (CDLA-Sharing-1.0) |
| `dbpedia-14` | categorize | `fancyzhx/dbpedia_14` |
| `squad-v2` | extract | `rajpurkar/squad_v2` |
| `ag-news-large` | categorize | `fancyzhx/ag_news` |

The large sets keep up to 100,000 rows, shuffled with seed 1 and split 80/10/10.

`BUILD_PUBLIC=1 ./startup.sh` (or `./scripts/build-datasets`) adds small public sets: `samsum` (summarize, CC-BY-NC-4.0, non-commercial), `ag-news`, `squad` (CC-BY-SA-4.0) and `banking77` (CC-BY-4.0). Check each dataset's license before you redistribute anything derived from it.

## Add your own dataset

1. On **Datasets**, click **Add dataset**.
2. Enter a source:
   - `hf:<org>/<name>` for a Hugging Face dataset (add a config name if it has several)
   - `file:/absolute/path.jsonl` (or `.csv` or `.parquet`) for a local file. The file must be under `~/dgx-lab` or the repo; to read other folders, list them in `DGX_LAB_IMPORT_DIRS`.
3. Click **Inspect**. You see the columns, sample rows and available splits.
4. Pick the task and map your columns to `text`, `label`, `context`, `question` and `answer`. For integer labels, give `label_names`.
5. Write the prompt template. `{labels}`, `{text}`, `{context}`, `{question}` and `{answer}` are filled in for each row, with a live preview.
6. Set the sample size, seed and train/test/gold ratios, then click **Save** and **Build**.

This writes `configs/datasets/<id>.yaml` with a `build:` block. To rebuild from the shell:

```bash
./scripts/build-datasets --id <dataset-id>
```

The full `build:` schema is in [Configuration](../reference/configuration.md#dataset-cards).

## Tasks

The task decides how answers are scored and which benchmarks offer the dataset.

| Task | The model must produce | Benchmark kind |
|---|---|---|
| `categorize` | One label from a fixed list | Classification |
| `route` | One intent label | Classification |
| `extract` | A span copied from a passage | Extraction and summaries |
| `summarize` | A short summary | Extraction and summaries |
| `probability` | A number from 0 to 1 | Probability estimates |
| `instruct` | A reply that passes every listed check | Instruction following |
| `toolcall` | One function call as JSON | Tool use |
| `rag` | An answer grounded in given context | Grounded answers (RAG) |
| `generate` | Free-form writing | Writing quality |
| `expert` | Answers to domain questions | Domain expertise |
| `decide` | One move at a time in a game | Quick run and Arena |

How each task is scored is in [Metrics](../reference/metrics.md).

## Quality checks

The lab checks every dataset before it scores it. A failed check blocks scoring. The **Datasets** page shows the results.

| Check | Fails when | Warns when |
|---|---|---|
| Schema | gold is empty, or a row has no id, prompt or reference | |
| Split overlap | an example id appears in more than one split | |
| Contamination | more than 1% of test or gold prompts also appear in train (datasets you add) | the same, for built-in sets |
| Label skew | | the largest train class is over 70% (categorize, route) |
| Prompt length | | a prompt is empty or over 16,000 characters |

## Row format

Each line in a split file is one example:

```json
{
  "id": "my-set-gold-0",
  "task": "categorize",
  "split": "gold",
  "reference": "Sports",
  "messages": [{"role": "user", "content": "Reply with one category from: World, Sports, Business, Sci/Tech.\n\n..."}],
  "fields": {"text": "...", "label": "Sports"}
}
```

`reference` is the known answer. `fields` keeps the raw column values, so a prompt template can re-render the row at run time without a rebuild. Row shapes for judged tasks (RAG, writing, expertise) are in [Schemas](../reference/schemas.md#row-shapes).
