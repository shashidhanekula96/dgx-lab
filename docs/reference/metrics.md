# Metrics reference

This page lists how each task is scored, what each metric means, and the default targets. Scorers are defined in `configs/libraries/`, and targets in `configs/kpis/tasks.yaml`.

## Scorers

| Scorer | Tasks | Primary metric | Also reports |
|---|---|---|---|
| `label-exact` | categorize, route | `accuracy` | `macro_f1`, per-class precision and recall, confusion counts |
| `span` | extract | `mean_f1` | `exact_match` |
| `token-overlap` | summarize | `mean_f1` | `rouge1` |
| `probability` | probability | `one_minus_brier` | `brier`, `mean_abs_error` |
| `constraint` | instruct | `success_rate` | `instruction_accuracy` |
| `tool-call` | toolcall | `exact_match` | `name_accuracy`, `arg_accuracy`, `call_f1`, `irrelevance_accuracy` |
| `rag` | rag (judged) | `faithfulness` | `answer_relevancy`, `context_precision`, `context_recall`, `answer_correctness` |
| `gen-rubric` | generate (judged) | `rubric_mean` | `win_rate`, `checks_pass_rate` |
| `expert-mcq` | expert | `accuracy` | |
| `expert-judge` | expert (judged) | `judge_score_mean` | `judge_pass_rate` |
| `judge` | summarize, extract (opt-in) | `judge_score_mean` | `judge_pass_rate`, `judge_format_rate` |
| `episode` | decide (games) | `success_rate` | `mean_return`, `crash_rate`, `invalid_action_rate`, `mean_survival_steps`, decision latency |

## When a row counts as correct

| Task | Correct when |
|---|---|
| categorize, route | The predicted label equals the reference |
| extract | Exact match, or the reference appears inside the prediction |
| summarize | Token F1 against the reference is at least 0.35 |
| probability | Scored by squared error. No pass/fail per row. |
| instruct | Every listed check passes (JSON, word limit, phrase, ending) |
| toolcall | Function name and arguments match |
| decide | The game target is reached within the step budget |

Before comparing, text is lowercased, underscores become spaces, and whitespace is collapsed. Token F1 counts overlapping words. It doesn't use a model tokenizer, so a paraphrased summary scores lower than one that reuses the reference's words.

## Metrics on every run

| Metric | Meaning |
|---|---|
| `success_rate` | Share of rows that are correct, by the task's rule above |
| `exact_match` | Share of exact matches (or contained, for extract) |
| `mean_f1` | Mean per-row F1. 1 or 0 for labels, token F1 for text. |
| `format_validity_rate` | Share of non-empty answers |
| `mean_latency_ms`, `p50`/`p95` | Time per answer |
| `tokens_per_second` | Only when the server reports token counts |
| `n` | Rows scored |

Every run also reports a bootstrap confidence interval on the primary metric (seed 0).

**Efficiency**, when the GPU can be read: `energy_j`, `mean_power_w`, `j_per_1k_tokens`, `peak_mem_gb`, and `load_s` (model load time). These are device-wide readings. On unified-memory GPUs some of them may be empty.

## Targets

A run applies only the targets its scorer lists. If every applied target passes, the status is `passed`. Otherwise it is `failed_kpi`.

| Target | Default |
|---|---|
| `success_rate` | ≥ 0.50 |
| `exact_match` | ≥ 0.35 |
| `mean_f1` | ≥ 0.35 |
| `format_validity_rate` | ≥ 0.90 |
| `mean_latency_ms` | ≤ 30,000 |
| `one_minus_brier` | ≥ 0.99 |
| `instruction_accuracy` | ≥ 0.50 |
| `name_accuracy` | ≥ 0.60 |
| `judge_score_mean` | ≥ 0.60 |
| `judge_pass_rate` | ≥ 0.50 |
| `judge_format_rate` | ≥ 0.90 |
| `faithfulness` | ≥ 0.80 |
| `answer_relevancy` | ≥ 0.60 |
| `answer_correctness` | ≥ 0.50 |
| `rubric_mean` | ≥ 0.60 |
| `win_rate` | ≥ 0.40 |
| `mean_return` | ≥ 0.50 |
| `invalid_action_rate` | ≤ 0.15 |

To change a bar for your lab, edit `configs/kpis/tasks.yaml`.

How to read a failure: a perfect-answer run should pass every target. A simple baseline usually fails the quality targets but passes format and latency. A failed `format_validity_rate` means the model returned nothing. A failed `success_rate` means it answered, but wrongly.
