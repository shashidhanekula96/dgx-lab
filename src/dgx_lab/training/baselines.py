"""What a simple model scores on a run's validation rows, so a fine-tune's accuracy has something to beat.

Two CPU baselines for closed-label tasks, learned from the run's own training rows: always guessing the most common
label, and a bag-of-words multinomial naive Bayes (add-one smoothing; words unseen in training are ignored). Words in
every training prompt (the instruction and its label list) say nothing about the label, so they are skipped.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from functools import lru_cache
from typing import Any

from dgx_lab.training.data import row_label, row_prompt

MAX_TRAIN_ROWS = 20_000  # naive Bayes learns from at most this many training rows, so preflight stays quick
_WORD = re.compile(r"\w+")


@lru_cache(maxsize=1 << 17)
def words(text: str) -> tuple[str, ...]:
    """Lowercase word tokens of a prompt."""
    return tuple(_WORD.findall(text.lower()))


def baselines(train: list[dict[str, Any]], val: list[dict[str, Any]]) -> dict[str, Any] | None:
    """``{majority, naive_bayes, n_train, n_val}`` accuracies on ``val``; None without rows on both sides.

    ``train`` is already shuffled by the run's seed, so its first rows are a fixed random sample.
    """
    sample = train[:MAX_TRAIN_ROWS]
    if not sample or not val:
        return None
    labels = [row_label(row) for row in sample]
    docs = [words(row_prompt(row)) for row in sample]
    classes = sorted(set(labels))
    doc_counts = Counter(labels)
    majority = min(classes, key=lambda name: (-doc_counts[name], name))
    seen_in = Counter(word for doc in docs for word in set(doc))
    skip = {word for word, n in seen_in.items() if n == len(docs)}
    counts = {name: Counter() for name in classes}
    for label, doc in zip(labels, docs, strict=True):
        counts[label].update(word for word in doc if word not in skip)
    vocab = set(seen_in) - skip
    # log P(word | class) per word as one row of len(classes) numbers, so a prompt's score is a column sum.
    denom = [math.log(sum(counts[name].values()) + len(vocab)) for name in classes]
    table = {
        word: tuple(math.log(counts[name][word] + 1) - d for name, d in zip(classes, denom, strict=True))
        for word in vocab
    }
    prior = tuple(math.log(doc_counts[name] / len(sample)) for name in classes)
    right_nb = right_majority = 0
    for row in val:
        truth = row_label(row)
        right_majority += truth == majority
        columns = [table[word] for word in words(row_prompt(row)) if word in table]
        scores = (
            [p + sum(col) for p, col in zip(prior, zip(*columns, strict=True), strict=True)]
            if columns
            else list(prior)
        )
        right_nb += classes[max(range(len(classes)), key=scores.__getitem__)] == truth
    return {
        "majority": round(right_majority / len(val), 4),
        "naive_bayes": round(right_nb / len(val), 4),
        "n_train": len(sample),
        "n_val": len(val),
    }
