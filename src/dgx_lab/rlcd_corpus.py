# Copyright (c) 2026 Shashikanth Dhanekula
# SPDX-License-Identifier: MIT
"""Lab-authored RLCD sets that stay inside JEV's 16-option cap.

Small evals/rlcd files stay as unit-test fixtures. These generated splits are
the JEV/Laya score sets: 800 train / 100 test / 100 gold, no network.
"""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

CHOICE_LABELS = ("World", "Sports", "Business", "Sci/Tech")
SENTIMENT_LABELS = ("positive", "frustrated", "urgent", "neutral", "confused")
SPLITS = {"train": 800, "test": 100, "gold": 100}

_CHOICE_STEMS: dict[str, tuple[str, ...]] = {
    "World": (
        "Envoys met overnight to discuss a ceasefire in {place}.",
        "Voters went to the polls in {place}'s runoff election.",
        "The UN mission reported a new wave of displacement in {place}.",
        "Talks resumed after a week of border clashes near {place}.",
        "A peacekeeping convoy reached {place} after overnight shelling.",
        "Diplomats from {place} signed a temporary truce at dawn.",
        "Refugees crossed the river into {place} after the dam failed.",
        "Parliament in {place} voted to extend the state of emergency.",
        "Mediators flew to {place} after the coalition talks collapsed.",
        "Aid flights landed in {place} following the earthquake.",
    ),
    "Sports": (
        "The {team} won in extra time after a late equaliser.",
        "The qualifier set a championship record in the {event}.",
        "The visiting club took the derby on penalties against {team}.",
        "The striker scored twice in the {event} final.",
        "Injuries forced {team} to reshuffle the midfield before kickoff.",
        "The coach of {team} was sent off after arguing a handball.",
        "A last-minute try sealed the {event} for the home pack.",
        "{team} clinched the title with a clean sweep in the {event}.",
        "The underdog beat {team} in a five-set {event}.",
        "Rain delayed the {event} until {team} could finish the innings.",
    ),
    "Business": (
        "Markets rallied after the central bank in {place} held rates.",
        "The retailer cut its full-year outlook after weaker {item} sales.",
        "Bond yields fell as investors moved into safer {item} assets.",
        "The airline posted a quarterly loss after {item} costs rose.",
        "A buyout fund bid for the {item} maker headquartered in {place}.",
        "Payrolls in {place} grew faster than economists expected.",
        "The {item} exporter warned of a second-half slowdown.",
        "Shares in the {place} exchange jumped on a surprise {item} deal.",
        "Credit agencies downgraded the {item} company after the miss.",
        "Warehouse inventories of {item} piled up at the {place} port.",
    ),
    "Sci/Tech": (
        "The lab released a smaller open-weight encoder for {item} classification.",
        "Researchers published a faster kernel for the new {item} GPU.",
        "A new compiler pass cut {item} training time on the cluster.",
        "Engineers shipped a patch for the memory leak in the {item} runtime.",
        "The telescope in {place} mapped a faint {item} signal.",
        "A paper from {place} described a cheaper {item} battery cell.",
        "Developers open-sourced a tokenizer tuned for {item} logs.",
        "The satellite over {place} failed after a {item} software fault.",
        "Clinicians trialed an {item} model for early scan review.",
        "A quantum group in {place} reported a longer {item} coherence time.",
    ),
}

_SENTIMENT_STEMS: dict[str, tuple[str, ...]] = {
    "positive": (
        "Thanks, that fixed the {item} issue. We are happy with the support.",
        "The new {item} dashboard is clearer than the old one.",
        "That workaround unblocked us on {item}. Appreciate the quick reply.",
        "The engineer who joined the {item} call was excellent.",
        "Shipping {item} ahead of the {place} launch was a huge help.",
        "Your {item} guide saved us a day of trial and error.",
        "We renewed because the {item} onboarding was painless.",
        "The refund for {item} arrived faster than promised.",
    ),
    "frustrated": (
        "This is the third time I have explained the same {item} error.",
        "Your hold music looped for forty minutes about {item}.",
        "I keep getting the same bot reply and nobody picks up on {item}.",
        "The {item} ticket bounced between three queues with no owner.",
        "We were promised a {item} callback yesterday and heard nothing.",
        "Every {item} reset emails me the same broken link.",
        "Support closed the {item} case while it was still failing.",
        "I am tired of pasting the same {item} logs into this form.",
    ),
    "urgent": (
        "Production is down right now and we need someone on the {item} line.",
        "We have a board demo in an hour and {item} login is failing.",
        "Payments are failing for every customer in {place} right now.",
        "The {item} outage is blocking payroll before the {place} cutoff.",
        "Security thinks the {item} key leaked. Call us immediately.",
        "Warehouse scanners in {place} cannot read {item} barcodes today.",
        "The {item} cluster is on fire and customers cannot check out.",
        "Need a {item} hotfix before markets open in {place}.",
    ),
    "neutral": (
        "Please send the PDF of last month's {item} invoice when you can.",
        "Please add our new domain in {place} to the allow list.",
        "Could you confirm the office address in {place} for Thursday?",
        "We need the {item} usage export for the {place} audit.",
        "Please update the billing contact for the {item} account.",
        "The {item} license seats should move to the {place} team.",
        "Kindly schedule a {item} review next week, no rush.",
        "Please archive the closed {item} tickets from last quarter.",
    ),
    "confused": (
        "I am not sure whether this plan includes extra {item} seats.",
        "I cannot tell if the trial already ended or if the {item} card failed.",
        "Does the starter tier include {item} or is that only enterprise?",
        "Is {item} billed in {place} currency or in dollars?",
        "The {item} docs contradict the email about SSO.",
        "Did we already enable {item} on the {place} workspace?",
        "The invoice lists {item} twice and I cannot see why.",
        "Which region serves {item} traffic for users in {place}?",
    ),
}

_NOUL_YES: tuple[tuple[str, str], ...] = (
    (
        "The customer says the {item} arrived damaged and wants their money back.",
        "Is the customer asking for a refund?",
    ),
    (
        "The user writes: cancel my {item} subscription at the end of this month.",
        "Is this a cancellation request?",
    ),
    ("Please route this {item} invoice dispute to billing.", "Is this a billing issue?"),
    ("We were charged twice for {item}. Please refund the duplicate today.", "Is a refund requested?"),
    (
        "The ticket says: stop the recurring charge on this {item} card.",
        "Is the user asking to stop billing?",
    ),
    ("Production is down in {place} and customers cannot log in.", "Is this an outage?"),
    ("Please close the {item} account and send confirmation.", "Is this an account-closure request?"),
    ("I will cancel unless the duplicate {item} charge is reversed today.", "Is there churn risk?"),
    ("Reset the {item} password for the locked admin in {place}.", "Is this an access-recovery request?"),
    ("Escalate the {item} data-loss report to security.", "Is this a security escalation?"),
)

_NOUL_NO: tuple[tuple[str, str], ...] = (
    ("The note says the {item} meeting is optional and no reply is needed.", "Is this an urgent outage?"),
    ("Thanks, the {item} patch worked and we are back online.", "Is the service still down?"),
    ("The weather in {place} is a request for small talk.", "Is this a security incident?"),
    ("The visitor asked for {item} office hours.", "Is this a threat to cancel?"),
    ("The plant watering reminder is unrelated to {item} payments.", "Is this a refund request?"),
    ("The newsletter signup for {item} is complete.", "Is the account locked?"),
    ("The team lunch is on Friday in the {place} cafeteria.", "Is this a phishing report?"),
    ("The status page shows all green for {item}.", "Is the platform down?"),
    ("Please send stickers for the {place} meetup.", "Is this a production incident?"),
    ("The {item} docs link is bookmarked for later reading.", "Is the customer demanding a lawsuit?"),
)

_PLACES = (
    "Oslo",
    "Lisbon",
    "Nairobi",
    "Seoul",
    "Lima",
    "Accra",
    "Riga",
    "Busan",
    "Doha",
    "Cusco",
    "Bergen",
    "Split",
)
_TEAMS = (
    "home side",
    "visiting club",
    "under-21 squad",
    "coastal eleven",
    "mountain club",
    "university side",
)
_EVENTS = ("cup", "league", "relay", "open", "classic", "qualifier")
_ITEMS = (
    "fuel",
    "chip",
    "runtime",
    "invoice",
    "login",
    "battery",
    "kernel",
    "payroll",
    "satellite",
    "token",
    "checkout",
    "mailbox",
)


def _fill(template: str, rng: random.Random) -> str:
    return template.format(
        place=rng.choice(_PLACES),
        team=rng.choice(_TEAMS),
        event=rng.choice(_EVENTS),
        item=rng.choice(_ITEMS),
    )


def _choice_prompt(text: str) -> str:
    labels = ", ".join(CHOICE_LABELS)
    return f"Reply with exactly one label from: {labels}.\n\n{text}"


def _sentiment_prompt(text: str) -> str:
    labels = ", ".join(SENTIMENT_LABELS)
    return f"Reply with exactly one label from: {labels}.\n\n{text}"


def _noul_prompt(state: str, question: str) -> str:
    return f"Reply with only the probability that the answer is yes, from 0 to 1.\n\n{state} {question}"


def _record(
    dataset_id: str, task: str, split: str, index: int, reference: str, prompt: str
) -> dict[str, Any]:
    return {
        "id": f"{dataset_id}-{split}-{index}",
        "task": task,
        "split": split,
        "reference": reference,
        "messages": [{"role": "user", "content": prompt}],
    }


def _pool_choice(rng: random.Random, count: int) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    labels = list(CHOICE_LABELS)
    while len(out) < count:
        label = labels[len(out) % len(labels)]
        stem = rng.choice(_CHOICE_STEMS[label])
        text = f"{_fill(stem, rng)} Case {len(out)}."
        out.append((label, _choice_prompt(text)))
    return out


def _pool_sentiment(rng: random.Random, count: int) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    labels = list(SENTIMENT_LABELS)
    while len(out) < count:
        label = labels[len(out) % len(labels)]
        stem = rng.choice(_SENTIMENT_STEMS[label])
        text = f"{_fill(stem, rng)} Case {len(out)}."
        out.append((label, _sentiment_prompt(text)))
    return out


def _pool_noul(rng: random.Random, count: int) -> list[tuple[str, str]]:
    out: list[tuple[str, str]] = []
    while len(out) < count:
        if len(out) % 2 == 0:
            state, question = rng.choice(_NOUL_YES)
            ref = "1.000"
        else:
            state, question = rng.choice(_NOUL_NO)
            ref = "0.000"
        out.append((ref, _noul_prompt(_fill(state, rng) + f" Case {len(out)}.", question)))
    return out


def build_rows(kind: str, *, seed: int = 1) -> dict[str, list[dict[str, Any]]]:
    total = sum(SPLITS.values())
    rng = random.Random(seed)
    if kind == "rlcd-choice-large":
        pool = _pool_choice(rng, total)
        task = "categorize"
    elif kind == "rlcd-sentiment-large":
        pool = _pool_sentiment(rng, total)
        task = "categorize"
    elif kind == "rlcd-noul-large":
        pool = _pool_noul(rng, total)
        task = "probability"
    else:
        raise ValueError(f"Unknown generated RLCD set: {kind}")
    rng.shuffle(pool)
    cursor = 0
    splits: dict[str, list[dict[str, Any]]] = {}
    for name, length in SPLITS.items():
        chunk = pool[cursor : cursor + length]
        cursor += length
        splits[name] = [
            _record(kind, task, name, index, reference, prompt)
            for index, (reference, prompt) in enumerate(chunk)
        ]
    return splits


def write_splits(kind: str, dest_dir: Path, *, seed: int = 1) -> dict[str, int]:
    dest_dir.mkdir(parents=True, exist_ok=True)
    rows = build_rows(kind, seed=seed)
    counts: dict[str, int] = {}
    for name, records in rows.items():
        path = dest_dir / f"{name}.jsonl"
        path.write_text(
            "".join(json.dumps(record, ensure_ascii=False) + "\n" for record in records),
            encoding="utf-8",
        )
        counts[name] = len(records)
    return counts


def materialize_generated(source: str, dest_dir: Path) -> None:
    kind = source.split(":", 1)[1]
    if _splits_ready(dest_dir):
        return
    write_splits(kind, dest_dir)


def _splits_ready(dest_dir: Path) -> bool:
    for name, length in SPLITS.items():
        path = dest_dir / f"{name}.jsonl"
        if not path.exists():
            return False
        rows = sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())
        if rows != length:
            return False
    return True


def main() -> None:
    from dgx_lab.paths import data_root, ensure_data_layout

    lab = ensure_data_layout(data_root())
    for kind in ("rlcd-choice-large", "rlcd-noul-large", "rlcd-sentiment-large"):
        counts = write_splits(kind, lab / "datasets" / kind)
        print(f"{kind}: {counts}")


if __name__ == "__main__":
    main()
