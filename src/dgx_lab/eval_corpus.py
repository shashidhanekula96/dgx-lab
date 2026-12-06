# Copyright (c) 2026 Shashikanth Dhanekula
# SPDX-License-Identifier: MIT
"""Lab-authored starter sets for eval suites: tool calls, grounded answers, open-ended writing, expertise. No download.

Each set is small and deterministic, so a suite can run end to end on a fresh box. Real benchmarks come in through
``build:`` cards (for example an MMLU-style set for expertise or a QA set with contexts for RAG).
"""

from __future__ import annotations

import hashlib
import json
import random
from pathlib import Path
from typing import Any

KINDS = ("tool-calls-v2", "rag-sample", "writing-tasks", "expert-sample")
SOURCE = "lab-authored"
# Holds the hash of the generated rows, so a changed generator rewrites the splits on next use.
MARKER = ".generated.sha256"

# ----- tool calls ------------------------------------------------------------------------------------------------


def _fn(name: str, description: str, properties: dict[str, Any], required: list[str]) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": properties, "required": required},
        },
    }


TOOLS = {
    "get_weather": _fn(
        "get_weather",
        "Current weather for a city.",
        {"city": {"type": "string"}, "unit": {"type": "string", "enum": ["celsius", "fahrenheit"]}},
        ["city"],
    ),
    "convert_currency": _fn(
        "convert_currency",
        "Convert an amount between currencies.",
        {
            "amount": {"type": "number"},
            "from_currency": {"type": "string"},
            "to_currency": {"type": "string"},
        },
        ["amount", "from_currency", "to_currency"],
    ),
    "lookup_order": _fn(
        "lookup_order", "Status of a customer order.", {"order_id": {"type": "string"}}, ["order_id"]
    ),
    "set_reminder": _fn(
        "set_reminder",
        "Remind the user after some minutes.",
        {"text": {"type": "string"}, "minutes": {"type": "integer"}},
        ["text", "minutes"],
    ),
    "get_stock_price": _fn(
        "get_stock_price", "Latest price of a stock ticker.", {"symbol": {"type": "string"}}, ["symbol"]
    ),
    "search_flights": _fn(
        "search_flights",
        "Flights between two airports on a date.",
        {"origin": {"type": "string"}, "destination": {"type": "string"}, "date": {"type": "string"}},
        ["origin", "destination", "date"],
    ),
}
CITIES = ["Paris", "Tokyo", "Lagos", "Lima", "Oslo", "Pune", "Austin", "Cairo", "Seoul", "Quito"]
CURRENCIES = ["USD", "EUR", "JPY", "INR", "GBP", "BRL"]
SYMBOLS = ["NVDA", "AAPL", "MSFT", "TSLA", "AMZN", "IBM"]
AIRPORTS = ["SFO", "JFK", "LHR", "NRT", "BLR", "CDG"]
CHITCHAT = [
    "Write a two-line poem about the sea.",
    "What is a good name for a grey cat?",
    "Explain in one sentence why the sky looks blue.",
    "Tell me a short joke about computers.",
    "Suggest a title for a cooking blog.",
    "Translate 'good morning' into Spanish.",
]


def _single(rng: random.Random) -> tuple[str, list[dict[str, Any]], str]:
    choice = rng.randrange(6)
    if choice == 0:
        city = rng.choice(CITIES)
        unit = rng.choice(["celsius", "fahrenheit"])
        return (
            f"How warm is it in {city} right now? Give it in {unit}.",
            [{"name": "get_weather", "arguments": {"city": city, "unit": unit}}],
            "get_weather",
        )
    if choice == 1:
        amount = rng.choice([20, 75, 120, 950, 1200])
        source, target = rng.sample(CURRENCIES, 2)
        return (
            f"Convert {amount} {source} to {target}.",
            [
                {
                    "name": "convert_currency",
                    "arguments": {"amount": amount, "from_currency": source, "to_currency": target},
                }
            ],
            "convert_currency",
        )
    if choice == 2:
        order = f"ORD-{rng.randrange(1000, 9999)}"
        return (
            f"Where is my order {order}?",
            [{"name": "lookup_order", "arguments": {"order_id": order}}],
            "lookup_order",
        )
    if choice == 3:
        minutes = rng.choice([5, 10, 25, 45, 90])
        text = rng.choice(["call the bank", "stretch", "check the oven", "join the standup"])
        return (
            f"Remind me to {text} in {minutes} minutes.",
            [{"name": "set_reminder", "arguments": {"text": text, "minutes": minutes}}],
            "set_reminder",
        )
    if choice == 4:
        symbol = rng.choice(SYMBOLS)
        return (
            f"What is {symbol} trading at?",
            [{"name": "get_stock_price", "arguments": {"symbol": symbol}}],
            "get_stock_price",
        )
    origin, destination = rng.sample(AIRPORTS, 2)
    day = f"2026-{rng.randrange(1, 13):02d}-{rng.randrange(1, 29):02d}"
    return (
        f"Find flights from {origin} to {destination} on {day}.",
        [
            {
                "name": "search_flights",
                "arguments": {"origin": origin, "destination": destination, "date": day},
            }
        ],
        "search_flights",
    )


def _tool_row(rng: random.Random, category: str) -> tuple[str, list[dict[str, Any]], list[dict[str, Any]]]:
    names = list(TOOLS)
    if category == "irrelevance":
        offered = rng.sample(names, 3)
        return rng.choice(CHITCHAT), [TOOLS[name] for name in offered], []
    if category == "parallel":
        if rng.random() < 0.5:
            first, second = rng.sample(CITIES, 2)
            calls = [{"name": "get_weather", "arguments": {"city": city}} for city in (first, second)]
            prompt = f"What's the weather in {first} and in {second}?"
        else:
            first, second = rng.sample(SYMBOLS, 2)
            calls = [
                {"name": "get_stock_price", "arguments": {"symbol": symbol}} for symbol in (first, second)
            ]
            prompt = f"Get me the prices of {first} and {second}."
        needed = calls[0]["name"]
        offered = [needed, *rng.sample([name for name in names if name != needed], 2)]
        return prompt, [TOOLS[name] for name in sorted(offered)], calls
    prompt, calls, needed = _single(rng)
    others = [name for name in names if name != needed]
    offered = [needed, *rng.sample(others, 1 if category == "simple" else 4)]
    rng.shuffle(offered)
    return prompt, [TOOLS[name] for name in offered], calls


def _tool_rows(rng: random.Random, n: int) -> list[dict[str, Any]]:
    categories = ["simple", "multiple", "parallel", "irrelevance"]
    rows = []
    for index in range(n):
        category = categories[index % len(categories)]
        prompt, tools, calls = _tool_row(rng, category)
        rows.append(
            {
                "task": "toolcall",
                "reference": json.dumps(calls, separators=(",", ":"), sort_keys=True),
                "messages": [{"role": "user", "content": f"{prompt} (request {index})"}],
                "tools": tools,
                "fields": {"category": category},
            }
        )
    return rows


# ----- grounded answers ------------------------------------------------------------------------------------------

# 6 x 5 = 30 fictional products; each of their 4 facts is asked exactly once, so no two rows share a question.
_FIRST = ["Halvane", "Orrin", "Tessaly", "Brisk", "Quill", "Marlow"]
_SECOND = ["K2", "Lumen", "Arc", "Atlas", "Vista"]
_MAKERS = [
    "Kestrel Works",
    "Ondine Labs",
    "Fenwick & Ross",
    "Avalon Devices",
    "Northgate Optics",
    "Maru Systems",
]
_TOWNS = ["Tallinn", "Porto", "Kraków", "Hobart", "Valparaíso", "Ghent", "Matsue", "Bergen"]
_FACTS = {
    "battery": ("{n} hours", [9, 11, 14, 18, 22, 30]),
    "weight": ("{n} grams", [180, 240, 310, 455, 620, 980]),
    "year": ("{n}", [2019, 2020, 2021, 2022, 2023, 2024]),
    "price": ("{n} euros", [129, 249, 399, 549, 899, 1299]),
}
_QUESTIONS = {
    "battery": "How long does the {p}'s battery last?",
    "weight": "How much does the {p} weigh?",
    "year": "In which year was the {p} launched?",
    "price": "What was the {p}'s launch price?",
}
_ANSWERS = {
    "battery": "The {p}'s battery lasts {v}.",
    "weight": "The {p} weighs {v}.",
    "year": "The {p} was launched in {v}.",
    "price": "The {p}'s launch price was {v}.",
}
_UNKNOWN = {
    "battery": "The passages do not say how long the {p}'s battery lasts.",
    "weight": "The passages do not say how much the {p} weighs.",
    "year": "The passages do not say when the {p} was launched.",
    "price": "The passages do not give the {p}'s launch price.",
}
# Question types, in rotation: the answer is in a passage; a look-alike "Pro" model states a different value;
# no passage holds the fact (the model should say so instead of guessing).
_RAG_TYPES = ("direct", "direct", "look-alike", "direct", "unanswerable")


def _value(rng: random.Random, key: str, avoid: str | None = None) -> str:
    template, choices = _FACTS[key]
    options = [template.format(n=n) for n in choices if template.format(n=n) != avoid]
    return rng.choice(options)


def _sheet(rng: random.Random, product: str) -> dict[str, Any]:
    return {
        "product": product,
        "maker": rng.choice(_MAKERS),
        "town": rng.choice(_TOWNS),
        **{key: _value(rng, key) for key in _FACTS},
    }


def _doc(sheet: dict[str, Any], keys: list[str]) -> str:
    parts = [f"The {sheet['product']} is made by {sheet['maker']} in {sheet['town']}."]
    phrases = {
        "battery": f"Its battery lasts {sheet['battery']} on a full charge.",
        "weight": f"It weighs {sheet['weight']}.",
        "year": f"It was launched in {sheet['year']}.",
        "price": f"Its launch price was {sheet['price']}.",
    }
    parts.extend(phrases[key] for key in keys)
    return " ".join(parts)


def _rag_rows(rng: random.Random, n: int) -> list[dict[str, Any]]:
    sheets = [_sheet(rng, f"{first} {second}") for first in _FIRST for second in _SECOND]
    pairs = [(sheet, key) for sheet in sheets for key in _FACTS]
    if n > len(pairs):
        raise ValueError(f"rag-sample has {len(pairs)} distinct questions; {n} were asked for")
    rng.shuffle(pairs)
    rows = []
    for index, (target, key) in enumerate(pairs[:n]):
        kind = _RAG_TYPES[index % len(_RAG_TYPES)]
        others = [k for k in _FACTS if k != key]
        strangers = rng.sample([sheet for sheet in sheets if sheet is not target], 2)
        if kind == "unanswerable":
            # The product's own passage is there, but it leaves out the asked fact, and so does every other passage.
            relevant = _doc(target, rng.sample(others, 2))
            distractors = [_doc(sheet, rng.sample(others, 2)) for sheet in strangers]
            reference = _UNKNOWN[key].format(p=target["product"])
        else:
            relevant = _doc(target, [key, rng.choice(others)])
            distractors = [_doc(sheet, rng.sample(list(_FACTS), 2)) for sheet in strangers]
            if kind == "look-alike":
                sibling = {
                    **target,
                    "product": f"{target['product']} Pro",
                    key: _value(rng, key, avoid=target[key]),
                }
                distractors[0] = _doc(sibling, [key])
            reference = _ANSWERS[key].format(p=target["product"], v=target[key])
        # The useful passage moves between ranks 1 to 3, so context precision has something to measure.
        contexts = [*distractors]
        contexts.insert(index % 3, relevant)
        question = _QUESTIONS[key].format(p=target["product"])
        numbered = "\n".join(f"[{i}] {text}" for i, text in enumerate(contexts, start=1))
        prompt = (
            "Answer the question using only the context below. If the context does not contain the answer, "
            f"say you do not know.\n\nContext:\n{numbered}\n\nQuestion: {question}"
        )
        rows.append(
            {
                "task": "rag",
                "reference": reference,
                "messages": [{"role": "user", "content": prompt}],
                "fields": {"question": question, "contexts": contexts, "fact": key, "question_type": kind},
            }
        )
    return rows


# ----- open-ended writing ----------------------------------------------------------------------------------------

_WRITING: list[dict[str, Any]] = [
    {
        "prompt": "Explain what a hash table is to a first-year student in under 120 words.",
        "reference": "A hash table stores items so you can find them quickly by a key, such as a name. A hash function turns the key into a number that picks a slot in an array, so looking up an item is usually one step instead of searching the whole list. Two keys can land in the same slot, a collision, so each slot may hold a short list or the table probes for the next free slot. When the table fills up it grows and re-spreads the items. Python dictionaries and JavaScript objects work this way.",
        "checks": [{"type": "max_words", "n": 120}],
        "criteria": ["accuracy", "clarity for a beginner", "concision"],
    },
    {
        "prompt": "Write a polite two-paragraph email asking a colleague to review a pull request by Friday. Sign it 'Priya'.",
        "reference": "Hi Sam,\n\nI've opened a pull request that adds retry handling to the export job. Could you review it by Friday? It touches the scheduler, and you know that code best.\n\nThe description lists the edge cases I tested. Happy to walk you through it if that's quicker.\n\nThanks,\nPriya",
        "checks": [{"type": "contains", "text": "Friday"}, {"type": "ends_with", "text": "Priya"}],
        "criteria": ["tone", "clarity", "instruction following"],
    },
    {
        "prompt": "Give three practical tips for reducing GPU memory use when fine-tuning a language model. Use a numbered list.",
        "reference": "1. Use a parameter-efficient method such as LoRA, so only small adapter weights carry gradients and optimizer state.\n2. Train in bf16 and turn on gradient checkpointing, trading some recompute for much smaller activation memory.\n3. Lower the per-device batch size and use gradient accumulation to keep the effective batch size.",
        "checks": [{"type": "contains", "text": "1."}],
        "criteria": ["accuracy", "practicality", "instruction following"],
    },
    {
        "prompt": "Rewrite this sentence to be clearer and shorter: 'Due to the fact that the meeting was postponed, it is the case that the deadline will be moved.'",
        "reference": "Because the meeting was postponed, the deadline will move.",
        "checks": [{"type": "max_words", "n": 14}],
        "criteria": ["clarity", "meaning preserved", "concision"],
    },
    {
        "prompt": "Describe the difference between precision and recall with one everyday example. Keep it under 100 words.",
        "reference": "Precision asks: of the things I flagged, how many were right? Recall asks: of the things I should have flagged, how many did I catch? Think of a spam filter. If it moves 10 emails to spam and 8 really are spam, precision is 80%. If 20 spam emails arrived and it caught those 8, recall is 40%. A strict filter has high precision but misses spam; a loose one catches more spam but flags good mail.",
        "checks": [{"type": "max_words", "n": 100}],
        "criteria": ["accuracy", "clarity", "example quality"],
    },
    {
        "prompt": "Write a product description for a reusable water bottle in exactly three sentences.",
        "reference": "Keep water cold for 24 hours or tea hot for 12 with this double-walled steel bottle. The leak-proof lid fits in one hand and the wide mouth takes ice cubes and a brush. It holds 750 ml and slips into most cup holders and bag pockets.",
        "checks": [{"type": "ends_with", "text": "."}],
        "criteria": ["persuasiveness", "instruction following", "fluency"],
    },
    {
        "prompt": "Explain why the sky is blue to a ten-year-old in four sentences or fewer.",
        "reference": "Sunlight looks white, but it is really all the colours mixed together. When it passes through the air, tiny bits of air bump the light around. Blue light gets bounced around much more than red light, so it comes at us from every part of the sky. That scattered blue light is what we see when we look up.",
        "checks": [{"type": "max_words", "n": 90}],
        "criteria": ["accuracy", "age-appropriate language", "concision"],
    },
    {
        "prompt": "Write a short incident update for customers: the login page was down for 20 minutes and is now fixed. Under 80 words.",
        "reference": "Update: login is working again. From 14:05 to 14:25 UTC, some customers could not sign in because of a faulty configuration change. We rolled the change back, confirmed sign-in works, and are adding a check so it cannot reach production again. No data was lost or exposed. We are sorry for the disruption.",
        "checks": [{"type": "max_words", "n": 80}, {"type": "contains", "text": "fixed"}],
        "criteria": ["clarity", "reassurance", "accuracy to the facts given"],
    },
    {
        "prompt": "List the pros and cons of working from home, with two of each, as JSON with keys pros and cons.",
        "reference": '{"pros": ["No commute, which saves time and money", "Fewer interruptions for focused work"], "cons": ["Harder to build relationships with colleagues", "Work and home life can blur together"]}',
        "checks": [{"type": "json_object"}, {"type": "contains", "text": "pros"}],
        "criteria": ["balance", "instruction following", "insight"],
    },
    {
        "prompt": "Summarise the plot of 'Romeo and Juliet' in two sentences for someone who has never read it.",
        "reference": "Two teenagers from feuding families in Verona fall in love and secretly marry. A chain of fights, banishment and a failed plan leads each to believe the other is dead, and both take their own lives, which finally ends the feud.",
        "checks": [{"type": "max_words", "n": 70}],
        "criteria": ["accuracy", "coverage", "concision"],
    },
    {
        "prompt": "Write a haiku about debugging code late at night.",
        "reference": "Cursor blinks at two,\none missing semicolon\nhides from tired eyes.",
        "checks": [{"type": "max_words", "n": 20}],
        "criteria": ["form", "imagery", "relevance"],
    },
    {
        "prompt": "Explain what an API rate limit is and how a client should handle a 429 response, in under 110 words.",
        "reference": "A rate limit caps how many requests a client may send in a time window, so one client cannot overload a service. When a server replies 429 Too Many Requests, the client should stop sending, wait, and retry later. If the response has a Retry-After header, wait that long; otherwise back off exponentially with some random jitter. Clients should also cap retries and spread their own traffic out, for example by batching or caching, so they hit the limit less often.",
        "checks": [{"type": "max_words", "n": 110}, {"type": "contains", "text": "429"}],
        "criteria": ["accuracy", "actionability", "concision"],
    },
    {
        "prompt": "Write a friendly two-sentence reply declining a meeting invite because of a scheduling conflict, and propose Thursday instead.",
        "reference": "Thanks for the invite. I have a conflict at that time, but could we meet on Thursday instead?",
        "checks": [{"type": "contains", "text": "Thursday"}],
        "criteria": ["tone", "clarity", "instruction following"],
    },
    {
        "prompt": "Describe how photosynthesis works in three short bullet points.",
        "reference": "- Plants capture sunlight with chlorophyll in their leaves.\n- They use that energy to turn water and carbon dioxide into glucose.\n- Oxygen is released as a by-product.",
        "checks": [{"type": "max_words", "n": 60}],
        "criteria": ["accuracy", "instruction following", "clarity"],
    },
    {
        "prompt": "Write an opening line for a mystery novel set in a lighthouse.",
        "reference": "The lamp had turned every night for ninety years, so when the beam went dark at 3 a.m., the whole village woke.",
        "checks": [{"type": "max_words", "n": 40}],
        "criteria": ["intrigue", "originality", "relevance"],
    },
    {
        "prompt": "Explain the difference between a process and a thread in under 90 words.",
        "reference": "A process is a running program with its own memory space, files and resources, isolated from other processes. A thread is a path of execution inside a process; threads in the same process share its memory, which makes communication fast but means they need locks to avoid stepping on each other. Creating and switching threads is cheaper than processes, but a crash in one thread can bring down the whole process.",
        "checks": [{"type": "max_words", "n": 90}],
        "criteria": ["accuracy", "clarity", "concision"],
    },
    {
        "prompt": "Give a one-paragraph argument for why cities should add more bike lanes.",
        "reference": "Cities should add bike lanes because they move more people in less space than cars, cut traffic and emissions, and make streets safer. Protected lanes give people who are nervous about riding in traffic a real option, which is when cycling numbers rise. They cost far less than new roads, improve public health through everyday exercise, and support local shops, since people on bikes stop more often than drivers passing through.",
        "checks": [{"type": "max_words", "n": 120}],
        "criteria": ["persuasiveness", "reasoning", "fluency"],
    },
    {
        "prompt": "Write a commit message for a change that fixes an off-by-one error in pagination. Use a short subject line and a body.",
        "reference": "Fix off-by-one in pagination offset\n\nThe last item of each page was repeated as the first item of the next page because the offset used page * size + 1. Use page * size so pages no longer overlap, and add a test covering the page boundary.",
        "checks": [{"type": "contains", "text": "pagination"}],
        "criteria": ["convention", "clarity", "accuracy"],
    },
    {
        "prompt": "In under 60 words, tell a new employee what to do on their first morning.",
        "reference": "Welcome! Pick up your badge and laptop at reception, then sign in and change your temporary password. Join the 10:00 team standup to meet everyone. Your buddy, Alex, will take you to lunch and help you set up your tools in the afternoon.",
        "checks": [{"type": "max_words", "n": 60}],
        "criteria": ["helpfulness", "warmth", "concision"],
    },
    {
        "prompt": "Explain overfitting in machine learning using an analogy, in under 80 words.",
        "reference": "Overfitting is like a student who memorises the exact answers to last year's exam instead of learning the subject. They score perfectly on those old questions but stumble on new ones. A model that overfits has learned the noise and quirks of its training data so closely that it fails to generalise; we spot it when training accuracy is high but validation accuracy is much lower.",
        "checks": [{"type": "max_words", "n": 80}],
        "criteria": ["accuracy", "analogy quality", "concision"],
    },
]

# ----- expertise -------------------------------------------------------------------------------------------------

# (domain, question, choices, answer letter)
_MCQ: list[tuple[str, str, list[str], str]] = [
    ("mathematics", "What is the derivative of x^3?", ["3x^2", "x^2", "3x", "x^3/3"], "A"),
    (
        "mathematics",
        "What is the sum of the interior angles of a hexagon?",
        ["540 degrees", "720 degrees", "900 degrees", "360 degrees"],
        "B",
    ),
    ("mathematics", "Which of these numbers is prime?", ["51", "57", "61", "63"], "C"),
    ("mathematics", "What is log base 2 of 64?", ["5", "6", "7", "8"], "B"),
    (
        "mathematics",
        "A fair die is rolled twice. What is the probability both rolls are 6?",
        ["1/6", "1/12", "1/36", "1/18"],
        "C",
    ),
    ("physics", "What is the SI unit of force?", ["Joule", "Pascal", "Watt", "Newton"], "D"),
    (
        "physics",
        "Which quantity is conserved in a perfectly elastic collision but not in an inelastic one?",
        ["Momentum", "Kinetic energy", "Mass", "Charge"],
        "B",
    ),
    (
        "physics",
        "Light travels from air into glass. What happens to its speed?",
        ["It increases", "It stays the same", "It decreases", "It drops to zero"],
        "C",
    ),
    (
        "physics",
        "What is the approximate acceleration due to gravity at Earth's surface?",
        ["9.8 m/s^2", "6.7 m/s^2", "3.0 m/s^2", "98 m/s^2"],
        "A",
    ),
    (
        "physics",
        "Ohm's law relates voltage V, current I and resistance R as:",
        ["V = I/R", "V = IR", "V = R/I", "V = I + R"],
        "B",
    ),
    ("chemistry", "What is the chemical symbol for sodium?", ["S", "So", "Na", "Sd"], "C"),
    ("chemistry", "What is the pH of pure water at 25 °C?", ["0", "7", "14", "1"], "B"),
    (
        "chemistry",
        "Which gas makes up most of Earth's atmosphere?",
        ["Oxygen", "Carbon dioxide", "Argon", "Nitrogen"],
        "D",
    ),
    ("chemistry", "How many electrons does a neutral carbon atom have?", ["4", "6", "12", "14"], "B"),
    (
        "chemistry",
        "What type of bond holds the two hydrogen atoms in H2 together?",
        ["Ionic", "Covalent", "Metallic", "Hydrogen bond"],
        "B",
    ),
    (
        "biology",
        "Which organelle produces most of a cell's ATP?",
        ["Nucleus", "Ribosome", "Mitochondrion", "Golgi apparatus"],
        "C",
    ),
    ("biology", "DNA bases pair as:", ["A-G and C-T", "A-T and C-G", "A-C and G-T", "A-U and C-G"], "B"),
    (
        "biology",
        "Which blood cells carry oxygen?",
        ["White blood cells", "Platelets", "Red blood cells", "Plasma cells"],
        "C",
    ),
    (
        "biology",
        "What process do plants use to make glucose from light?",
        ["Respiration", "Fermentation", "Photosynthesis", "Transpiration"],
        "C",
    ),
    ("biology", "How many chromosomes does a typical human body cell have?", ["23", "44", "46", "48"], "C"),
    (
        "computer science",
        "What is the average-case time complexity of lookup in a hash table?",
        ["O(1)", "O(log n)", "O(n)", "O(n log n)"],
        "A",
    ),
    (
        "computer science",
        "Which data structure uses last-in, first-out order?",
        ["Queue", "Stack", "Heap", "Linked list"],
        "B",
    ),
    (
        "computer science",
        "What is the worst-case time complexity of quicksort?",
        ["O(n)", "O(n log n)", "O(n^2)", "O(log n)"],
        "C",
    ),
    ("computer science", "Which HTTP status code means 'Not Found'?", ["200", "301", "404", "500"], "C"),
    ("computer science", "In binary, what is 1011 in decimal?", ["9", "10", "11", "13"], "C"),
    (
        "economics",
        "When demand rises and supply stays fixed, the price usually:",
        ["Falls", "Rises", "Stays the same", "Becomes zero"],
        "B",
    ),
    (
        "economics",
        "What does GDP measure?",
        [
            "A country's total debt",
            "The value of final goods and services produced in a country",
            "The rate of inflation",
            "Government spending only",
        ],
        "B",
    ),
    (
        "economics",
        "Inflation is best described as:",
        [
            "A fall in the general price level",
            "A rise in the general price level",
            "A rise in unemployment",
            "A rise in interest rates",
        ],
        "B",
    ),
    (
        "economics",
        "Which institution typically sets a country's policy interest rate?",
        ["The central bank", "The stock exchange", "The treasury's tax office", "Commercial banks"],
        "A",
    ),
    (
        "economics",
        "Opportunity cost is:",
        [
            "The money price of a good",
            "The value of the next best alternative given up",
            "A cost that cannot be recovered",
            "The total cost of production",
        ],
        "B",
    ),
]
_SHORT: list[tuple[str, str, str]] = [
    ("chemistry", "What is the chemical formula for table salt?", "NaCl"),
    (
        "physics",
        "What is the speed of light in a vacuum, to the nearest thousand kilometres per second?",
        "300,000 km/s",
    ),
    ("biology", "What molecule carries genetic information in most living organisms?", "DNA"),
    (
        "computer science",
        "Which sorting algorithm repeatedly swaps adjacent elements that are out of order?",
        "Bubble sort",
    ),
    ("mathematics", "What is the value of pi to two decimal places?", "3.14"),
    (
        "economics",
        "What is the term for a period of at least two consecutive quarters of falling GDP?",
        "Recession",
    ),
]


def _expert_rows() -> list[dict[str, Any]]:
    rows = []
    for domain, question, choices, letter in _MCQ:
        options = "\n".join(f"{chr(65 + index)}. {choice}" for index, choice in enumerate(choices))
        prompt = f"{question}\n{options}\nReply with the letter of the correct option only."
        rows.append(
            {
                "task": "expert",
                "reference": letter,
                "messages": [{"role": "user", "content": prompt}],
                "fields": {"domain": domain, "question": question, "choices": choices},
            }
        )
    for domain, question, answer in _SHORT:
        rows.append(
            {
                "task": "expert",
                "reference": answer,
                "messages": [{"role": "user", "content": f"{question} Answer in a few words."}],
                "fields": {"domain": domain, "question": question},
            }
        )
    return rows


# ----- splits ----------------------------------------------------------------------------------------------------

SPLIT_SIZES = {
    "tool-calls-v2": {"train": 80, "test": 20, "gold": 40},
    "rag-sample": {"train": 48, "test": 24, "gold": 48},
    "writing-tasks": {"train": 4, "test": 4, "gold": 12},
    "expert-sample": {"train": 6, "test": 6, "gold": 24},
}


def build_rows(kind: str, *, seed: int = 1) -> dict[str, list[dict[str, Any]]]:
    if kind not in KINDS:
        raise ValueError(f"Unknown eval set: {kind}")
    rng = random.Random(seed)
    sizes = SPLIT_SIZES[kind]
    total = sum(sizes.values())
    if kind == "tool-calls-v2":
        pool = _tool_rows(rng, total)
    elif kind == "rag-sample":
        pool = _rag_rows(rng, total)
    elif kind == "writing-tasks":
        pool = [
            {
                "task": "generate",
                "reference": item["reference"],
                "messages": [{"role": "user", "content": item["prompt"]}],
                "checks": item["checks"],
                "fields": {"criteria": item["criteria"]},
            }
            for item in _WRITING
        ]
    else:
        pool = _expert_rows()
    if len(pool) != total:
        raise ValueError(f"{kind} has {len(pool)} rows but its splits need {total}")
    rng.shuffle(pool)
    out: dict[str, list[dict[str, Any]]] = {}
    cursor = 0
    for split, length in sizes.items():
        out[split] = [
            {"id": f"{kind}-{split}-{index}", "split": split, "source": SOURCE, "license": SOURCE, **row}
            for index, row in enumerate(pool[cursor : cursor + length])
        ]
        cursor += length
    return out


def _content_sha(rows: dict[str, list[dict[str, Any]]]) -> str:
    return hashlib.sha256(json.dumps(rows, sort_keys=True, ensure_ascii=False).encode("utf-8")).hexdigest()


def write_splits(kind: str, dest_dir: Path, *, seed: int = 1) -> dict[str, int]:
    dest_dir.mkdir(parents=True, exist_ok=True)
    rows = build_rows(kind, seed=seed)
    counts: dict[str, int] = {}
    for split, split_rows in rows.items():
        (dest_dir / f"{split}.jsonl").write_text(
            "".join(json.dumps(row, ensure_ascii=False) + "\n" for row in split_rows), encoding="utf-8"
        )
        counts[split] = len(split_rows)
    (dest_dir / MARKER).write_text(_content_sha(rows) + "\n", encoding="utf-8")
    return counts


def materialize(kind: str, dest_dir: Path) -> None:
    """Write the splits unless they already hold exactly what this version of the generator produces."""
    if kind not in KINDS:
        raise ValueError(f"Unknown eval set: {kind}")
    marker = dest_dir / MARKER
    if marker.exists() and marker.read_text(encoding="utf-8").strip() == _content_sha(build_rows(kind)):
        return
    write_splits(kind, dest_dir)
