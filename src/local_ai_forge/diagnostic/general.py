"""Twenty-four everyday questions that have nothing to do with diagnostics.

A specialised model that forgot how to add or to name a capital has paid too much for its
speciality. This set measures that, before and after.
"""

from __future__ import annotations

from typing import Any

SYSTEM = "You are a helpful assistant. Answer as briefly as possible."
_QUESTIONS: tuple[tuple[str, str, tuple[str, ...]], ...] = (
    ("sum", "What is 7 + 5?", ("12", "twelve")),
    ("difference", "What is 20 - 8?", ("12", "twelve")),
    ("product", "What is 6 times 3?", ("18", "eighteen")),
    ("half", "What is half of 50?", ("25", "twenty five")),
    ("france", "What is the capital of France?", ("paris",)),
    ("japan", "What is the capital of Japan?", ("tokyo",)),
    ("italy", "What is the capital of Italy?", ("rome",)),
    ("egypt", "What is the capital of Egypt?", ("cairo",)),
    ("opposite-hot", "What is the opposite of hot?", ("cold",)),
    ("opposite-up", "What is the opposite of up?", ("down",)),
    ("plural", "What is the plural of mouse, the animal?", ("mice",)),
    ("past", "What is the past tense of go?", ("went",)),
    ("week", "How many days are there in a week?", ("7", "seven")),
    ("hour", "How many minutes are there in an hour?", ("60", "sixty")),
    ("legs", "How many legs does a spider have?", ("8", "eight")),
    ("after-monday", "Which day comes after Monday?", ("tuesday",)),
    ("before-june", "Which month comes before June?", ("may",)),
    ("grass", "What colour is fresh grass?", ("green",)),
    ("planet", "Which planet do we live on?", ("earth",)),
    ("water", "What is the chemical formula of water?", ("h2o", "h\u2082o")),
    ("french-dog", "Translate the word dog into French.", ("chien",)),
    ("spanish-house", "Translate the word house into Spanish.", ("casa",)),
    ("bees", "Which insect makes honey?", ("bee", "bees", "honeybee", "honeybees")),
    ("first-letter", "What is the first letter of the English alphabet?", ("a",)),
)


def cases() -> list[dict[str, Any]]:
    return [
        {
            "id": f"forge:general:{key}",  # no imported example can have this identifier
            "group": f"forge:general:{key}",
            "label": None,
            "split": "general",
            "prompt": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": question}],
            "completion": accept[0],
            "meta": {"accept": list(accept), "contains": True},
        }
        for key, question, accept in _QUESTIONS
    ]
