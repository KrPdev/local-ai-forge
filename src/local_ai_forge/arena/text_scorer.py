"""Scorer for ordinary question and answer data: exact match, and shared words."""

from __future__ import annotations

import re
import unicodedata
from collections import Counter
from typing import Any

NAME = "text.v1"
_WORD = re.compile(r"[^\W_]+(?:[.,]\d+)*")


def words(text: str) -> list[str]:
    return _WORD.findall(unicodedata.normalize("NFKC", text).casefold())


def _inside(needle: list[str], hay: list[str]) -> bool:
    return bool(needle) and any(hay[i : i + len(needle)] == needle for i in range(len(hay) - len(needle) + 1))


def score(case: dict[str, Any], text: str) -> dict[str, Any]:
    """`meta.accept` lists accepted answers; `meta.contains` allows them inside a longer sentence."""
    meta = case.get("meta") or {}
    accepted = [words(a) for a in meta.get("accept") or [case["completion"]]]
    given, wanted = words(text), words(case["completion"])
    correct = any(_inside(a, given) for a in accepted) if meta.get("contains") else given in accepted and bool(given)
    shared = sum((Counter(given) & Counter(wanted)).values())
    overlap = 2 * shared / (len(given) + len(wanted)) if shared else 0.0
    return {"correct": correct, "overlap": 1.0 if correct else overlap, "readable": bool(given)}
