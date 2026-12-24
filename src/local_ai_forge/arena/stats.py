"""The few statistics we need, in plain Python, so that anyone can read and check them."""

from __future__ import annotations

import random
from collections import Counter, defaultdict
from collections.abc import Sequence
from math import sqrt
from typing import Any

Z95 = 1.959963984540054


def wilson(successes: float, total: float, z: float = Z95) -> tuple[float, float] | None:
    """Confidence interval of a proportion. Stays sensible for small samples and extreme rates."""
    if total == 0:
        return None
    rate, square = successes / total, z * z
    middle = (rate + square / (2 * total)) / (1 + square / total)
    half = z * sqrt(rate * (1 - rate) / total + square / (4 * total * total)) / (1 + square / total)
    low = 0.0 if successes == 0 else max(0.0, middle - half)
    high = 1.0 if rate == 1 else min(1.0, middle + half)
    return low, high


def rate_interval(groups: Sequence[str], hits: Sequence[bool]) -> tuple[float, float] | None:
    """95% interval of a share whose examples come in families.

    Variants of one scenario succeed or fail together, so 72 examples of 24 families say less than 72 independent ones. The
    interval is the one of the number of independent examples that would show the same spread between families.
    """
    if not hits:
        return None
    rate, size, right = sum(hits) / len(hits), Counter(groups), Counter(g for g, hit in zip(groups, hits, strict=True) if hit)
    families = len(size)
    spread = sum((right[g] - rate * n) ** 2 for g, n in size.items()) * families / max(1, families - 1) / len(hits) ** 2
    # Without any spread (all right, all wrong, or all families alike) each family counts once: the careful choice.
    count = min(len(hits), max(families, rate * (1 - rate) / spread)) if spread else families
    return wilson(rate * count, count)


def paired_difference(
    groups: Sequence[str], before: Sequence[float], after: Sequence[float], *, seed: int, rounds: int = 4000, confidence: float = 0.95
) -> dict[str, Any]:
    """Mean of `after - before`, with a bootstrap interval that draws whole families.

    Variants of one scenario succeed or fail together. Treating them as independent would
    make the interval look much more certain than it is.
    """
    total: dict[str, float] = defaultdict(float)
    size: dict[str, int] = defaultdict(int)
    for group, b, a in zip(groups, before, after, strict=True):
        total[group] += float(a) - float(b)
        size[group] += 1
    names = sorted(total)
    pairs = [(total[n], size[n]) for n in names]
    draw = random.Random(seed)  # noqa: S311 - reproducible statistics, not security
    means = []
    for _ in range(rounds):
        chosen = draw.choices(pairs, k=len(pairs))
        means.append(sum(d for d, _ in chosen) / sum(n for _, n in chosen))
    means.sort()
    edge = (1 - confidence) / 2
    return {
        "difference": sum(total.values()) / len(before),
        "low": means[int(edge * rounds)],
        "high": means[min(rounds - 1, int((1 - edge) * rounds))],
        "examples": len(before),
        "families": len(names),
    }
