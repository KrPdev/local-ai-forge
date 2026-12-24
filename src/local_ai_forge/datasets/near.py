"""Near-duplicate detection that sees through templates.

Numbers are masked before comparison: two rows made from the same template with
another port or another latency are the same example for a model, and must never
sit on both sides of a train/test split.

One-permutation MinHash proposes candidate pairs, exact Jaccard decides.
"""

from __future__ import annotations

import re
import zlib
from collections import defaultdict
from collections.abc import Iterable

_WORD = re.compile(r"\d+(?:[.,:]\d+)*|[^\W\d_]+")
_BINS, _ROWS, _BUCKET = 64, 4, 24


def shingles(text: str) -> frozenset[str]:
    words = ["#" if w[0].isdigit() else w for w in _WORD.findall(text.casefold())]
    if len(words) < 3:
        return frozenset([" ".join(words)]) if words else frozenset()
    return frozenset(" ".join(words[i : i + 3]) for i in range(len(words) - 2))


def jaccard(a: frozenset[str], b: frozenset[str]) -> float:
    if not a or not b:
        return 1.0 if a == b else 0.0
    common = len(a & b)
    return common / (len(a) + len(b) - common)


def similarity(a: str, b: str) -> float:
    return jaccard(shingles(a), shingles(b))


def _bands(items: frozenset[str]) -> Iterable[tuple[int, ...]]:
    bins: list[int | None] = [None] * _BINS
    for item in items:
        value = zlib.crc32(item.encode("utf-8"))
        slot = value % _BINS
        if bins[slot] is None or value < bins[slot]:
            bins[slot] = value
    for slot in range(_BINS):  # fill empty bins from the next filled one, so short texts still match
        if bins[slot] is None:
            bins[slot] = next((bins[(slot + k) % _BINS] for k in range(1, _BINS) if bins[(slot + k) % _BINS] is not None), 0)
    for band in range(0, _BINS, _ROWS):
        yield (band, *bins[band : band + _ROWS])  # type: ignore[misc]


def _candidates(sets: list[frozenset[str]]) -> set[tuple[int, int]]:
    buckets: dict[tuple[int, ...], list[int]] = defaultdict(list)
    pairs: set[tuple[int, int]] = set()
    for index, items in enumerate(sets):
        if not items:
            continue
        for key in _bands(items):
            bucket = buckets[key]
            pairs.update((other, index) for other in bucket)
            if len(bucket) < _BUCKET:  # bounded work even when a whole file shares one template
                bucket.append(index)
    return pairs


def clusters(texts: list[str], threshold: float) -> list[list[int]]:
    """Groups of indexes connected by a similarity of at least `threshold`."""
    sets = [shingles(t) for t in texts]
    parent = list(range(len(texts)))

    def root(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for a, b in sorted(_candidates(sets)):
        ra, rb = root(a), root(b)
        if ra != rb and jaccard(sets[a], sets[b]) >= threshold:
            parent[max(ra, rb)] = min(ra, rb)
    groups: dict[int, list[int]] = defaultdict(list)
    for i in range(len(texts)):
        groups[root(i)].append(i)
    return [g for g in groups.values() if len(g) > 1]


def best_matches(train: list[str], others: list[str], threshold: float) -> list[tuple[int, int, float]]:
    """For each text of `others`, its closest text in `train` at or above `threshold`."""
    sets = [shingles(t) for t in [*train, *others]]
    best: dict[int, tuple[float, int]] = {}
    for a, b in _candidates(sets):
        if a < len(train) <= b:
            score = jaccard(sets[a], sets[b])
            if score >= threshold and (score, -a) > best.get(b, (0.0, 0)):
                best[b] = (score, -a)
    return [(-a, b - len(train), round(score, 3)) for b, (score, a) in sorted(best.items())]
