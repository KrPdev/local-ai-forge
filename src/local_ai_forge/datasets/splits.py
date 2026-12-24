"""Group-aware splits and leak detection.

A model that saw nine variants of a template in training will answer the tenth
correctly without having learned anything. So whole groups move together, and the
result is checked independently of how it was produced.
"""

from __future__ import annotations

import hashlib
from collections import Counter, defaultdict
from typing import Any

from ..errors import ForgeError
from .near import best_matches
from .records import body_text

NAMES = ("train", "validation", "test", "ood")
NEAR = 0.8


def _order(seed: int, group: str) -> str:
    return hashlib.sha256(f"{seed}\x1f{group}".encode()).hexdigest()


def assign(records: list[dict[str, Any]], ratios: dict[str, float], seed: int) -> dict[str, list[str]]:
    """Deterministic, label-balanced assignment of whole groups. Input order does not matter."""
    wanted = {n: float(ratios[n]) for n in NAMES if ratios.get(n, 0) > 0}
    if not {"train", "test"} <= set(wanted) or abs(sum(wanted.values()) - 1) > 1e-6:
        raise ForgeError("invalid_split", "Shares must add up to 100% and include train and test.")
    groups: dict[str, list[dict]] = defaultdict(list)
    for record in records:
        groups[record["group"]].append(record)
    if len(groups) < len(wanted) + 2:
        raise ForgeError(
            "too_few_groups",
            f"Only {len(groups)} distinct groups for {len(wanted)} splits: a fair test is impossible.",
            "Add examples from other situations, or check the column used as the group.",
            details={"groups": len(groups)},
        )
    strata: dict[str, list[str]] = defaultdict(list)
    for name, members in groups.items():
        strata[Counter(str(m.get("label")) for m in members).most_common(1)[0][0]].append(name)
    result: dict[str, list[str]] = {n: [] for n in wanted}
    for label in sorted(strata):
        names = sorted(strata[label], key=lambda g: _order(seed, g))
        total = sum(len(groups[g]) for g in names)
        missing = {n: share * total for n, share in wanted.items()}
        for group in names:
            target = max(wanted, key=lambda n: missing[n])  # ties go to the first split: train
            missing[target] -= len(groups[group])
            result[target] += [m["id"] for m in groups[group]]
    if empty := [n for n, ids in result.items() if not ids]:
        raise ForgeError("too_few_groups", f"No group left for: {', '.join(empty)}.", "Add more distinct situations, or change the shares.")
    return {n: sorted(ids) for n, ids in result.items()}


def from_field(records: list[dict[str, Any]]) -> dict[str, list[str]]:
    """Use the split written in the file. It is checked for leaks like any other."""
    aliases = {
        "train": "train",
        "training": "train",
        "validation": "validation",
        "valid": "validation",
        "dev": "validation",
        "val": "validation",
        "eval": "validation",
        "test": "test",
        "holdout": "test",
        "ood": "ood",
    }
    result: dict[str, list[str]] = defaultdict(list)
    for record in records:
        name = aliases.get(str(record.get("split")).lower())
        if name is None:
            raise ForgeError("invalid_split", f"Unknown split {record.get('split')!r} for {record['id']}.", "Use train, validation, test or ood.")
        result[name].append(record["id"])
    if not {"train", "test"} <= set(result):
        raise ForgeError("invalid_split", "The file must contain at least a train and a test split.")
    return {n: sorted(result[n]) for n in NAMES if n in result}


def leaks(records: list[dict[str, Any]], splits: dict[str, list[str]], threshold: float = NEAR) -> list[dict[str, Any]]:
    """Every evaluation example that training has already seen, under the same group or almost the same words."""
    by_id = {r["id"]: r for r in records}
    train = [by_id[i] for i in splits["train"]]
    owner: dict[str, str] = {}
    for record in train:
        owner.setdefault(record["group"], record["id"])
    found, rest = [], []
    for name in NAMES[1:]:
        for identifier in splits.get(name, []):
            record = by_id[identifier]
            if record["group"] in owner:
                found.append({"kind": "same_group", "train": owner[record["group"]], "other": identifier, "split": name, "similarity": None})
            else:
                rest.append((name, record))
    for a, b, score in best_matches([body_text(r) for r in train], [body_text(r) for _, r in rest], threshold):
        found.append({"kind": "near_duplicate", "train": train[a]["id"], "other": rest[b][1]["id"], "split": rest[b][0], "similarity": score})
    return found
