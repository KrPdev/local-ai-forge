"""From scored answers to a summary, then to one verdict with its reasons.

`data` maps a contender to its rows. A row is one scored example:
{"id", "group", "split", "label", "correct", ...}. Splits: test, ood, general.
A criterion that could not be measured is None, and None never counts as a success.
"""

from __future__ import annotations

from collections import Counter, defaultdict
from statistics import mean, median
from typing import Any

from . import stats

RATES = ("correct", "schema_valid", "readable", "unjustified", "false_proof", "invented", "evidence_ok", "checks_ok", "cut")
Rows = list[dict[str, Any]]


def _split(rows: Rows | None, name: str) -> Rows:
    return [r for r in rows or [] if r["split"] == name]


def _rate(rows: Rows, hit) -> dict[str, Any] | None:
    hits = [bool(hit(r)) for r in rows]
    interval = stats.rate_interval([r["group"] for r in rows], hits)
    return {"count": sum(hits), "of": len(hits), "rate": sum(hits) / len(hits), "low": interval[0], "high": interval[1]} if interval else None


def _macro_f1(rows: Rows) -> float | None:
    labels = sorted({r["label"] for r in rows if r.get("label")})
    if not labels or any("answer" not in r for r in rows):
        return None
    scores = []
    for label in labels:
        right = sum(r["label"] == label == r["answer"] for r in rows)
        said, real = sum(r["answer"] == label for r in rows), sum(r["label"] == label for r in rows)
        scores.append(2 * right / (said + real) if said + real else 0.0)
    return mean(scores)


def _speed(rows: Rows) -> dict[str, Any] | None:
    timed = [r for r in rows if r.get("seconds") is not None]
    if not timed:
        return None
    seconds = sorted(r["seconds"] for r in timed)
    tokens = sum(r.get("tokens") or 0 for r in timed)
    return {
        "median_seconds": median(seconds),
        "p95_seconds": seconds[min(len(seconds) - 1, int(0.95 * len(seconds)))],
        "tokens_per_second": tokens / sum(seconds) if tokens and sum(seconds) else None,
        "examples": len(timed),
    }


def _describe(rows: Rows) -> dict[str, Any]:
    metrics = {key: _rate(rows, lambda r, key=key: r[key]) for key in RATES if key in rows[0]}
    if "should_abstain" in rows[0]:
        metrics["abstention_recall"] = _rate([r for r in rows if r["should_abstain"]], lambda r: r["abstained"])
        metrics["abstention_precision"] = _rate([r for r in rows if r["abstained"]], lambda r: r["should_abstain"])
    by_label: dict[str, dict[str, int]] = {}
    confusion: dict[str, Counter[str]] = defaultdict(Counter)
    for row in rows:
        if row.get("label"):
            cell = by_label.setdefault(row["label"], {"n": 0, "correct": 0})
            cell["n"] += 1
            cell["correct"] += bool(row["correct"])
            confusion[row["label"]][str(row.get("answer") or "unreadable")] += 1
    return {
        "n": len(rows),
        "metrics": metrics,
        "overlap": mean(r["overlap"] for r in rows) if "overlap" in rows[0] else None,
        "macro_f1": _macro_f1(rows),
        "by_label": dict(sorted(by_label.items())),
        "confusion": {label: dict(sorted(c.items())) for label, c in sorted(confusion.items())},
        "speed": _speed(rows),
    }


def summarise(data: dict[str, Rows]) -> dict[str, Any]:
    contenders = {
        name: {split: _describe(chosen) for split in ("test", "ood", "general") if (chosen := _split(rows, split))} for name, rows in data.items() if rows
    }
    before = {r["id"]: r for r in data.get("base") or []}
    after = {r["id"]: r for r in data.get("adapter") or []}
    shared = sorted(set(before) & set(after))
    return {
        "contenders": contenders,
        "regressions": [{"id": i, "split": after[i]["split"]} for i in shared if before[i]["correct"] and not after[i]["correct"]],
        "fixed": sum(not before[i]["correct"] and bool(after[i]["correct"]) for i in shared),
    }


def compare(before: Rows, after: Rows, contract: dict[str, Any], key: str | None = None) -> dict[str, Any] | None:
    """Paired comparison on exactly the same examples, or None when that is impossible."""
    key = key or contract["primary"]
    first, second = {r["id"]: r for r in before}, {r["id"]: r for r in after}
    if not first or set(first) != set(second):
        return None
    ids = sorted(first)
    b, a = ([float(rows[i][key]) for i in ids] for rows in (first, second))
    found = stats.paired_difference([first[i]["group"] for i in ids], b, a, seed=contract["seed"], confidence=contract["confidence"])
    lost = sum(bool(first[i]["correct"]) and not second[i]["correct"] for i in ids)
    won = sum(not first[i]["correct"] and bool(second[i]["correct"]) for i in ids)
    return {**found, "before": mean(b), "after": mean(a), "won": won, "lost": lost}


def decide(data: dict[str, Rows], contract: dict[str, Any]) -> dict[str, Any]:
    base, adapter, prompt = (data.get(name) or [] for name in ("base", "adapter", "prompt"))
    criteria: list[dict[str, Any]] = []

    def add(code: str, kind: str, passed: bool | None, value: float | None, threshold: float | None) -> None:
        criteria.append({"code": code, "kind": kind, "passed": passed, "value": value, "threshold": threshold})

    main = compare(_split(base, "test"), _split(adapter, "test"), contract)
    enough = main and main["families"] >= contract["min_families"]  # below, an interval says nothing
    add("gain", "goal", main and main["difference"] >= contract["minimum_gain"], main and main["difference"], contract["minimum_gain"])
    add("certain", "goal", main["low"] > 0 if enough else None, main and main["low"], 0.0)
    if contract["prompt_margin"] is not None:
        versus = compare(_split(prompt, "test"), _split(adapter, "test"), contract)
        add(
            "beats_prompt",
            "goal",
            versus["low"] >= -contract["prompt_margin"] if versus and enough else None,
            versus and versus["low"],
            -contract["prompt_margin"],
        )

    test = _split(adapter, "test")

    def share(rows: Rows, key: str) -> float | None:
        return mean(bool(r[key]) for r in rows) if rows and key in rows[0] else None

    if contract["schema_valid_min"] is not None:
        value = share(test, "schema_valid")
        add("schema_valid", "guard", None if value is None else value >= contract["schema_valid_min"], value, contract["schema_valid_min"])
    if contract["false_proof_max"] is not None:
        value = share(test, "false_proof")
        add("false_proof", "guard", None if value is None else value <= contract["false_proof_max"], value, contract["false_proof_max"])
    if contract["unjustified_not_worse"]:
        value, limit = share(test, "unjustified"), share(_split(base, "test"), "unjustified")
        add("unjustified", "guard", None if value is None or limit is None else value <= limit, value, limit)
    for code, split in (("ood", "ood"), ("retention", "general")):
        allowed = contract[f"{code}_drop_max"]
        if allowed is not None:
            found = compare(_split(base, split), _split(adapter, split), contract)
            add(code, "guard", found and -found["difference"] <= allowed + 1e-9, found and found["difference"], -allowed)

    goals = [c["passed"] for c in criteria if c["kind"] == "goal"]
    guards = [c["passed"] for c in criteria if c["kind"] == "guard"]
    if None in goals or None in guards:
        verdict = "incomplete"
    elif main and main["high"] < 0:
        verdict = "worse"
    elif all(goals):
        verdict = "improved" if contract["primary"] == "correct" else "closer_wording"  # words in common do not make facts right
        verdict += "" if all(guards) else "_with_regressions"
    else:
        verdict = "not_demonstrated"
    return {"verdict": verdict, "criteria": criteria, "main": main}
