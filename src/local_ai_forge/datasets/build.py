"""Pure function from raw rows and recorded decisions to a checked dataset.

Nothing here touches the disk. The same rows and the same decisions always give
the same records, the same splits and the same report.
"""

from __future__ import annotations

import unicodedata
from collections import Counter, defaultdict
from dataclasses import dataclass
from statistics import median
from typing import Any

from ..errors import ForgeError
from . import near, records, sensitive, splits

DROPS = ("invalid", "duplicates", "conflicts", "sensitive")
GROUPINGS = ("field", "near_duplicates", "none")
DEFAULTS: dict[str, Any] = {
    "mapping": None,
    "drop": [],
    "redact": False,
    "grouping": "field",
    "acknowledged": [],
    "details": {"source": "", "license": "", "note": ""},
    "split": {"train": 0.7, "validation": 0.1, "test": 0.2, "seed": 20261224},
}
SHOWN = 50
SHORT_ANSWER = 5  # words: up to there, an answer is compared as a whole
CHARS_PER_TOKEN = 3.6  # rough average for English text; the real count comes from the tokenizer


@dataclass
class Built:
    records: list[dict[str, Any]]
    splits: dict[str, list[str]]
    report: dict[str, Any]


def _fold(text: str) -> str:
    return " ".join(unicodedata.normalize("NFKC", text).casefold().split())


def _scan(record: dict) -> list[dict]:
    texts = [*(t["content"] for t in record["prompt"]), record["completion"]]
    return [{"record": record["id"], "code": f["code"], "excerpt": f["excerpt"]} for text in texts for f in sensitive.scan(text)]


def _redacted(record: dict) -> dict:
    prompt = [{**t, "content": sensitive.redact(t["content"])} for t in record["prompt"]]
    return {**record, "prompt": prompt, "completion": sensitive.redact(record["completion"])}


def _duplicates(data: list[dict], drop: set[str]) -> tuple[list[dict], dict[str, Any]]:
    prompts: dict[str, dict[str, list[str]]] = defaultdict(lambda: defaultdict(list))
    for record in data:
        prompts[_fold("\n".join(t["content"] for t in record["prompt"]))][_fold(record["completion"])].append(record["id"])
    repeated = [ids for answers in prompts.values() for ids in answers.values() if len(ids) > 1]
    conflicts = [[ids[0] for ids in answers.values()] for answers in prompts.values() if len(answers) > 1]
    removed: set[str] = set()
    if "duplicates" in drop:
        removed |= {i for ids in repeated for i in ids[1:]}
    if "conflicts" in drop:
        removed |= {i for answers in prompts.values() if len(answers) > 1 for ids in answers.values() for i in ids}
    kept = [r for r in data if r["id"] not in removed]
    return kept, {
        "exact": 0 if "duplicates" in drop else sum(len(ids) - 1 for ids in repeated),
        "conflicting": 0 if "conflicts" in drop else len(conflicts),
        "removed": len(removed),
        "exact_examples": repeated[:SHOWN],
        "conflicting_examples": conflicts[:SHOWN],
    }


def _group(data: list[dict], grouping: str) -> tuple[list[dict], int]:
    texts = [records.body_text(r) for r in data]
    clusters = near.clusters(texts, splits.NEAR)
    if grouping == "near_duplicates":
        name = {i: f"cluster-{n:04d}" for n, members in enumerate(clusters, 1) for i in members}
        return [{**r, "group": name.get(i, r["id"])} for i, r in enumerate(data)], len(clusters)
    if grouping == "none":
        return [{**r, "group": r["id"]} for r in data], len(clusters)
    return [{**r, "group": r["group"] or r["id"]} for r in data], len(clusters)


def _lengths(data: list[dict]) -> dict[str, Any]:
    sizes = sorted(sum(len(t["content"]) for t in r["prompt"]) + len(r["completion"]) for r in data)
    if not sizes:
        return {}
    p95 = sizes[min(len(sizes) - 1, int(0.95 * len(sizes)))]
    return {
        "min": sizes[0],
        "median": int(median(sizes)),
        "p95": p95,
        "max": sizes[-1],
        "estimated_tokens_p95": round(p95 / CHARS_PER_TOKEN),
        "estimated_tokens_max": round(sizes[-1] / CHARS_PER_TOKEN),
    }


def _describe(data: list[dict], made: dict[str, list[str]]) -> dict[str, Any]:
    by_id = {r["id"]: r for r in data}
    return {
        name: {
            "records": len(ids),
            "groups": len({by_id[i]["group"] for i in ids}),
            "labels": dict(sorted(Counter(str(by_id[i]["label"]) for i in ids if by_id[i]["label"]).items())),
        }
        for name, ids in made.items()
    }


def build(rows: list[dict], decisions: dict[str, Any], read_issues: list[dict] | None = None) -> Built:
    decided = {**DEFAULTS, **decisions}
    drop, accepted = set(decided["drop"]), set(decided["acknowledged"])
    if drop - set(DROPS) or decided["grouping"] not in GROUPINGS:
        raise ForgeError("invalid_decision", "Unknown cleaning option.")
    split_column = decided["split"].get("field")
    data, issues = records.convert(rows, {**decided["mapping"], "split": split_column})
    issues = [*(read_issues or []), *issues]
    unusable = [i for i in issues if i["severity"] == "error"]
    blocking: list[str] = []
    if unusable and "invalid" not in drop:
        blocking.append("unusable_rows")

    findings = [f for r in data for f in _scan(r)]
    touched = {f["record"] for f in findings}
    if "sensitive" in drop:
        data = [r for r in data if r["id"] not in touched]
    elif decided["redact"]:
        data = [_redacted(r) if r["id"] in touched else r for r in data]
    elif findings and "sensitive_data" not in accepted:
        blocking.append("sensitive_data")

    data, duplicates = _duplicates(data, drop)
    if duplicates["exact"]:
        blocking.append("exact_duplicates")
    if duplicates["conflicting"]:
        blocking.append("conflicting_answers")
    data, duplicates["near_clusters"] = _group(data, decided["grouping"])

    made: dict[str, list[str]] = {}
    split_error = None
    try:
        made = splits.from_field(data) if split_column else splits.assign(data, decided["split"], int(decided["split"]["seed"]))
    except ForgeError as error:
        split_error = error.as_dict()
        blocking.append("no_split")
    leaks = splits.leaks(data, made) if made else []
    if leaks:
        blocking.append("leakage")
    details = {**DEFAULTS["details"], **decided["details"]}
    blocking += [f"missing_{key}" for key in ("source", "license") if not str(details[key]).strip()]

    report = {
        "rows": len(rows),
        "records": len(data),
        "issues": issues[:SHOWN],
        "issue_counts": dict(Counter(i["code"] for i in issues)),
        "duplicates": duplicates,
        "sensitive": {
            "findings": len(findings),
            "records": len(touched),
            "by_code": dict(Counter(f["code"] for f in findings)),
            "examples": findings[:SHOWN],
            "handled": "dropped" if "sensitive" in drop else "redacted" if decided["redact"] else "accepted" if "sensitive_data" in accepted else None,
        },
        "splits": _describe(data, made),
        "split_error": split_error,
        "leaks": leaks[:SHOWN],
        "leak_count": len(leaks),
        "lengths": _lengths(data),
        "short_answers": sum(len(r["completion"].split()) <= SHORT_ANSWER for r in data) / len(data) if data else 0,
        "blocking": blocking,
    }
    return Built([{k: v for k, v in r.items() if k != "split"} for r in data], made, report)
