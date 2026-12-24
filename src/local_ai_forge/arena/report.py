"""From raw answers to one report that anyone can check line by line.

The worker only ever saw the questions. Scoring happens here, in the application, with the
answers taken from the sealed dataset.
"""

from __future__ import annotations

import hashlib
from collections import Counter, defaultdict
from typing import Any

from ..datasets.near import shingles
from ..datasets.records import body_text
from ..diagnostic import rules
from ..diagnostic import scorer as diagnostic_scorer
from ..errors import ForgeError
from . import contract, judge, text_scorer

FORMAT = 1
Cases = list[dict[str, Any]]


def is_diagnostic(dataset: dict[str, Any]) -> bool:
    return dataset["info"]["origin"].get("builtin") == "forge-diagnostic"


def scorer_for(dataset: dict[str, Any]):
    return diagnostic_scorer if is_diagnostic(dataset) else text_scorer


def without_answers(cases: Cases) -> Cases:
    return [{"id": c["id"], "split": c["split"], "prompt": c["prompt"]} for c in cases]


# --- contenders that need no training ------------------------------------------------------


def nearest(train: Cases, cases: Cases) -> dict[str, dict[str, Any]]:
    """Copy the answer of the training example that shares the most words. A model that does not beat this only memorised."""
    sets = [shingles(body_text(t)) for t in train]
    index: dict[str, list[int]] = defaultdict(list)
    for i, items in enumerate(sets):
        for item in items:
            index[item].append(i)
    out = {}
    for case in cases:
        wanted = shingles(body_text(case))
        common = Counter(i for item in wanted for i in index.get(item, ()))
        best = max(common, key=lambda i: (common[i] / (len(sets[i]) + len(wanted) - common[i]), -i), default=None)
        out[case["id"]] = {"id": case["id"], "text": "" if best is None else train[best]["completion"]}
    return out


def few_shot(train: Cases, seed: int, count: int = 3, budget: int = 6000) -> str:
    """The prompt a developer writes in five minutes: the usual instruction and a few solved training examples."""
    order = sorted(train, key=lambda r: hashlib.sha256(f"{seed}\x1f{r['id']}".encode()).hexdigest())
    systems = Counter(turn["content"] for r in order for turn in r["prompt"] if turn["role"] == "system")
    short = [r for r in order if len(body_text(r)) + len(r["completion"]) <= budget // count]
    solved = [f"Example\n{body_text(r)}\nAnswer\n{r['completion']}" for r in (short or order[:1])[:count]]
    head = max(systems, key=lambda s: (systems[s], s), default="Answer like in these examples.")
    return "\n\n".join([head, *solved])


# --- the report --------------------------------------------------------------------------------


def _missing(spec: dict[str, Any], cases: Cases, device: str | None, quantized: bool, diagnostic: bool) -> list[str]:
    splits = {c["split"] for c in cases}
    checks = {
        "prompt": "prompt" in spec["contenders"],
        "general": "general" in splits,
        "ood": "ood" in splits,
        "rules": diagnostic,
        "graphics_card": device == "cuda",
        "full_precision": not quantized,
        "quantized_inference": False,
        "human_review": False,
    }
    return [name for name, measured in checks.items() if not measured]


def build(
    spec: dict[str, Any], result: dict[str, Any], dataset: dict[str, Any], train: Cases, cases: Cases, answers: dict[str, dict[str, dict[str, Any]]]
) -> dict[str, Any]:
    scorer, diagnostic = scorer_for(dataset), is_diagnostic(dataset)
    held = [c for c in cases if c["split"] != "general"]
    if len({c["id"] for c in cases}) != len(cases):
        raise ForgeError("incomplete_answers", "Two test examples have the same identifier.", "Import the data again.")
    given = {**answers, "nearest": nearest(train, held)}
    if diagnostic:
        given["rules"] = {c["id"]: {"id": c["id"], "text": rules.answer(c["prompt"][-1]["content"])} for c in held}

    rows: dict[str, list[dict[str, Any]]] = {name: [] for name in given}
    examples = []
    for case in cases:
        shown = {}
        marker = text_scorer if case["split"] == "general" else scorer
        for name, by_id in given.items():
            answer = by_id.get(case["id"])
            if answer is None:
                if name in spec["contenders"] and (name in ("base", "adapter") or case["split"] != "general"):
                    raise ForgeError("incomplete_answers", f"{name} has no answer for {case['id']}.", "Run the evaluation again.")
                continue
            marks = marker.score(case, answer["text"])
            timing = {"seconds": answer.get("seconds"), "tokens": answer.get("tokens")} | (
                {"cut": bool(answer.get("cut"))} if name in spec["contenders"] else {}
            )
            rows[name].append({"id": case["id"], "group": case["group"], "split": case["split"], "label": case.get("label"), **marks, **timing})
            shown[name] = {"text": answer["text"][:4000], **marks, **timing}
        examples.append({k: case.get(k) for k in ("id", "group", "split", "label", "prompt")} | {"expected": case["completion"], "answers": shown})

    decision = judge.decide(rows, spec["contract"])
    return {
        "format": FORMAT,
        "evidence": spec["evidence"],
        "scorer": scorer.NAME,
        "verdict": decision["verdict"],
        "criteria": decision["criteria"],
        "main": decision["main"],
        "summary": judge.summarise(rows),
        "contract": spec["contract"],
        "contract_sha256": contract.fingerprint(spec["contract"]),
        "model": {k: v for k, v in spec["model"].items() if k not in ("path", "manifest")},  # a path holds the name of the user
        "dataset": spec["dataset"],
        "reload": result.get("reload"),
        "device": result.get("device"),
        "decoding": result.get("decoding"),
        "quantized": bool(result.get("quantized")),
        "memory": result.get("memory"),
        "sizes": spec.get("sizes"),
        "not_measured": _missing(spec, cases, result.get("device"), bool(result.get("quantized")), diagnostic),
        "examples": examples,
    }


_SHARED = ("format", "evidence", "scorer", "verdict", "criteria", "main", "contract", "contract_sha256")
_SHARED += ("reload", "device", "decoding", "quantized", "memory", "sizes", "not_measured", "test_set_uses")


def shareable(report: dict[str, Any]) -> dict[str, Any]:
    """Aggregates only, field by field: no example, prompt, identifier or label ever sits next to an exported adapter."""
    summary = {
        name: {split: {k: v for k, v in part.items() if k not in ("by_label", "confusion")} for split, part in parts.items()}
        for name, parts in report["summary"]["contenders"].items()
    }
    kept = {k: report[k] for k in _SHARED if k in report}
    kept["model"] = {k: report["model"].get(k) for k in ("name", "repo", "revision", "license", "fingerprint")}
    kept["dataset"] = {k: report["dataset"].get(k) for k in ("name", "fingerprint", "license", "source")}
    return {**kept, "summary": {"contenders": summary, "regressions": len(report["summary"]["regressions"]), "fixed": report["summary"]["fixed"]}}
