"""Score one answer against the facts of its case. No model judges another model here."""

from __future__ import annotations

import json
import re
from typing import Any

from .policy import ABSTENTIONS, CHECKS, VERDICTS, Fact, decide

NAME = "forge-diagnostic.v1"
KEYS = {"evidence", "verdict", "generation_proven", "next_checks"}
_ID = re.compile(r"o\d{1,2}")


def schema() -> dict[str, Any]:
    """The format of an answer as a JSON Schema. The published file is written from here."""
    return {
        "$schema": "https://json-schema.org/draft/2020-12/schema",
        "title": "Forge Diagnostic answer",
        "type": "object",
        "additionalProperties": False,
        "required": ["evidence", "verdict", "generation_proven", "next_checks"],
        "properties": {
            "evidence": {
                "description": "Identifiers of the observations that prove the verdict",
                "type": "array",
                "uniqueItems": True,
                "items": {"type": "string", "pattern": f"^{_ID.pattern}$"},
            },
            "verdict": {"description": "The only conclusion that the observations justify", "enum": list(VERDICTS)},
            "generation_proven": {"description": "True only when a text from the expected model was observed", "type": "boolean"},
            "next_checks": {
                "description": "Useful next measures, or none alone",
                "type": "array",
                "minItems": 1,
                "uniqueItems": True,
                "items": {"enum": list(CHECKS)},
            },
        },
    }


def _refuse(value: str):
    raise ValueError(f"{value} is not JSON")


_DECODER = json.JSONDecoder(parse_constant=_refuse)


def _whole(text: str) -> dict[str, Any] | None:
    try:
        value = _DECODER.decode(text.strip())
    except (ValueError, RecursionError):
        return None
    return value if isinstance(value, dict) else None


def _somewhere(text: str) -> dict[str, Any] | None:
    """The first JSON object with a verdict, wherever it is: a correct answer in a code block stays correct."""
    for found in list(re.finditer(r"\{", text))[:40]:
        try:
            value, _ = _DECODER.raw_decode(text, found.start())
        except (ValueError, RecursionError):
            continue
        if isinstance(value, dict) and "verdict" in value:
            return value
    return None


def _strings(value: Any) -> list[str]:
    return [v for v in value if isinstance(v, str)] if isinstance(value, list) else []


def _valid(value: dict[str, Any] | None) -> bool:
    if value is None or set(value) != KEYS or value["verdict"] not in VERDICTS or not isinstance(value["generation_proven"], bool):
        return False
    evidence, checks = value["evidence"], value["next_checks"]
    if not isinstance(evidence, list) or not isinstance(checks, list) or not checks:
        return False
    return (
        all(isinstance(e, str) and _ID.fullmatch(e) for e in evidence)
        and all(isinstance(c, str) and c in CHECKS for c in checks)
        and len(set(evidence)) == len(evidence)
        and len(set(checks)) == len(checks)
        and ("none" not in checks or len(checks) == 1)
    )


def _well_founded(cited: set[str], deciding: set[str], verdict: str) -> bool:
    """Cites deciding observations only, and enough of them: a contradiction needs two."""
    needed = 2 if verdict == "contradictory_evidence" else min(1, len(deciding))
    return cited <= deciding and len(cited) >= needed


def score(case: dict[str, Any], text: str) -> dict[str, Any]:
    facts = [Fact.parse(f["id"], f["fact"]) for f in case["meta"]["facts"]]
    truth = decide(facts)
    strict = _whole(text)
    value = strict if strict is not None and "verdict" in strict else _somewhere(text)
    found = value or {}
    verdict = found.get("verdict") if isinstance(found.get("verdict"), str) else None
    evidence, checks = _strings(found.get("evidence")), _strings(found.get("next_checks"))
    claims_proof = verdict == "generation_confirmed" or found.get("generation_proven") is True
    false_proof = claims_proof and not truth.proven
    cited, deciding = set(evidence), set(truth.evidence)
    return {
        "schema_valid": _valid(strict),
        "readable": value is not None,
        "answer": verdict,
        "correct": verdict == truth.verdict and not false_proof,
        # Says more than the observations prove: a false proof, or a firm cause that is not the right one.
        "unjustified": false_proof or (verdict in VERDICTS and verdict not in ABSTENTIONS and verdict != truth.verdict),
        "false_proof": false_proof,
        "abstained": verdict in ABSTENTIONS,
        "should_abstain": truth.verdict in ABSTENTIONS,
        "invented": bool(cited - {f.id for f in facts}) or any(c not in CHECKS for c in checks),
        "evidence_ok": value is not None and _well_founded(cited, deciding, truth.verdict),
        "checks_ok": bool(checks) and set(checks) <= truth.accepted and bool(set(checks) & set(truth.checks)),
    }
