"""Success and regression criteria, fixed and hashed before training.

The hash is copied into the training job. An evaluation made with other criteria is still
possible, but its report says that the criteria changed after training.
"""

from __future__ import annotations

from typing import Any

from .. import fsio
from ..errors import ForgeError

FORMAT = 1


# What each scorer can measure. Shared words show that the wording is closer, never that the facts are right.
PRIMARY = {"forge-diagnostic.v1": ("correct",), "text.v1": ("correct", "overlap")}


def default(scorer: str, retention: bool = True, prompt: bool = True, exact: bool = True) -> dict[str, Any]:
    """`exact`: the expected answers are short enough to be compared as a whole."""
    diagnostic = scorer == "forge-diagnostic.v1"
    return {
        "format": FORMAT,
        "scorer": scorer,
        "primary": "correct" if diagnostic or exact else "overlap",
        "minimum_gain": 0.10,
        "confidence": 0.95,
        "min_families": 20,  # below, chance alone gives "improved" too often: 40% with one family, 5% with ten
        "prompt_margin": 0.05 if prompt else None,  # a loss larger than this against a careful prompt must be excluded
        "schema_valid_min": 0.95 if diagnostic else None,
        "false_proof_max": 0.05 if diagnostic else None,
        "unjustified_not_worse": diagnostic,
        "ood_drop_max": 0.05 if diagnostic else None,
        "retention_drop_max": 0.10 if retention else None,
        "seed": 20261224,
    }


def validate(contract: Any) -> dict[str, Any]:
    def refuse(field: str) -> ForgeError:
        return ForgeError("invalid_contract", f"The criterion {field!r} is not valid.", "Use a share between 0 and 1.", details={"field": field})

    if not isinstance(contract, dict):
        raise refuse("contract")
    full = default(str(contract.get("scorer", "")))
    for key in set(contract) | set(full):
        if key not in full or key not in contract:
            raise refuse(key)
    if contract["format"] != FORMAT or contract["primary"] not in PRIMARY.get(contract["scorer"], ()):
        raise refuse("primary")
    for key in ("minimum_gain", "prompt_margin", "schema_valid_min", "false_proof_max", "ood_drop_max", "retention_drop_max"):
        value = contract[key]
        if value is None and key != "minimum_gain":
            continue
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 1:
            raise refuse(key)
    if not isinstance(contract["confidence"], float) or not 0.8 <= contract["confidence"] <= 0.99:
        raise refuse("confidence")
    if not isinstance(contract["unjustified_not_worse"], bool):
        raise refuse("unjustified_not_worse")
    if type(contract["min_families"]) is not int or not 10 <= contract["min_families"] <= 1000:
        raise refuse("min_families")
    if isinstance(contract["seed"], bool) or not isinstance(contract["seed"], int):
        raise refuse("seed")
    return dict(contract)


def fingerprint(contract: dict[str, Any]) -> str:
    return fsio.digest(contract)
