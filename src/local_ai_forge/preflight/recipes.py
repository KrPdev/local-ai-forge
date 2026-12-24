"""Training recipes: every setting has a type, a range and a default, and nothing is hidden."""

from __future__ import annotations

import math
from typing import Any

from ..errors import ForgeError

_CHOICE: dict[str, tuple[str, ...]] = {
    "method": ("lora", "qlora"),
    "targets": ("attention", "attention+mlp"),
    "precision": ("auto", "bf16", "fp16", "fp32"),
}
_WHOLE: dict[str, tuple[int, int]] = {
    "rank": (1, 128),
    "alpha": (1, 256),
    "epochs": (1, 50),
    "max_steps": (0, 100_000),  # 0: train for `epochs`
    "micro_batch": (1, 64),
    "accumulation": (1, 64),
    "context": (64, 4096),
    "warmup_steps": (0, 1000),
    "seed": (0, 2**31 - 1),
    "save_every": (1, 10_000),
    "eval_every": (1, 10_000),
    "keep_checkpoints": (1, 10),
    "max_minutes": (1, 1440),
}
_REAL: dict[str, tuple[float, float]] = {
    "dropout": (0.0, 0.5),
    "learning_rate": (1e-6, 1e-2),
    "weight_decay": (0.0, 0.3),
    "max_grad_norm": (0.1, 10.0),
}
_FLAG = ("gradient_checkpointing",)

_CONSERVATIVE: dict[str, Any] = {
    "method": "lora",
    "targets": "attention",
    "precision": "auto",
    "rank": 8,
    "alpha": 16,
    "dropout": 0.0,
    "learning_rate": 2e-4,
    "epochs": 4,
    "max_steps": 0,
    "micro_batch": 1,
    "accumulation": 8,
    "context": 512,
    "gradient_checkpointing": True,
    "warmup_steps": 5,
    "weight_decay": 0.0,
    "max_grad_norm": 1.0,
    "seed": 20261224,
    "save_every": 20,
    "eval_every": 20,
    "keep_checkpoints": 2,
    "max_minutes": 60,
}
PROFILES: dict[str, dict[str, Any]] = {
    "conservative": _CONSERVATIVE,
    "balanced": {**_CONSERVATIVE, "targets": "attention+mlp", "rank": 16, "alpha": 32, "epochs": 6, "accumulation": 4},
}
# The toy has its own fixed recipe: nothing learned from tuning it would apply to a language model.
SIMULATION: dict[str, Any] = {
    "rank": 4,
    "alpha": 8,
    "epochs": 8,
    "learning_rate": 2.0,
    "seed": 20261224,
    "save_every": 40,
    "eval_every": 18,
    "keep_checkpoints": 2,
    "max_steps": 0,
}
LIMITS = {
    **{k: {"type": "choice", "choices": list(v)} for k, v in _CHOICE.items()},
    **{k: {"type": "whole", "min": a, "max": b} for k, (a, b) in _WHOLE.items()},
    **{k: {"type": "real", "min": a, "max": b} for k, (a, b) in _REAL.items()},
    **{k: {"type": "flag"} for k in _FLAG},
}


def profile(name: str) -> dict[str, Any]:
    if name not in PROFILES:
        raise ForgeError("invalid_recipe", f"Unknown profile {name!r}.", "Use conservative or balanced, then adjust the values.")
    return dict(PROFILES[name])


def validate(recipe: Any) -> dict[str, Any]:
    """Return a complete recipe, or explain which value is impossible."""

    def refuse(field: str, detail: str) -> ForgeError:
        return ForgeError("invalid_recipe", f"{field}: {detail}.", "Correct this value in the recipe.", details={"field": field})

    if not isinstance(recipe, dict):
        raise refuse("recipe", "must be an object")
    if unknown := set(recipe) - set(LIMITS):
        raise refuse(sorted(unknown)[0], "unknown setting")
    full = {**_CONSERVATIVE, **recipe}
    for field, choices in _CHOICE.items():
        if full[field] not in choices:
            raise refuse(field, f"must be one of {', '.join(choices)}")
    for field, (low, high) in _WHOLE.items():
        value = full[field]
        if isinstance(value, bool) or not isinstance(value, int) or not low <= value <= high:
            raise refuse(field, f"must be a whole number from {low} to {high}")
    for field, (low, high) in _REAL.items():
        value = full[field]
        if isinstance(value, bool) or not isinstance(value, (int, float)) or not math.isfinite(value) or not low <= value <= high:
            raise refuse(field, f"must be a number from {low:g} to {high:g}")
        full[field] = float(value)
    for field in _FLAG:
        if not isinstance(full[field], bool):
            raise refuse(field, "must be true or false")
    return full


def validate_simulation(recipe: Any) -> dict[str, Any]:
    """The toy accepts its own few settings, inside ranges that keep it a matter of seconds."""
    ranges = {"rank": (1, 16), "alpha": (1, 64), "epochs": (1, 30), "seed": (0, 2**31 - 1), "save_every": (1, 1000), "eval_every": (1, 1000)}
    ranges |= {"keep_checkpoints": (1, 10), "max_steps": (0, 5000), "learning_rate": (0.01, 10.0)}
    if not isinstance(recipe, dict) or set(recipe) != set(SIMULATION):
        raise ForgeError("invalid_recipe", "The simulation has its own recipe.", "Go back to its default values.", details={"field": "recipe"})
    for field, (low, high) in ranges.items():
        value = recipe[field]
        kinds = (int, float) if field == "learning_rate" else int
        if isinstance(value, bool) or not isinstance(value, kinds) or not low <= value <= high:
            raise ForgeError("invalid_recipe", f"{field}: must be between {low:g} and {high:g}.", "Correct this value in the recipe.", details={"field": field})
    return dict(recipe)


def steps(recipe: dict[str, Any], examples: int) -> int:
    """Optimiser steps the trainer will run, before any time limit."""
    batches = math.ceil(examples / recipe["micro_batch"])
    per_epoch = max(1, math.ceil(batches / recipe["accumulation"]))
    return recipe["max_steps"] or per_epoch * recipe["epochs"]
