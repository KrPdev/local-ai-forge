"""Estimate memory before anything is loaded.

The result is itemised so that a developer can see which choice costs what. It is an
estimate and is always displayed as such, next to the measured values. Reference: the
locked stack (Transformers 5.27, PEFT 0.22, TRL 1.20), whose trainer pads to multiples of
128 tokens and computes the scores by tiles of 4096 positions and 32768 words. With Triton,
which only the Linux environment has, answer positions alone are scored.
"""

from __future__ import annotations

import sys
from typing import Any

from ..models import architecture
from ..models.architecture import Architecture

BYTES = {"bf16": 2, "fp16": 2, "fp32": 4}
NF4 = 0.516  # 4 bits per weight plus double-quantised scales, in bytes
PADDING, TILE, WORDS = 128, 4096, 32768
SCORES = 7.75  # tables of 32 bits alive at the same time for one tile, read in trl/kernels/chunked_logprob.py
LOW, HIGH = 0.8, 1.3  # honest width: formulas ignore allocator behaviour and driver versions
MB = 10**6


def _precision(recipe: dict[str, Any], device: str) -> str:
    return ("bf16" if device == "cuda" else "fp32") if recipe["precision"] == "auto" else recipe["precision"]


def _range(items: list[dict[str, Any]]) -> dict[str, Any]:
    expected = sum(i["bytes"] for i in items)
    return {"items": items, "low": int(expected * LOW), "expected": expected, "high": int(expected * HIGH)}


def memory(a: Architecture, recipe: dict[str, Any], device: str, system: str = sys.platform) -> dict[str, Any]:
    size = BYTES[_precision(recipe, device)]
    total, linear = architecture.total_parameters(a), architecture.linear_parameters(a)
    quantised = recipe["method"] == "qlora"
    weights = linear * NF4 + (total - linear) * size if quantised else total * size

    adapter = architecture.lora_parameters(a, recipe["targets"], recipe["rank"])
    # Adapter, gradient and two AdamW moments, all in 32 bits.
    adapter_bytes = adapter * 4 * 4

    sequence = -(-recipe["context"] // PADDING) * PADDING
    tokens = recipe["micro_batch"] * sequence
    inputs = sum(i for i, _ in architecture.lora_shapes(a, recipe["targets"]).values())
    # One block: projections and feed-forward in model precision, inputs of the adapted layers kept in 32 bits.
    block = tokens * ((6 * a.hidden + 4 * a.intermediate) * size + inputs * 4) + recipe["micro_batch"] * a.heads * sequence**2 * 4
    between = tokens * a.hidden * size * a.layers
    activations = between + block * (1 if recipe["gradient_checkpointing"] else a.layers)
    scored = tokens // 4 if device == "cuda" and system != "win32" else tokens  # answers are about a quarter of the sequence
    logits = SCORES * min(max(1, scored), TILE) * min(a.vocabulary, WORDS) * 4

    items = [
        {"key": "weights", "bytes": int(weights)},
        {"key": "adapter", "bytes": int(adapter_bytes)},
        {"key": "activations", "bytes": int(activations)},
        {"key": "logits", "bytes": int(logits)},
        {"key": "runtime", "bytes": 650 * MB if device == "cuda" else 500 * MB},  # processor: measured 0.48 GB with the micro model
    ]
    compute = _range(items)
    if device == "cuda":
        # Host side: Python, libraries and loading buffers. On Windows every graphics allocation is also
        # backed by committed memory, which is what fails first on a busy 16 GB computer.
        host = _range([{"key": "host", "bytes": 2650 * MB}])  # measured 2.59 to 2.61 GB with a model of 1 GB
        commit = _range([{"key": "host", "bytes": 3750 * MB}, {"key": "graphics", "bytes": compute["expected"]}])
        accelerator: dict[str, Any] | None = compute
    else:
        host, commit, accelerator = compute, _range([*items, {"key": "reserve", "bytes": 450 * MB}]), None
    checkpoint = adapter * 4 * 3 + 5 * MB
    return {
        "device": device,
        "precision": _precision(recipe, device),
        "adapter_parameters": adapter,
        "accelerator": accelerator,
        "memory": host,
        "commit": commit,
        "disk": int(checkpoint * (recipe["keep_checkpoints"] + 2) + 300 * MB),
    }
