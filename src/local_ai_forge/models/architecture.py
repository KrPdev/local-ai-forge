"""The few numbers of a transformer that decide whether it fits in memory."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from ..errors import ForgeError

# Dense decoder families with the same layer layout. "tested" means that this project trained,
# saved, reloaded and generated with that family; anything else is an expectation, and is shown as such.
FAMILIES = {"qwen2": "tested", "llama": "untested"}
TARGETS = {
    "attention": ("q_proj", "k_proj", "v_proj", "o_proj"),
    "attention+mlp": ("q_proj", "k_proj", "v_proj", "o_proj", "gate_proj", "up_proj", "down_proj"),
}


@dataclass(frozen=True)
class Architecture:
    family: str
    hidden: int
    layers: int
    heads: int
    kv_heads: int
    head_size: int
    intermediate: int
    vocabulary: int
    tied: bool
    context: int
    attention_bias: bool


def parse(config: dict[str, Any]) -> Architecture:
    try:
        hidden, heads = int(config["hidden_size"]), int(config["num_attention_heads"])
        family = str(config["model_type"])
        return Architecture(
            family=family,
            hidden=hidden,
            layers=int(config["num_hidden_layers"]),
            heads=heads,
            kv_heads=int(config.get("num_key_value_heads") or heads),
            head_size=int(config.get("head_dim") or hidden // heads),
            intermediate=int(config["intermediate_size"]),
            vocabulary=int(config["vocab_size"]),
            tied=bool(config.get("tie_word_embeddings", False)),
            context=int(config.get("max_position_embeddings") or 0),
            attention_bias=family == "qwen2" or bool(config.get("attention_bias", False)),
        )
    except (KeyError, TypeError, ValueError, ZeroDivisionError) as error:
        raise ForgeError("unreadable_config", f"The model configuration is incomplete: {error}.") from error


def linear_shapes(a: Architecture) -> dict[str, tuple[int, int]]:
    """(input, output) of every linear layer in one block."""
    queries, values = a.heads * a.head_size, a.kv_heads * a.head_size
    return {
        "q_proj": (a.hidden, queries),
        "k_proj": (a.hidden, values),
        "v_proj": (a.hidden, values),
        "o_proj": (queries, a.hidden),
        "gate_proj": (a.hidden, a.intermediate),
        "up_proj": (a.hidden, a.intermediate),
        "down_proj": (a.intermediate, a.hidden),
    }


def lora_shapes(a: Architecture, targets: str) -> dict[str, tuple[int, int]]:
    shapes = linear_shapes(a)
    return {name: shapes[name] for name in TARGETS[targets]}


def lora_parameters(a: Architecture, targets: str, rank: int) -> int:
    return a.layers * rank * sum(i + o for i, o in lora_shapes(a, targets).values())


def linear_parameters(a: Architecture) -> int:
    """Weights that 4-bit quantisation can shrink: the linear layers of the blocks."""
    return a.layers * sum(i * o for i, o in linear_shapes(a).values())


def total_parameters(a: Architecture) -> int:
    shapes = linear_shapes(a)
    biases = a.layers * sum(shapes[n][1] for n in ("q_proj", "k_proj", "v_proj")) if a.attention_bias else 0
    norms = (2 * a.layers + 1) * a.hidden
    return linear_parameters(a) + biases + norms + a.vocabulary * a.hidden * (1 if a.tied else 2)
