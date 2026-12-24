"""Read safetensors headers with the standard library: names, types and shapes, never the weights."""

from __future__ import annotations

import json
import struct
from collections import Counter
from math import prod
from pathlib import Path
from typing import Any

from ..errors import ForgeError

BYTES = {"F64": 8, "I64": 8, "F32": 4, "I32": 4, "F16": 2, "BF16": 2, "I16": 2, "I8": 1, "U8": 1, "BOOL": 1, "F8_E4M3": 1, "F8_E5M2": 1}
MAX_HEADER = 32 * 2**20


def _bad(path: Path, detail: str) -> ForgeError:
    return ForgeError("invalid_weights", f"{path.name} is not a valid safetensors file: {detail}.", "Download the model again.")


def header(path: Path) -> dict[str, dict[str, Any]]:
    size = path.stat().st_size
    with open(path, "rb") as stream:
        prefix = stream.read(8)
        length = struct.unpack("<Q", prefix)[0] if len(prefix) == 8 else 0
        if not 2 <= length <= min(MAX_HEADER, size - 8):
            raise _bad(path, "impossible header length")
        try:
            content = json.loads(stream.read(length))
        except (UnicodeDecodeError, json.JSONDecodeError, RecursionError):
            raise _bad(path, "unreadable header") from None
    if not isinstance(content, dict):
        raise _bad(path, "unexpected header")
    content.pop("__metadata__", None)
    for name, info in content.items():
        try:
            shape, (start, end) = info["shape"], info["data_offsets"]
            sound = 0 <= start <= end <= size - 8 - length and end - start == prod(shape) * BYTES[info["dtype"]]
        except (KeyError, TypeError, ValueError):
            sound = False
        if not sound:
            raise _bad(path, f"inconsistent tensor {name!r}")
    end = 0
    for start, stop in sorted(info["data_offsets"] for info in content.values()):
        if start != end:  # the format allows neither holes nor bytes that are counted twice
            raise _bad(path, "tensors overlap or leave a hole")
        end = stop
    if end != size - 8 - length:
        raise _bad(path, "bytes are left over")
    return content


def summary(paths: list[Path]) -> dict[str, Any]:
    shapes: dict[str, list[int]] = {}
    by_type: Counter[str] = Counter()
    for path in paths:
        for name, info in header(path).items():
            shapes[name] = info["shape"]
            by_type[info["dtype"]] += prod(info["shape"])
    return {"parameters": sum(by_type.values()), "by_type": dict(sorted(by_type.items())), "shapes": shapes}
