"""A short list of models with exact revisions, sizes, licences and checksums."""

from __future__ import annotations

import hashlib
import json
from functools import cache
from pathlib import Path
from typing import Any

from .. import fsio
from ..errors import not_found


@cache
def _content() -> dict[str, Any]:
    return json.loads(Path(__file__).with_name("catalog.json").read_text(encoding="utf-8"))


def entries() -> list[dict[str, Any]]:
    return _content()["models"]


def checked_on() -> str:
    return _content()["checked_on"]


def get(slug: str) -> dict[str, Any]:
    for entry in entries():
        if entry["slug"] == slug:
            return entry
    raise not_found("catalog model", slug)


def matches(path: Path, expected: dict[str, Any]) -> bool:
    """Compare a file with the checksum published by the hub (SHA-256, or the Git object id for small files)."""
    if not path.is_file() or path.stat().st_size != expected["size"]:
        return False
    if "sha256" in expected:
        return fsio.sha256_file(path) == expected["sha256"]
    data = path.read_bytes()
    return hashlib.sha1(b"blob %d\0" % len(data) + data, usedforsecurity=False).hexdigest() == expected["git_sha1"]
