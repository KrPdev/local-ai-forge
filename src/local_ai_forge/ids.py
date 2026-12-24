"""Identifiers that are safe to use as folder names on every platform."""

from __future__ import annotations

import re
import secrets
from datetime import UTC, datetime

from .errors import ForgeError

_ALPHABET = "0123456789abcdefghjkmnpqrstvwxyz"  # Crockford base 32: no i, l, o, u
_PATTERN = re.compile(r"([a-z]{2,10})-\d{8}-[0-9a-hjkmnp-tv-z]{10}")


def new_id(kind: str) -> str:
    day = datetime.now(UTC).strftime("%Y%m%d")
    return f"{kind}-{day}-{''.join(secrets.choice(_ALPHABET) for _ in range(10))}"


def check_id(value: object, kind: str) -> str:
    """Return the identifier unchanged, or refuse anything we did not generate."""
    match = _PATTERN.fullmatch(value) if isinstance(value, str) else None
    if not match or match[1] != kind:
        raise ForgeError("invalid_id", f"This is not a valid {kind} identifier.", "Copy the identifier from the list.")
    return match[0]


def now() -> str:
    return datetime.now(UTC).isoformat(timespec="milliseconds").replace("+00:00", "Z")
