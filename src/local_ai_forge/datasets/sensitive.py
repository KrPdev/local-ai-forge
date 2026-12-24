"""Find personal data and secrets before they reach a model that will memorise them.

Findings never contain the full value. Detection is a safety net based on patterns:
it cannot prove that a dataset is free of personal data, and the interface says so.
"""

from __future__ import annotations

import ipaddress
import re
from collections.abc import Callable
from typing import Any

_PLACEHOLDER_USERS = {"user", "username", "you", "your-name", "name", "me", "public", "default", "runner", "ubuntu", "app", "root", "example"}
_PLACEHOLDER_VALUES = re.compile(r"(?i)^(?:[<\[{*x.]|your|none$|null$|true$|false$|required|optional|changeme|example|\$)")


def _luhn(value: str) -> bool:
    digits = [int(c) for c in value if c.isdigit()]
    if not 13 <= len(digits) <= 19:
        return False
    total = sum(digits[-1::-2]) + sum(sum(divmod(2 * d, 10)) for d in digits[-2::-2])
    return total % 10 == 0


def _iban(value: str) -> bool:
    compact = value.replace(" ", "")
    if not 15 <= len(compact) <= 34:
        return False
    return int("".join(str(int(c, 36)) for c in compact[4:] + compact[:4])) % 97 == 1


def _real_mail(value: str) -> bool:
    domain = value.rsplit("@", 1)[1].lower()
    return domain not in ("example.com", "example.org", "example.net") and domain.rsplit(".", 1)[-1] not in ("example", "test", "invalid", "local", "localhost")


def _global_ip(value: str) -> bool:
    try:
        return ipaddress.ip_address(value).is_global
    except ValueError:
        return False


def _phone(value: str) -> bool:
    return 9 <= sum(c.isdigit() for c in value) <= 15


# (code, pattern, group that holds the value, extra check). First match wins when two overlap.
_RULES: list[tuple[str, re.Pattern[str], int, Callable[[str], bool] | None]] = [
    ("private_key", re.compile(r"-----BEGIN [A-Z ]*PRIVATE KEY-----(?:[\s\S]*?-----END [A-Z ]*PRIVATE KEY-----)?"), 0, None),
    (
        "api_key",
        re.compile(
            r"\b(?:hf_[A-Za-z0-9]{20,}|sk-[A-Za-z0-9_-]{20,}|gh[pousr]_[A-Za-z0-9]{30,}|github_pat_[A-Za-z0-9_]{30,}|glpat-[A-Za-z0-9_-]{20,}"
            r"|AKIA[0-9A-Z]{16}|AIza[0-9A-Za-z_-]{35}|xox[abprs]-[A-Za-z0-9-]{10,}|eyJ[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{10,}\.[A-Za-z0-9_-]{5,})"
        ),
        0,
        None,
    ),
    (
        "password",
        re.compile(r"(?i)\b(?:password|passwd|pwd|passphrase|mot de passe|client_secret|secret)\b\s*[:=]\s*[\"']?([^\s\"',;]{6,})"),
        1,
        lambda v: not _PLACEHOLDER_VALUES.match(v),
    ),
    ("email", re.compile(r"\b[A-Za-z0-9._%+-]+@[A-Za-z0-9-]+(?:\.[A-Za-z0-9-]+)*\.[A-Za-z]{2,}\b"), 0, _real_mail),
    ("iban", re.compile(r"\b[A-Z]{2}\d{2}(?: ?[A-Z0-9]{4}){2,7}(?: ?[A-Z0-9]{1,3})?\b"), 0, _iban),
    ("card_number", re.compile(r"(?<![\d.])\d(?:[ -]?\d){12,18}(?![\d.])"), 0, _luhn),
    ("phone", re.compile(r"(?<![\w+])\+\d{1,3}(?:[ .-]?\(?\d{1,4}\)?){2,5}(?!\w)|(?<![\w.])0[1-9](?:[ .-]\d{2}){4}(?![\w.])"), 0, _phone),
    ("public_ip", re.compile(r"(?<![\w.])(?<!version )(?:\d{1,3}\.){3}\d{1,3}(?![\w.-])"), 0, _global_ip),
    ("user_path", re.compile(r"(?i)(?:[A-Z]:\\Users\\|/home/|/Users/)([A-Za-z0-9._-]+)"), 1, lambda v: v.lower() not in _PLACEHOLDER_USERS),
]
CODES = tuple(rule[0] for rule in _RULES)


def scan(text: str) -> list[dict[str, Any]]:
    """Findings sorted by position: code, start, end and a masked excerpt."""
    found: list[dict[str, Any]] = []
    taken = bytearray(len(text))  # positions already explained by a rule that comes first
    for code, pattern, group, check in _RULES:
        for match in pattern.finditer(text):
            start, end = match.span(group)
            value = match[group]
            if 1 in taken[start:end] or (check and not check(value)):
                continue
            taken[start:end] = b"\x01" * (end - start)
            found.append({"code": code, "start": start, "end": end, "excerpt": f"{value[:2]}*** ({len(value)} characters)"})
    return sorted(found, key=lambda f: f["start"])


def redact(text: str) -> str:
    for finding in reversed(scan(text)):
        text = f"{text[: finding['start']]}[{finding['code'].upper()}]{text[finding['end'] :]}"
    return text
