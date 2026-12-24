"""Map arbitrary columns to the one record shape the rest of the application uses.

{"id", "group", "label", "split", "prompt": [{"role", "content"}, ...], "completion"}
"""

from __future__ import annotations

import re
from typing import Any

from ..errors import ForgeError
from .readers import issue

EMPTY: dict[str, Any] = {
    "kind": "prompt_completion",
    "prompt": None,
    "context": None,
    "completion": None,
    "messages": None,
    "system": None,
    "system_text": "",
    "id": None,
    "group": None,
    "label": None,
    "split": None,
}
_GUESSES = {
    "prompt": ("prompt", "instruction", "question", "query", "input_text", "user"),
    "completion": ("completion", "response", "output", "answer", "target", "assistant", "chosen"),
    "system": ("system", "system_prompt"),
    "id": ("id", "uid", "example_id"),
    "group": ("group", "family", "template", "cluster", "source_id"),
    "label": ("label", "category", "class", "verdict"),
    "split": ("split", "subset"),
}
_ROLES = {"human": "user", "user": "user", "gpt": "assistant", "assistant": "assistant", "model": "assistant", "system": "system"}
_CONTROL = re.compile(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]")
LONG_CHARS = 12_000


def suggest(fields: list[str]) -> dict[str, Any]:
    """Guess a mapping from column names. A guess is a proposal: the user confirms it."""
    by_name = {f.lower(): f for f in fields}
    mapping = dict(EMPTY)
    for key, names in _GUESSES.items():
        mapping[key] = next((by_name[n] for n in names if n in by_name), None)
    chat = next((by_name[n] for n in ("messages", "conversations", "conversation") if n in by_name), None)
    if chat:
        return {**mapping, "kind": "messages", "messages": chat, "prompt": None, "completion": None, "system": None}
    if "input" in by_name:
        slot = "context" if mapping["prompt"] else "prompt"
        mapping[slot] = by_name["input"]
    return mapping


def check_mapping(mapping: Any, fields: list[str]) -> dict[str, Any]:
    def wrong(message: str) -> ForgeError:
        return ForgeError("invalid_mapping", message, "Choose one of the columns of your file.")

    if not isinstance(mapping, dict) or set(mapping) - set(EMPTY):
        raise wrong("The mapping contains unknown keys.")
    full = {**EMPTY, **mapping}
    if full["kind"] not in ("prompt_completion", "messages"):
        raise wrong("The layout must be prompt_completion or messages.")
    if not isinstance(full["system_text"], str) or len(full["system_text"]) > 8000:
        raise wrong("The system text must be a text of at most 8000 characters.")
    for key in set(EMPTY) - {"kind", "system_text"}:
        if full[key] is not None and full[key] not in fields:
            raise wrong(f"The column {full[key]!r} does not exist.")
    needed = ("messages",) if full["kind"] == "messages" else ("prompt", "completion")
    for key in needed:
        if full[key] is None:
            raise wrong(f"Choose the column that contains the {key}.")
    return full


class _Bad(Exception):
    def __init__(self, code: str, message: str):
        super().__init__(message)
        self.code = code


def _text(row: dict, field: str, what: str) -> str:
    if field not in row or row[field] is None:
        raise _Bad("missing_field", f"the {what} column is missing")
    value = row[field]
    if isinstance(value, (int, float)) and not isinstance(value, bool):
        value = str(value)
    if not isinstance(value, str):
        raise _Bad("not_text", f"the {what} is not text")
    return value.replace("\r\n", "\n")


def _tag(row: dict, field: str | None) -> str | None:
    value = row.get(field) if field else None
    return str(value).strip()[:200] or None if isinstance(value, (str, int, float)) else None


def _chat(value: Any) -> tuple[list[dict[str, str]], str]:
    if not isinstance(value, list) or len(value) < 2:
        raise _Bad("bad_conversation", "the conversation needs at least a question and an answer")
    turns = []
    for turn in value:
        role = _ROLES.get(str(turn.get("role") or turn.get("from")).lower()) if isinstance(turn, dict) else None
        content = (turn.get("content") if "content" in turn else turn.get("value")) if role else None
        if role is None or not isinstance(content, str):
            raise _Bad("bad_conversation", "a turn has no known role or no text")
        turns.append({"role": role, "content": content.replace("\r\n", "\n")})
    body = turns[1:] if turns[0]["role"] == "system" else turns
    if any(t["role"] != ("user", "assistant")[i % 2] for i, t in enumerate(body)) or len(body) % 2:
        raise _Bad("bad_conversation", "turns must alternate user and assistant, and end with the assistant")
    return turns[:-1], turns[-1]["content"]


def _convert_row(row: dict, mapping: dict[str, Any]) -> tuple[list[dict[str, str]], str]:
    if mapping["kind"] == "messages":
        prompt, completion = _chat(row.get(mapping["messages"]))
    else:
        question = _text(row, mapping["prompt"], "prompt")
        if not question.strip():
            raise _Bad("empty_prompt", "the prompt is empty")
        if mapping["context"] and isinstance(row.get(mapping["context"]), str) and row[mapping["context"]].strip():
            question = f"{question}\n\n{row[mapping['context']]}"
        prompt, completion = [{"role": "user", "content": question}], _text(row, mapping["completion"], "completion")
    system = row.get(mapping["system"]) if mapping["system"] else mapping["system_text"]
    if isinstance(system, str) and system.strip() and prompt[0]["role"] != "system":
        prompt = [{"role": "system", "content": system}, *prompt]
    if not any(t["content"].strip() for t in prompt if t["role"] == "user"):
        raise _Bad("empty_prompt", "the prompt is empty")
    if not completion.strip():
        raise _Bad("empty_completion", "the expected answer is empty")
    return prompt, completion


def convert(rows: list[dict], mapping: dict[str, Any]) -> tuple[list[dict[str, Any]], list[dict[str, Any]]]:
    """Return canonical records and one issue for each unusable or suspicious row."""
    records, issues, seen = [], [], set()
    for number, row in enumerate(rows, 1):
        try:
            prompt, completion = _convert_row(row, mapping)
        except _Bad as bad:
            issues.append(issue(bad.code, number, f"Row {number}: {bad}."))
            continue
        given = _tag(row, mapping["id"])
        identifier = given or f"row-{number:06d}"
        if given and given in seen:
            issues.append(issue("duplicate_id", number, f"Row {number}: the identifier {given!r} is already used.", "warning"))
        if identifier in seen or identifier.startswith("forge:"):  # this prefix belongs to our own questions
            identifier = f"row-{number:06d}"
            while identifier in seen:
                identifier += "x"
        seen.add(identifier)
        everything = "\n".join([*(t["content"] for t in prompt), completion])
        if "\ufffd" in everything or _CONTROL.search(everything):
            issues.append(issue("broken_characters", number, f"Row {number}: contains unreadable characters.", "warning"))
        if len(everything) > LONG_CHARS:
            issues.append(issue("very_long", number, f"Row {number}: {len(everything)} characters, it may be left out of the training.", "warning"))
        records.append(
            {
                "id": identifier,
                "group": _tag(row, mapping["group"]),
                "label": _tag(row, mapping["label"]),
                "split": _tag(row, mapping["split"]),
                "prompt": prompt,
                "completion": completion,
            }
        )
    return records, issues


def body_text(record: dict[str, Any]) -> str:
    """The part of a prompt that makes it unique: every turn except the shared system text."""
    return "\n".join(t["content"] for t in record["prompt"] if t["role"] != "system")
