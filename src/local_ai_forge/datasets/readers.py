"""Turn an uploaded file into rows. Bad lines are reported with their number, never guessed."""

from __future__ import annotations

import csv
import io
import json
from typing import Any

from ..errors import ForgeError

MAX_BYTES = 64 * 2**20
MAX_ROWS = 50_000
csv.field_size_limit(4 * 2**20)


def issue(code: str, row: int | None, message: str, severity: str = "error") -> dict[str, Any]:
    return {"code": code, "severity": severity, "row": row, "message": message}


def _decode(data: bytes) -> tuple[str, str]:
    if b"\x00" in data[:4096]:
        raise ForgeError("binary_file", "This file is not text.", "Export your data as JSONL or CSV in UTF-8.")
    try:
        return data.decode("utf-8-sig"), "utf-8"
    except UnicodeDecodeError:
        return data.decode("cp1252", errors="replace"), "windows-1252"


def _enough(count: int) -> None:
    if count > MAX_ROWS:
        raise ForgeError("too_many_rows", f"This file has more than {MAX_ROWS} rows.", "Keep a smaller, cleaner selection.", status=413)


def _json_lines(text: str) -> tuple[list[dict], list[dict]]:
    rows, issues = [], []
    for number, line in enumerate(io.StringIO(text, newline=None), 1):  # only real line ends: a text may contain U+2028
        _enough(len(rows) + len(issues))
        if not line.strip():
            continue
        try:
            value = json.loads(line)
        except (json.JSONDecodeError, RecursionError) as error:
            issues.append(issue("invalid_json", number, f"Line {number} is not valid JSON: {error}."))
            continue
        if isinstance(value, dict):
            rows.append(value)
        else:
            issues.append(issue("not_an_object", number, f"Line {number} is not a JSON object."))
    return rows, issues


def _json_array(text: str) -> tuple[list[dict], list[dict]]:
    try:
        value = json.loads(text)
    except (json.JSONDecodeError, RecursionError) as error:
        raise ForgeError("invalid_json", f"This file is not valid JSON: {error}.") from error
    if not isinstance(value, list):
        raise ForgeError("invalid_json", "A .json file must contain a list of objects.", "Use one JSON object per line and the .jsonl extension.")
    _enough(len(value))
    good = [v for v in value if isinstance(v, dict)]
    bad = [issue("not_an_object", i, f"Item {i} is not a JSON object.") for i, v in enumerate(value, 1) if not isinstance(v, dict)]
    return good, bad


def _table(text: str) -> tuple[list[dict], list[dict]]:
    header = text.split("\n", 1)[0]
    delimiter = max(",;\t|", key=header.count)
    reader = csv.reader(io.StringIO(text, newline=""), delimiter=delimiter)
    rows, issues, fields = [], [], None
    try:
        for cells in reader:
            _enough(len(rows) + len(issues))
            if fields is None:
                fields = [c.strip() for c in cells]
                if len(set(fields)) != len(fields) or not all(fields):
                    raise ForgeError("bad_header", "Every column needs a unique, non-empty name.", "Fix the first line of the file.")
            elif not any(cells):
                continue
            elif len(cells) != len(fields):
                issues.append(issue("wrong_cell_count", reader.line_num, f"Line {reader.line_num} has {len(cells)} cells instead of {len(fields)}."))
            else:
                rows.append(dict(zip(fields, cells, strict=True)))
    except csv.Error as error:
        raise ForgeError("invalid_csv", f"This CSV cannot be read: {error}.") from error
    return rows, issues


def read(data: bytes, filename: str) -> dict[str, Any]:
    if len(data) > MAX_BYTES:
        raise ForgeError("file_too_large", f"This file is larger than {MAX_BYTES // 2**20} MB.", "Split it, or keep the examples you need.", status=413)
    if not data.strip():
        raise ForgeError("empty_file", "This file is empty.")
    extension = filename.rsplit(".", 1)[-1].lower() if "." in filename else ""
    parsers = {"jsonl": _json_lines, "ndjson": _json_lines, "json": _json_array, "csv": _table, "tsv": _table}
    if extension not in parsers:
        raise ForgeError("unsupported_format", f"The format .{extension} is not supported.", "Use .jsonl, .json, .csv or .tsv.")
    text, encoding = _decode(data)
    rows, issues = parsers[extension](text)
    if encoding != "utf-8":
        issues.insert(0, issue("guessed_encoding", None, "The file is not UTF-8; it was read as Windows-1252. Check accented letters.", "warning"))
    fields: dict[str, None] = {}
    for row in rows[:2000]:
        fields.update(dict.fromkeys(row))
    return {"format": extension, "encoding": encoding, "fields": list(fields), "rows": rows, "issues": issues}
