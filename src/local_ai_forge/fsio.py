"""File primitives: atomic writes, fingerprints and paths that cannot escape.

Every file the application owns goes through this module, so the guarantees
(no half-written JSON, no traversal, no link followed) live in one place.
"""

from __future__ import annotations

import hashlib
import json
import os
import re
import secrets
import stat
import time
from collections.abc import Iterator
from pathlib import Path
from typing import Any

from .errors import ForgeError

_NAME = re.compile(r"[A-Za-z0-9_][A-Za-z0-9._-]{0,119}")
_DEVICES = {"con", "prn", "aux", "nul", *(f"com{i}" for i in range(1, 10)), *(f"lpt{i}" for i in range(1, 10))}
_LINK_TAGS = {getattr(stat, "IO_REPARSE_TAG_SYMLINK", -1), getattr(stat, "IO_REPARSE_TAG_MOUNT_POINT", -1)}
CHUNK = 1 << 20


def unsafe(detail: str) -> ForgeError:
    return ForgeError("unsafe_path", f"Refused path: {detail}.", "Use a plain folder inside the workspace, without links.")


# --- paths -----------------------------------------------------------------


def is_link(path: Path) -> bool:
    """True for symlinks and Windows junctions, false for cloud placeholders."""
    try:
        info = os.lstat(path)
    except (FileNotFoundError, NotADirectoryError):
        return False
    return stat.S_ISLNK(info.st_mode) or getattr(info, "st_reparse_tag", 0) in _LINK_TAGS


def check_name(name: object) -> str:
    if not isinstance(name, str) or not _NAME.fullmatch(name) or name.endswith("."):
        raise unsafe(f"{name!r} is not a plain file name")
    if name.split(".")[0].lower() in _DEVICES:
        raise unsafe(f"{name!r} is a reserved device name")
    return name


def safe_child(root: Path, *names: str) -> Path:
    """Join plain names under `root`; refuse anything that could leave it."""
    if not names:
        raise unsafe("empty path")
    path = Path(root)
    for name in names:
        path = path / check_name(name)
        if is_link(path):
            raise unsafe(f"{path.name!r} is a link")
    return path


def walk_files(root: Path) -> Iterator[Path]:
    """Yield regular files in a stable order; refuse links instead of following them."""
    if is_link(root):
        raise unsafe(f"{root.name!r} is a link")
    for entry in sorted(root.iterdir(), key=lambda p: p.name):
        if is_link(entry):
            raise unsafe(f"{entry.name!r} is a link")
        if entry.is_dir():
            yield from walk_files(entry)
        elif entry.is_file():
            yield entry


def shown(path: Path | str) -> str:
    """A path for people: the user folder, and so the user name, becomes ~."""
    text, home = str(path), str(Path.home())
    return "~" + text[len(home) :] if len(home) > 3 and text.lower().startswith(home.lower()) else text


# --- fingerprints ------------------------------------------------------------


def canonical_json(value: Any) -> str:
    try:
        return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"), allow_nan=False)
    except (TypeError, ValueError) as error:
        raise ForgeError("not_serialisable", f"This value cannot be stored: {error}.", status=500) from error


def digest(value: Any) -> str:
    return hashlib.sha256(canonical_json(value).encode("utf-8")).hexdigest()


def sha256_file(path: Path) -> str:
    result = hashlib.sha256()
    with open(path, "rb") as stream:
        while block := stream.read(CHUNK):
            result.update(block)
    return result.hexdigest()


def tree_manifest(root: Path) -> list[dict[str, Any]]:
    """Path, size and SHA-256 of every file below `root`."""
    return [{"path": p.relative_to(root).as_posix(), "size": p.stat().st_size, "sha256": sha256_file(p)} for p in walk_files(root)]


def verify_tree(root: Path, manifest: list[dict[str, Any]], ignore: frozenset[str] = frozenset()) -> list[dict[str, str]]:
    """Compare a folder with its manifest. An empty list means it is intact."""
    actual = {p.relative_to(root).as_posix(): p for p in walk_files(root)}
    problems = []
    for entry in manifest:
        path = actual.pop(entry["path"], None)
        if path is None:
            problems.append({"path": entry["path"], "problem": "missing"})
        elif path.stat().st_size != entry["size"] or sha256_file(path) != entry["sha256"]:
            problems.append({"path": entry["path"], "problem": "changed"})
    problems += [{"path": name, "problem": "unexpected"} for name in actual if name not in ignore]
    return problems


# --- reading and writing -----------------------------------------------------


def _patiently(action, attempts: int = 12):
    """Retry on Windows sharing violations (antivirus, or a reader polling the file)."""
    for attempt in range(attempts):
        try:
            return action()
        except PermissionError:
            if attempt == attempts - 1:
                raise
            time.sleep(0.01 * 2 ** min(attempt, 5))


def write_bytes(path: Path, data: bytes) -> None:
    """Write next to the target, flush to disk, then rename over it."""
    temporary = path.with_name(f".{path.name}.{secrets.token_hex(4)}.tmp")
    try:
        with open(temporary, "xb") as stream:
            stream.write(data)
            stream.flush()
            os.fsync(stream.fileno())
        _patiently(lambda: os.replace(temporary, path))
    finally:
        temporary.unlink(missing_ok=True)
    sync_folder(path.parent)


def sync_folder(folder: Path) -> None:
    if os.name == "posix":
        descriptor = os.open(folder, os.O_RDONLY)
        try:
            os.fsync(descriptor)
        finally:
            os.close(descriptor)


def write_text(path: Path, text: str) -> None:
    write_bytes(path, text.encode("utf-8"))


def write_json(path: Path, value: Any) -> None:
    canonical_json(value)  # refuse NaN and unknown types before touching the disk
    write_text(path, json.dumps(value, ensure_ascii=False, indent=2) + "\n")


def read_json(path: Path) -> Any:
    try:
        return json.loads(_patiently(lambda: path.read_bytes()).decode("utf-8"))
    except FileNotFoundError:
        raise ForgeError("missing_file", f"The file {path.name} does not exist.", status=404) from None
    except (UnicodeDecodeError, json.JSONDecodeError) as error:
        raise ForgeError("corrupt_file", f"The file {path.name} is not valid JSON: {error}.") from error


def write_jsonl(path: Path, rows: list[Any]) -> None:
    write_text(path, "".join(canonical_json(row) + "\n" for row in rows))


def read_jsonl(path: Path) -> list[Any]:
    rows = []
    for number, line in enumerate(path.read_bytes().decode("utf-8").split("\n"), 1):  # not splitlines(): a text may contain U+2028
        if line.strip():
            try:
                rows.append(json.loads(line))
            except json.JSONDecodeError as error:
                raise ForgeError("corrupt_file", f"{path.name}, line {number}: {error}.") from error
    return rows
