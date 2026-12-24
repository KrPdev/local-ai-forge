"""Checkpoints that can be trusted: a hash manifest, written last, is what makes one valid."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import Any

from .. import fsio
from ..errors import ForgeError
from ..ids import now

MANIFEST = "checkpoint.json"


def seal(folder: Path, step: int, **facts: Any) -> dict[str, Any]:
    """`facts` holds the origin of the checkpoint, and `measured`: what the training has proven up to here.

    Called once every file of the checkpoint is written. A crash before this line leaves an invalid folder."""
    (folder / MANIFEST).unlink(missing_ok=True)
    manifest = {"step": step, "created_at": now(), "files": fsio.tree_manifest(folder), **facts}
    fsio.write_json(folder / MANIFEST, manifest)
    return manifest


def verify(folder: Path) -> dict[str, Any]:
    if not (folder / MANIFEST).is_file():
        raise ForgeError("checkpoint_incomplete", f"The checkpoint {folder.name} was never completed.", "Resume from an older one, or start again.")
    manifest = fsio.read_json(folder / MANIFEST)
    files = manifest.get("files") if isinstance(manifest, dict) else None
    if (
        not isinstance(files, list)
        or not files
        or type(manifest.get("step")) is not int
        or not all(isinstance(f, dict) and {"path", "size", "sha256"} <= set(f) for f in files)
    ):
        raise ForgeError("checkpoint_corrupt", f"The manifest of the checkpoint {folder.name} is unreadable.", "Resume from an older one, or start again.")
    if problems := fsio.verify_tree(folder, manifest["files"], ignore=frozenset({MANIFEST})):
        raise ForgeError(
            "checkpoint_corrupt",
            f"The checkpoint {folder.name} changed after it was written.",
            "Resume from an older one, or start again.",
            details=problems[:5],
        )
    return manifest


def origin(spec: dict[str, Any]) -> dict[str, Any]:
    """What a checkpoint must share with the job that resumes it."""
    return {"recipe": spec["recipe"], "model": spec["model"].get("fingerprint"), "dataset": (spec.get("dataset") or {}).get("fingerprint")}


def resumable(folder: Path, spec: dict[str, Any]) -> dict[str, Any]:
    manifest = verify(folder)
    for what, expected in origin(spec).items():
        if manifest.get(what) != expected:
            raise ForgeError(f"{what}_changed", f"This checkpoint was made with another {what}.", "Resume with the original settings, or start a new training.")
    return manifest


def listing(root: Path) -> list[dict[str, Any]]:
    """Every checkpoint with its state, most recent step first."""
    found = []
    for folder in (p for p in root.iterdir() if p.is_dir()) if root.is_dir() else ():
        try:
            manifest = verify(folder)
            found.append({"name": folder.name, "step": manifest["step"], "valid": True, "problem": None, "created_at": manifest["created_at"]})
        except ForgeError as error:
            digits = "".join(c for c in folder.name if c.isdigit())
            found.append({"name": folder.name, "step": int(digits or 0), "valid": False, "problem": error.code, "created_at": None})
    return sorted(found, key=lambda c: -c["step"])


def latest_valid(root: Path) -> Path | None:
    return next((root / c["name"] for c in listing(root) if c["valid"]), None)


def prune(root: Path, keep: int) -> None:
    """Remove the oldest checkpoints, never the only valid one."""
    valid = [c["name"] for c in listing(root) if c["valid"]]
    for name in valid[max(1, keep) :]:
        shutil.rmtree(root / name)
