"""Datasets on disk: a draft that can change, then a sealed version that cannot.

Draft:  rows.jsonl (raw rows) plus the decisions stored in the database.
Sealed: records.jsonl, splits.json, manifest.json and one fingerprint for the content.
"""

from __future__ import annotations

import hashlib
import threading
from typing import TYPE_CHECKING, Any

from .. import fsio
from ..errors import ForgeError
from ..ids import new_id, now
from . import readers, records
from .build import DEFAULTS, Built, build

if TYPE_CHECKING:
    from ..workspace import Workspace

FORMAT = 1


def content_fingerprint(records_sha256: str, splits_sha256: str) -> str:
    return fsio.digest({"format": FORMAT, "records": records_sha256, "splits": splits_sha256})


class DatasetStudio:
    def __init__(self, workspace: Workspace):
        self.space = workspace
        self._mutex = threading.RLock()  # two clicks must not write the same dataset at the same time

    def _folder(self, identifier: str):
        return self.space.path("datasets", identifier)

    def _draft(self, identifier: str) -> dict[str, Any]:
        dataset = self.space.store.get_dataset(identifier)
        if dataset["status"] != "draft":
            raise ForgeError("dataset_sealed", "A sealed dataset cannot change.", "Import a new version instead.", status=409)
        return dataset

    def _built(self, dataset: dict[str, Any]) -> Built:
        info = dataset["info"]
        return build(fsio.read_jsonl(self._folder(dataset["id"]) / "rows.jsonl"), info["decisions"], info["read_issues"])

    # --- draft ---------------------------------------------------------------------

    def import_file(self, name: str, filename: str, data: bytes) -> dict[str, Any]:
        read = readers.read(data, filename)
        if not read["rows"]:
            raise ForgeError("no_rows", "No usable row was found in this file.", details={"issues": read["issues"][:20]})
        mapping = records.suggest(read["fields"])
        complete = mapping["messages"] or (mapping["prompt"] and mapping["completion"])
        identifier = new_id("dataset")
        folder = self._folder(identifier)
        folder.mkdir(parents=True)
        fsio.write_jsonl(folder / "rows.jsonl", read["rows"])
        info = {
            "origin": {
                "kind": "file",
                "filename": filename.replace("\\", "/").rsplit("/", 1)[-1][:200],
                "sha256": hashlib.sha256(data).hexdigest(),
                "bytes": len(data),
                "format": read["format"],
                "encoding": read["encoding"],
                "imported_at": now(),
            },
            "fields": read["fields"],
            "read_issues": read["issues"][:200],
            "decisions": {
                **DEFAULTS,
                "mapping": mapping,
                "grouping": "field" if mapping["group"] else "near_duplicates",
                "split": {"field": mapping["split"]} if mapping["split"] else DEFAULTS["split"],
            },
            "mapping_confirmed": False,
            "report": None,
        }
        dataset = self.space.store.save_dataset(identifier, name.strip()[:120] or "Untitled dataset", "draft", None, info)
        return self._refresh(dataset) if complete else dataset

    def _refresh(self, dataset: dict[str, Any]) -> dict[str, Any]:
        info = {**dataset["info"], "report": self._built(dataset).report}
        return self.space.store.save_dataset(dataset["id"], dataset["name"], "draft", None, info)

    def decide(self, identifier: str, changes: dict[str, Any]) -> dict[str, Any]:
        """Record cleaning decisions and rebuild. The raw rows are never modified."""
        with self._mutex:
            return self._decide(identifier, changes)

    def _decide(self, identifier: str, changes: dict[str, Any]) -> dict[str, Any]:
        dataset = self._draft(identifier)
        if not isinstance(changes, dict) or set(changes) - set(DEFAULTS):
            raise ForgeError("invalid_decision", "Unknown setting for this dataset.")
        decisions = dict(dataset["info"]["decisions"])
        for key, value in changes.items():
            if key == "mapping":
                value = records.check_mapping(value, dataset["info"]["fields"])
            elif key == "details":
                if not isinstance(value, dict) or any(not isinstance(v, str) or len(v) > 2000 for v in value.values()) or set(value) - set(DEFAULTS["details"]):
                    raise ForgeError("invalid_decision", "Source, licence and note must be texts.")
                value = {**decisions["details"], **value}
            elif key == "split":
                value = self._check_split(value, dataset["info"]["fields"])
            elif key in ("drop", "acknowledged"):
                if not isinstance(value, list) or not all(isinstance(v, str) for v in value):
                    raise ForgeError("invalid_decision", f"{key} must be a list.")
            elif key == "redact" and not isinstance(value, bool):
                raise ForgeError("invalid_decision", "redact must be true or false.")
            decisions[key] = value
        return self._refresh({**dataset, "info": {**dataset["info"], "decisions": decisions, "mapping_confirmed": True}})

    def rename(self, identifier: str, name: str) -> dict[str, Any]:
        with self._mutex:
            dataset = self._draft(identifier)
            return self.space.store.save_dataset(identifier, name.strip()[:120] or dataset["name"], "draft", None, dataset["info"])

    @staticmethod
    def _check_split(value: Any, fields: list[str]) -> dict[str, Any]:
        problem = ForgeError("invalid_split", "Shares must add up to 100% and include train and test.")
        if not isinstance(value, dict):
            raise problem
        if value.get("field"):
            if value["field"] not in fields:
                raise ForgeError("invalid_split", f"The column {value['field']!r} does not exist.")
            return {"field": value["field"]}
        shares = {k: value.get(k, 0) for k in ("train", "validation", "test")}
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) or not 0 <= v <= 1 for v in shares.values()):
            raise problem
        if abs(sum(shares.values()) - 1) > 1e-6 or not shares["train"] or not shares["test"] or not isinstance(value.get("seed"), int):
            raise problem
        return {**shares, "seed": value["seed"]}

    # --- sealed ----------------------------------------------------------------------

    def seal(self, identifier: str) -> dict[str, Any]:
        """Freeze the content. From here on, any changed byte is detected."""
        with self._mutex:
            return self._seal(identifier)

    def _seal(self, identifier: str) -> dict[str, Any]:
        dataset = self._draft(identifier)
        if dataset["info"]["report"] is None:
            raise ForgeError("dataset_not_ready", "Choose the columns first.", details={"blocking": ["mapping"]})
        built = self._built(dataset)
        if built.report["blocking"]:
            raise ForgeError(
                "dataset_not_ready",
                "Some points must be settled before sealing.",
                "Settle each point of its report first.",
                details={"blocking": built.report["blocking"]},
            )
        info = {k: v for k, v in dataset["info"].items() if k != "read_issues"}
        sealed = self._write_sealed(identifier, dataset["name"], built, {**info, "report": built.report})
        (self._folder(identifier) / "rows.jsonl").unlink(missing_ok=True)
        return sealed

    def _write_sealed(self, identifier: str, name: str, built: Built, info: dict[str, Any]) -> dict[str, Any]:
        folder = self._folder(identifier)
        fsio.write_jsonl(folder / "records.jsonl", built.records)
        fsio.write_json(folder / "splits.json", built.splits)
        files = [{"path": n, "size": (folder / n).stat().st_size, "sha256": fsio.sha256_file(folder / n)} for n in ("records.jsonl", "splits.json")]
        fingerprint = content_fingerprint(files[0]["sha256"], files[1]["sha256"])
        manifest = {
            "format": FORMAT,
            "name": name,
            "fingerprint": fingerprint,
            "sealed_at": now(),
            "files": files,
            "origin": info["origin"],
            "decisions": info["decisions"],
            "splits": built.report["splits"],
        }
        fsio.write_json(folder / "manifest.json", manifest)
        return self.space.store.save_dataset(identifier, name, "sealed", fingerprint, {**info, "files": files})

    def install(self, name: str, built: Built, origin: dict[str, Any], details: dict[str, str]) -> dict[str, Any]:
        """Register content produced by the application itself (bundled corpus)."""
        existing = next(
            (
                d
                for d in self.space.store.list_datasets()
                if d["info"]["origin"].get("builtin") == origin["builtin"]
                and d["info"]["origin"].get("version") == origin["version"]
                and d["status"] == "sealed"
            ),
            None,
        )
        if existing and not self.verify(existing["id"]):
            return existing
        identifier = new_id("dataset")
        self._folder(identifier).mkdir(parents=True)
        decisions = {**DEFAULTS, "details": {**DEFAULTS["details"], **details}, "split": {"frozen": True}}
        return self._write_sealed(identifier, name, built, {"origin": origin, "fields": [], "decisions": decisions, "report": built.report})

    def verify(self, identifier: str) -> list[dict[str, str]]:
        """Problems found when comparing the files with the sealed fingerprints."""
        dataset = self.space.store.get_dataset(identifier)
        if dataset["status"] != "sealed":
            raise ForgeError("dataset_not_sealed", "This dataset is still a draft.", "Seal it first.", status=409)
        (self._folder(identifier) / "rows.jsonl").unlink(missing_ok=True)  # raw rows left by a crash during the sealing
        return fsio.verify_tree(self._folder(identifier), dataset["info"]["files"], ignore=frozenset({"manifest.json"}))

    def load(self, identifier: str, split: str) -> list[dict[str, Any]]:
        """Records of one split, after checking that the files are the ones that were sealed."""
        if problems := self.verify(identifier):
            raise ForgeError(
                "dataset_changed",
                "The files of this dataset changed after it was sealed.",
                "Import it again: results would not be comparable.",
                status=409,
                details=problems,
            )
        folder = self._folder(identifier)
        wanted = set(fsio.read_json(folder / "splits.json").get(split, []))
        return [r for r in fsio.read_jsonl(folder / "records.jsonl") if r["id"] in wanted]

    def preview(self, identifier: str, offset: int = 0, limit: int = 20, split: str | None = None) -> dict[str, Any]:
        dataset = self.space.store.get_dataset(identifier)
        folder = self._folder(identifier)
        if dataset["status"] == "sealed":
            data, made = fsio.read_jsonl(folder / "records.jsonl"), fsio.read_json(folder / "splits.json")
        elif dataset["info"]["report"] is None:
            rows = fsio.read_jsonl(folder / "rows.jsonl")
            return {"total": len(rows), "raw": True, "records": rows[offset : offset + limit]}
        else:
            built = self._built(dataset)
            data, made = built.records, built.splits
        owner = {i: name for name, ids in made.items() for i in ids}
        shown = [{**r, "split": owner.get(r["id"])} for r in data if split is None or owner.get(r["id"]) == split]
        return {"total": len(shown), "raw": False, "records": shown[offset : offset + limit]}
