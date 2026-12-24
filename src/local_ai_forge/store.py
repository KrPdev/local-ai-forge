"""Durable records in one SQLite file.

SQLite gives what a folder of JSON files cannot: atomic compare-and-set state
transitions when the interface and the command line work at the same time.
Large or shareable things (records, checkpoints, reports) stay in plain files.
"""

from __future__ import annotations

import json
import sqlite3
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import Any

from .errors import ForgeError, not_found
from .fsio import canonical_json
from .ids import check_id, new_id, now
from .jobs import state

SCHEMA_VERSION = 1
_SCHEMA = """
CREATE TABLE projects (
  id TEXT PRIMARY KEY, name TEXT NOT NULL, goal TEXT NOT NULL, task TEXT NOT NULL,
  config TEXT NOT NULL, revision INTEGER NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL);
CREATE TABLE datasets (
  id TEXT PRIMARY KEY, name TEXT NOT NULL, status TEXT NOT NULL CHECK (status IN ('draft','sealed')),
  fingerprint TEXT, info TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL);
CREATE TABLE models (
  id TEXT PRIMARY KEY, name TEXT NOT NULL, kind TEXT NOT NULL, path TEXT NOT NULL,
  fingerprint TEXT NOT NULL, info TEXT NOT NULL, created_at TEXT NOT NULL, updated_at TEXT NOT NULL);
CREATE TABLE jobs (
  id TEXT PRIMARY KEY, project_id TEXT REFERENCES projects(id), parent_id TEXT REFERENCES jobs(id),
  kind TEXT NOT NULL, state TEXT NOT NULL, spec TEXT NOT NULL, result TEXT, error TEXT,
  created_at TEXT NOT NULL, started_at TEXT, finished_at TEXT);
CREATE TABLE job_moves (
  job_id TEXT NOT NULL REFERENCES jobs(id), seq INTEGER NOT NULL, "from" TEXT, "to" TEXT NOT NULL,
  reason TEXT NOT NULL, at TEXT NOT NULL, PRIMARY KEY (job_id, seq));
CREATE TABLE checks (
  project_id TEXT PRIMARY KEY REFERENCES projects(id), inputs TEXT, result TEXT NOT NULL, at TEXT NOT NULL);
CREATE INDEX jobs_by_project ON jobs(project_id, created_at);
CREATE INDEX jobs_by_state ON jobs(state);
"""
_JSON_COLUMNS = ("config", "info", "spec", "result", "error")


def _row(row: sqlite3.Row) -> dict[str, Any]:
    out = dict(row)
    for column in _JSON_COLUMNS:
        if out.get(column) is not None:
            out[column] = json.loads(out[column])
    return out


class Store:
    def __init__(self, path: Path):
        self.path = Path(path)
        with self._open() as db:
            version = db.execute("PRAGMA user_version").fetchone()[0]
            if version > SCHEMA_VERSION:
                raise ForgeError(
                    "newer_workspace",
                    "This workspace was created by a newer version of Local AI Forge.",
                    "Update the application, or choose another workspace folder.",
                )
        if version == 0:
            with self._write() as db:  # checked again under the lock: two processes may start together
                if db.execute("PRAGMA user_version").fetchone()[0] == 0:
                    for statement in filter(str.strip, _SCHEMA.split(";")):
                        db.execute(statement)
                    db.execute(f"PRAGMA user_version = {SCHEMA_VERSION}")
            self._use_wal()

    def _use_wal(self) -> None:
        """Persistent setting, made once. SQLite ignores the busy timeout here, hence the retries."""
        for attempt in range(50):
            try:
                with self._open() as db:
                    db.execute("PRAGMA journal_mode = WAL")
                return
            except sqlite3.OperationalError:
                if attempt == 49:
                    raise
                time.sleep(0.02)

    @contextmanager
    def _open(self) -> Iterator[sqlite3.Connection]:
        db = sqlite3.connect(self.path, timeout=15, isolation_level=None)
        try:
            db.row_factory = sqlite3.Row
            db.execute("PRAGMA synchronous = FULL")
            db.execute("PRAGMA foreign_keys = ON")
            yield db
        finally:
            db.close()

    @contextmanager
    def _write(self) -> Iterator[sqlite3.Connection]:
        with self._open() as db:
            db.execute("BEGIN IMMEDIATE")
            try:
                yield db
            except BaseException:
                db.execute("ROLLBACK")
                raise
            db.execute("COMMIT")

    def _get(self, table: str, kind: str, identifier: str) -> dict[str, Any]:
        check_id(identifier, kind)
        with self._open() as db:
            row = db.execute(f"SELECT * FROM {table} WHERE id = ?", (identifier,)).fetchone()  # noqa: S608 - constant names
        if row is None:
            raise not_found(kind, identifier)
        return _row(row)

    # --- projects --------------------------------------------------------------

    def create_project(self, name: str, goal: str, task: str, config: dict | None = None) -> dict[str, Any]:
        identifier, at = new_id("project"), now()
        with self._write() as db:
            db.execute(
                "INSERT INTO projects VALUES (?,?,?,?,?,1,?,?)",
                (identifier, name, goal, task, canonical_json(config or {}), at, at),
            )
        return self.get_project(identifier)

    def get_project(self, identifier: str) -> dict[str, Any]:
        return self._get("projects", "project", identifier)

    def list_projects(self) -> list[dict[str, Any]]:
        with self._open() as db:
            return [_row(r) for r in db.execute("SELECT * FROM projects ORDER BY updated_at DESC, id DESC")]

    @staticmethod
    def _check_choices(db: sqlite3.Connection, config: dict[str, Any]) -> None:
        """What a project chooses still exists at the moment it is written."""
        for kind, query in (("dataset", "SELECT 1 FROM datasets WHERE id = ?"), ("model", "SELECT 1 FROM models WHERE id = ?")):
            chosen = config.get(f"{kind}_id")
            if chosen and db.execute(query, (chosen,)).fetchone() is None:
                raise not_found(kind, chosen)

    def update_project(self, identifier: str, changes: dict[str, Any], revision: int | None = None) -> dict[str, Any]:
        """Apply `changes`. With `revision`, refuse to overwrite somebody else's edit."""
        current = self.get_project(identifier)
        merged = {key: changes.get(key, current[key]) for key in ("name", "goal", "task", "config")}
        with self._write() as db:
            self._check_choices(db, merged["config"])
            done = db.execute(
                "UPDATE projects SET name=?, goal=?, task=?, config=?, revision=revision+1, updated_at=? WHERE id=? AND revision=?",
                (
                    merged["name"],
                    merged["goal"],
                    merged["task"],
                    canonical_json(merged["config"]),
                    now(),
                    identifier,
                    current["revision"] if revision is None else revision,
                ),
            )
            if done.rowcount != 1:
                raise ForgeError(
                    "edit_conflict",
                    "This project was changed somewhere else since you opened it.",
                    "Reload the project, then apply your change again.",
                    status=409,
                )
        return self.get_project(identifier)

    def duplicate_project(self, identifier: str, name: str | None = None) -> dict[str, Any]:
        source = self.get_project(identifier)
        return self.create_project(name or f"{source['name']} (copy)", source["goal"], source["task"], source["config"])

    def save_check(self, project_id: str, inputs: str | None, result: dict) -> None:
        """The last preflight of a project. Kept apart so that measuring never counts as an edit."""
        with self._write() as db:
            db.execute("INSERT OR REPLACE INTO checks VALUES (?,?,?,?)", (check_id(project_id, "project"), inputs, canonical_json(result), now()))

    def get_check(self, project_id: str) -> dict[str, Any] | None:
        with self._open() as db:
            row = db.execute("SELECT * FROM checks WHERE project_id = ?", (project_id,)).fetchone()
        return _row(row) if row else None

    # --- datasets and models -----------------------------------------------------

    def save_dataset(self, identifier: str, name: str, status: str, fingerprint: str | None, info: dict) -> dict[str, Any]:
        check_id(identifier, "dataset")
        at = now()
        with self._write() as db:
            row = db.execute("SELECT status FROM datasets WHERE id = ?", (identifier,)).fetchone()
            if row and row["status"] == "sealed":
                raise ForgeError("dataset_sealed", "A sealed dataset cannot change.", "Create a new version instead.", status=409)
            db.execute(
                "INSERT INTO datasets VALUES (?,?,?,?,?,?,?) ON CONFLICT(id) DO UPDATE SET "
                "name=excluded.name, status=excluded.status, fingerprint=excluded.fingerprint, info=excluded.info, updated_at=excluded.updated_at",
                (identifier, name, status, fingerprint, canonical_json(info), at, at),
            )
        return self.get_dataset(identifier)

    def get_dataset(self, identifier: str) -> dict[str, Any]:
        return self._get("datasets", "dataset", identifier)

    def list_datasets(self) -> list[dict[str, Any]]:
        with self._open() as db:
            return [_row(r) for r in db.execute("SELECT * FROM datasets ORDER BY created_at DESC, id DESC")]

    def save_model(self, name: str, kind: str, path: str, fingerprint: str, info: dict) -> dict[str, Any]:
        """Register a model folder. The same content at the same place keeps its identifier."""
        at = now()
        with self._write() as db:
            row = db.execute("SELECT id FROM models WHERE path = ? AND fingerprint = ?", (path, fingerprint)).fetchone()
            identifier = row["id"] if row else new_id("model")
            db.execute(
                "INSERT INTO models VALUES (?,?,?,?,?,?,?,?) ON CONFLICT(id) DO UPDATE SET "
                "name=excluded.name, info=excluded.info, updated_at=excluded.updated_at",
                (identifier, name, kind, path, fingerprint, canonical_json(info), at, at),
            )
        return self.get_model(identifier)

    def get_model(self, identifier: str) -> dict[str, Any]:
        return self._get("models", "model", identifier)

    def list_models(self) -> list[dict[str, Any]]:
        with self._open() as db:
            return [_row(r) for r in db.execute("SELECT * FROM models ORDER BY created_at DESC, id DESC")]

    # --- deleting ---------------------------------------------------------------------

    def forget(self, kind: str, identifier: str, jobs: list[str]) -> None:
        """Remove a row and the given jobs. What still depends on them makes the database refuse."""
        table = {"project": "projects", "dataset": "datasets", "model": "models"}.get(kind)
        marks = ",".join("?" * len(jobs))
        try:
            with self._write() as db:
                db.execute(f"DELETE FROM job_moves WHERE job_id IN ({marks})", jobs)  # noqa: S608 - values are bound
                db.execute(f"DELETE FROM jobs WHERE id IN ({marks})", jobs)  # noqa: S608
                if kind == "project":
                    db.execute("DELETE FROM checks WHERE project_id = ?", (identifier,))
                elif table:  # read in the same transaction: a project may have chosen it a moment ago
                    users = [r["name"] for r in db.execute("SELECT name, config FROM projects") if json.loads(r["config"]).get(f"{kind}_id") == identifier]
                    if users:
                        raise ForgeError("still_used", f"This {kind} is used by: {', '.join(sorted(users))}.", "Delete these projects first.", status=409)
                if table:
                    db.execute(f"DELETE FROM {table} WHERE id = ?", (check_id(identifier, kind),))  # noqa: S608 - constant names
        except sqlite3.IntegrityError:  # a job was created since the list was read
            raise ForgeError("job_active", "A job started using it in the meantime. Nothing was deleted.", "Stop the job first.", status=409) from None

    # --- jobs ----------------------------------------------------------------------

    def create_job(self, kind: str, project_id: str | None, spec: dict, parent_id: str | None = None, identifier: str | None = None) -> dict[str, Any]:
        identifier, at = identifier or new_id("job"), now()
        with self._write() as db:
            db.execute(
                "INSERT INTO jobs (id, project_id, parent_id, kind, state, spec, created_at) VALUES (?,?,?,?,?,?,?)",
                (identifier, project_id, parent_id, kind, state.QUEUED, canonical_json(spec), at),
            )
            db.execute("INSERT INTO job_moves VALUES (?,1,NULL,?,?,?)", (identifier, state.QUEUED, "created", at))
        return self.get_job(identifier)

    def get_job(self, identifier: str) -> dict[str, Any]:
        return self._get("jobs", "job", identifier)

    def list_jobs(self, project_id: str | None = None, kind: str | None = None, states: frozenset[str] | None = None) -> list[dict]:
        where, values = ["1=1"], []
        if project_id is not None:
            where.append("project_id = ?")
            values.append(project_id)
        if kind is not None:
            where.append("kind = ?")
            values.append(kind)
        if states:
            where.append(f"state IN ({','.join('?' * len(states))})")
            values += sorted(states)
        query = f"SELECT * FROM jobs WHERE {' AND '.join(where)} ORDER BY created_at, rowid"  # noqa: S608 - values are bound
        with self._open() as db:
            return [_row(r) for r in db.execute(query, values)]

    def job_moves(self, identifier: str) -> list[dict[str, Any]]:
        with self._open() as db:
            return [dict(r) for r in db.execute("SELECT * FROM job_moves WHERE job_id = ? ORDER BY seq", (identifier,))]

    def move_job(
        self, identifier: str, target: str, reason: str, *, expected: str | None = None, result: dict | None = None, error: dict | None = None
    ) -> dict[str, Any]:
        """Compare-and-set transition: legality is checked inside the write lock."""
        check_id(identifier, "job")
        at = now()
        with self._write() as db:
            row = db.execute("SELECT state FROM jobs WHERE id = ?", (identifier,)).fetchone()
            if row is None:
                raise not_found("job", identifier)
            current = row["state"]
            if (expected is not None and current != expected) or not state.can_move(current, target):
                raise ForgeError("illegal_transition", f"A {current} job cannot become {target}.", status=409, details={"from": current, "to": target})
            sets, values = ["state = ?"], [target]
            if target == state.RUNNING:
                sets.append("started_at = ?")
                values.append(at)
            if target in state.TERMINAL:
                sets.append("finished_at = ?")
                values.append(at)
            for column, value in (("result", result), ("error", error)):
                if value is not None:
                    sets.append(f"{column} = ?")
                    values.append(canonical_json(value))
            db.execute(f"UPDATE jobs SET {', '.join(sets)} WHERE id = ?", (*values, identifier))  # noqa: S608 - constant names
            db.execute(
                "INSERT INTO job_moves SELECT ?, MAX(seq) + 1, ?, ?, ?, ? FROM job_moves WHERE job_id = ?",
                (identifier, current, target, reason, at, identifier),
            )
        return self.get_job(identifier)
