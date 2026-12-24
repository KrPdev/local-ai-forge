"""Exported and imported adapters. A folder counts only once another process has reloaded it."""

from __future__ import annotations

import shutil
from pathlib import Path
from typing import TYPE_CHECKING, Any

from . import bundle, fsio
from .errors import ForgeError, not_found
from .ids import check_id, new_id, now
from .jobs import state
from .library import evidence

if TYPE_CHECKING:
    from .environments import Environments
    from .jobs.supervisor import Supervisor
    from .library import ModelLibrary
    from .workspace import Workspace


class Exports:
    def __init__(self, space: Workspace, jobs: Supervisor, models: ModelLibrary, envs: Environments):
        self.space, self.store, self.jobs, self.models, self.envs = space, space.store, jobs, models, envs
        jobs.finishers["verify"] = self._verified

    # The local record is kept outside the bundle, so that a bundle stays identical wherever it goes.
    def _record_path(self, identifier: str) -> Path:
        return self.space.path("exports", f"{check_id(identifier, 'export')}.json")

    def _record(self, identifier: str) -> dict[str, Any]:
        path = self._record_path(identifier)
        if not path.is_file():
            raise not_found("export", identifier)
        return fsio.read_json(path)

    def _save(self, record: dict[str, Any]) -> dict[str, Any]:
        fsio.write_json(self._record_path(record["id"]), record)
        return record

    # --- looking ------------------------------------------------------------------------------

    def _view(self, record: dict[str, Any]) -> dict[str, Any]:
        """The status is derived: a check that died can never look like a success."""
        status, error = record["status"], None
        if status == "checking":
            try:
                job = self.store.get_job(record["job_id"])
            except ForgeError:  # it went with the project or the model it belonged to
                return {**record, "status": "unverified", "error": None}
            if job["state"] in state.TERMINAL and job["state"] != state.SUCCEEDED:
                status, error = "failed", job["error"] or {"code": job["state"], "message": f"The check was {job['state']}."}
        return {**record, "status": status, "error": error}

    def listing(self) -> list[dict[str, Any]]:
        found = [self._view(fsio.read_json(p)) for p in self.space.path("exports").glob("export-*.json")]
        return sorted(found, key=lambda r: r["created_at"], reverse=True)

    def info(self, identifier: str) -> dict[str, Any]:
        record = self._record(identifier)
        folder = self.space.path("exports", identifier)
        manifest = self._intact(record) if (folder / bundle.MANIFEST).is_file() else None
        size = sum(f["size"] for f in manifest["files"]) if manifest else None
        return {**self._view(record), "manifest": manifest, "bytes": size, "path": fsio.shown(folder)}

    def _intact(self, record: dict[str, Any]) -> dict[str, Any]:
        """A bundle that was rewritten together with its manifest is consistent with itself. Our own record is not fooled."""
        folder = self.space.path("exports", record["id"])
        manifest = bundle.check(folder)
        if record["manifest_sha256"] and fsio.sha256_file(folder / bundle.MANIFEST) != record["manifest_sha256"]:
            raise ForgeError("bundle_damaged", "This export was rewritten after it was checked.", "Import or export it again.")
        return manifest

    def file(self, identifier: str) -> Path:
        """A new zip for one download, made from files that were just checked. The caller deletes it."""
        record = self._record(identifier)
        if self._view(record)["status"] != "verified":
            raise ForgeError("export_not_verified", "This export was not verified on this computer.", "Check it first.", status=409)
        self._intact(record)
        return bundle.pack(self.space.path("exports", identifier), self.space.path("cache", f"{identifier}-{fsio.secrets.token_hex(4)}.zip"))

    # --- making --------------------------------------------------------------------------------------

    def create(self, training: dict[str, Any], facts: dict[str, Any], report: dict[str, Any] | None, evaluation_id: str | None) -> dict[str, Any]:
        identifier = new_id("export")
        folder = self.space.path("exports", identifier)
        try:
            bundle.prepare(folder, self.jobs.folder(training["id"]) / "adapter", facts, report)
        except BaseException:
            shutil.rmtree(folder, ignore_errors=True)
            raise
        record = {"id": identifier, "name": facts["name"], "origin": "made_here", "created_at": now(), "evidence": facts["evidence"], "status": "checking"}
        record |= {"project_id": training["project_id"], "training_id": training["id"], "evaluation_id": evaluation_id, "manifest_sha256": None}
        return self._check(record, training["spec"], facts, training["id"])

    def _check(self, record: dict[str, Any], spec: dict[str, Any], facts: dict[str, Any] | None, parent: str | None) -> dict[str, Any]:
        """Another process loads the exported files and must obtain the recorded text."""
        folder = self.space.path("exports", record["id"])
        kept = {k: spec.get(k) for k in ("backend", "environment", "evidence", "device", "model")}
        known = {p["id"] for p in self.store.list_projects()}
        project = record["project_id"] if record.get("project_id") in known else None  # an export outlives its project
        job = self.jobs.submit("verify", project, {**kept, "adapter": {"path": str(folder)}, "export_id": record["id"], "facts": facts}, parent)
        return self._save({**record, "status": "checking", "job_id": job["id"]})

    def _verified(self, job: dict[str, Any], result: dict[str, Any]) -> dict[str, Any]:
        record, reload = self._record(job["spec"]["export_id"]), result["reload"]
        folder = self.space.path("exports", record["id"])
        proof = {**reload, "at": now(), "device": result.get("device")}
        if job["spec"]["facts"]:
            bundle.seal(folder, job["spec"]["facts"], proof)
        elif not reload["of"] or reload["identical"] != reload["of"]:
            raise ForgeError(
                "export_not_identical",
                f"This adapter gave the recorded text for {reload['identical']} of {reload['of']} samples on this computer.",
                "It may still work, but it is not proven here. Another processor or library version can explain small differences.",
            )
        bundle.check(folder)
        self._save({**record, "status": "verified", "verified_at": now(), "manifest_sha256": fsio.sha256_file(folder / bundle.MANIFEST)})
        return {**result, "export_id": record["id"]}

    # --- deleting ---------------------------------------------------------------------------------------

    def paths(self, identifier: str) -> list[Path]:
        self._record(identifier)
        return [self._record_path(identifier), self.space.path("exports", identifier)]

    def release(self, project_id: str) -> None:
        """The project is gone. Its verified exports stay, on their own."""
        for record in self.listing():
            if record["project_id"] == project_id:
                kept = {k: v for k, v in record.items() if k != "error"}
                self._save({**kept, "project_id": None, "training_id": None, "evaluation_id": None, "job_id": None})

    # --- receiving -------------------------------------------------------------------------------------

    def import_file(self, archive: Path) -> dict[str, Any]:
        identifier = new_id("export")
        manifest = bundle.unpack(archive, self.space.path("exports", identifier))
        record = {"id": identifier, "name": manifest["name"], "origin": "imported", "created_at": now(), "evidence": manifest["evidence"]}
        record |= {"project_id": None, "training_id": None, "evaluation_id": None, "status": "unverified", "job_id": None}
        record["manifest_sha256"] = fsio.sha256_file(self.space.path("exports", identifier, bundle.MANIFEST))
        self._save(record)
        return self.verify(identifier, quiet=True)

    def verify(self, identifier: str, quiet: bool = False) -> dict[str, Any]:
        """Prove again that the files load and speak. Needs the exact base model on this computer."""
        record = self._record(identifier)
        manifest = self._intact(record)
        if manifest["evidence"] == "simulation":
            self.models.simulation()
        base = next((m for m in self.store.list_models() if m["fingerprint"] == manifest["base_model"]["fingerprint"]), None)
        if base and evidence(base) != manifest["evidence"] and {evidence(base), manifest["evidence"]} & {"simulation", "micro"}:
            raise bundle.invalid("its label does not match the base model it was made with")
        environment = self.envs.best()
        reason = None if base else "base_missing"
        if base and manifest["evidence"] != "simulation" and not environment["ready"]:
            reason = "environment_missing"
        if reason:
            record = self._save({**record, "status": "unverified", "reason": reason, "job_id": None})
            if quiet:
                return self._view(record)
            wanted = manifest["base_model"].get("repo") or manifest["base_model"]["name"]
            if reason == "base_missing":
                raise ForgeError(
                    "base_missing",
                    f"The base model {wanted} is not on this computer.",
                    "Add it on the Models page or with `laforge model`, then check again.",
                    status=409,
                )
            self.envs.python(environment["name"])
        self.models.intact(base)
        simulated = manifest["evidence"] == "simulation"
        spec = {
            "backend": "simulation" if simulated else "transformers",
            "environment": None if simulated else environment["name"],
            "evidence": manifest["evidence"],
            "device": "cpu" if simulated else environment["device"],
            "model": self.models.reference(base),
        }
        return self._view(self._check({k: v for k, v in record.items() if k != "reason"}, spec, None, None))
