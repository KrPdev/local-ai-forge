"""Launch workers, follow them, and record only what can be proven.

One supervisor drives a workspace. If the application dies, workers keep running and
the next session adopts them. A job is never relaunched automatically: when the truth
is unknown the job becomes `interrupted` and the user decides.
"""

from __future__ import annotations

import logging
import subprocess
import sys
import threading
import time
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

from .. import fsio
from ..errors import ForgeError
from ..ids import new_id, now
from ..workspace import Workspace
from . import protocol, state

BOOTSTRAP = Path(__file__).resolve().parents[1] / "worker" / "bootstrap.py"
log = logging.getLogger(__name__)


def _current_python(_job: dict[str, Any]) -> str:
    return sys.executable


class Supervisor:
    def __init__(
        self,
        space: Workspace,
        *,
        grace_seconds: float = 120,
        late_seconds: float = 30,
        python_for: Callable[[dict], str] = _current_python,
        finishers: dict[str, Callable[[dict, dict], dict]] | None = None,
    ):
        self.space, self.store = space, space.store
        self.grace, self.late = grace_seconds, late_seconds
        self.python_for = python_for
        self.finishers = finishers or {}
        self.born = now()
        self._lock = protocol.FileLock(space.home / "supervisor.lock")
        self._own: dict[str, subprocess.Popen] = {}
        self._cancel_seen: dict[str, float] = {}
        self._mutex = threading.RLock()
        self._stop = threading.Event()
        self._thread: threading.Thread | None = None

    def folder(self, identifier: str) -> Path:
        return self.space.path("jobs", identifier)

    # --- requests: valid from any process, also while another one supervises ---------------

    def submit(
        self, kind: str, project_id: str | None, spec: dict[str, Any], parent_id: str | None = None, *, inputs: dict[str, list[dict]] | None = None
    ) -> dict[str, Any]:
        """`inputs` are the only records the worker will see: a training job never receives the test split."""
        identifier = new_id("job")
        folder = self.folder(identifier)
        folder.mkdir()
        if inputs:
            (folder / "input").mkdir()
            for name, rows in inputs.items():
                fsio.write_jsonl(folder / "input" / f"{fsio.check_name(name)}.jsonl", rows)
        envelope = {"protocol": protocol.VERSION, "job_id": identifier, "nonce": fsio.secrets.token_hex(16), "kind": kind, "created_at": now(), "spec": spec}
        fsio.write_json(folder / protocol.SPEC, envelope)  # before the database row: a queued job always has its file
        return self.store.create_job(kind, project_id, spec, parent_id, identifier)

    def cancel(self, identifier: str, *, force: bool = False) -> dict[str, Any]:
        job = self.store.get_job(identifier)
        if job["state"] == state.QUEUED:
            try:
                return self.store.move_job(identifier, state.CANCELLED, "cancelled before it started", expected=state.QUEUED)
            except ForgeError:  # it started in the meantime
                job = self.store.get_job(identifier)
        if job["state"] in state.TERMINAL:
            raise ForgeError("job_finished", f"This job is already {job['state']}.", status=409)
        fsio.write_json(self.folder(identifier) / protocol.CANCEL, {"requested_at": now(), "force": force})
        if job["state"] == state.RUNNING:
            job = self._record_cancel(identifier, "cancellation requested")
        return job

    def _record_cancel(self, identifier: str, reason: str) -> dict[str, Any]:
        """The program that asks and the one that supervises may both record it: the second one finds it done."""
        try:
            return self.store.move_job(identifier, state.CANCEL_REQUESTED, reason, expected=state.RUNNING)
        except ForgeError as error:
            if error.code != "illegal_transition":
                raise
            return self.store.get_job(identifier)

    def events(self, identifier: str, after: int = 0, limit: int = 5000) -> list[dict[str, Any]]:
        return protocol.read_events(self.folder(identifier) / protocol.EVENTS, after, limit)

    def heartbeat(self, identifier: str) -> dict[str, Any] | None:
        try:
            return fsio.read_json(self.folder(identifier) / protocol.HEARTBEAT)
        except ForgeError:
            return None

    def log_tail(self, identifier: str, limit: int = 20_000) -> str:
        try:
            data = (self.folder(identifier) / protocol.LOG).read_bytes()
        except FileNotFoundError:
            return ""
        return data[-limit:].decode("utf-8", errors="replace")

    # --- supervision ------------------------------------------------------------------------

    def tick(self) -> None:
        """One round: follow active jobs, then start the next one if nothing runs."""
        with self._mutex:
            if not self._lock.held:
                if not self._lock.acquire():
                    raise ForgeError("already_running", "Local AI Forge is already open on this workspace.", "Use the window that is already open.", status=409)
                self._reconcile()
            active = self.store.list_jobs(states=state.ACTIVE)
            for job in active:
                self._follow(job)
            if not self.store.list_jobs(states=state.ACTIVE):
                queued = self.store.list_jobs(states=frozenset({state.QUEUED}))
                if queued:
                    self._launch(queued[0])

    def settle(self) -> None:
        """Record the end of workers that died with their session. Starts nothing, and does nothing while another session supervises."""
        with self._mutex:
            if self._lock.held or not self._lock.acquire():
                return
            try:
                for job in self.store.list_jobs(states=state.ACTIVE):
                    if job["state"] == state.CANCEL_REQUESTED or not self._still_there(job):
                        self._follow(job)
            finally:
                self._lock.release()

    def _reconcile(self) -> None:
        """First round of a session: settle what the previous one left behind."""
        for job in self.store.list_jobs(states=frozenset({state.QUEUED})):
            if job["created_at"] < self.born:
                error = ForgeError("never_started", "The application closed before this job started.", "Start it again if you still need it.")
                self.store.move_job(job["id"], state.INTERRUPTED, "queued in a previous session, never started", expected=state.QUEUED, error=error.as_dict())

    def _launch(self, job: dict[str, Any]) -> None:
        folder = self.folder(job["id"])
        try:
            self.store.move_job(job["id"], state.RUNNING, "worker started", expected=state.QUEUED)
        except ForgeError:
            return  # cancelled a moment ago
        flags: dict[str, Any] = {"start_new_session": True}
        if sys.platform == "win32":  # no console window, survives the closing of ours, leaves the PC responsive
            flags = {"creationflags": subprocess.CREATE_NO_WINDOW | subprocess.CREATE_NEW_PROCESS_GROUP | subprocess.BELOW_NORMAL_PRIORITY_CLASS}
        try:
            command = [self.python_for(job), "-I", "-X", "utf8", str(BOOTSTRAP), "--job-dir", str(folder)]
            with open(folder / protocol.LOG, "ab") as stream:
                self._own[job["id"]] = subprocess.Popen(
                    command,
                    cwd=folder,
                    env=protocol.clean_environment(self.space.home / "cache", job["kind"]),
                    stdin=subprocess.DEVNULL,
                    stdout=stream,
                    stderr=subprocess.STDOUT,
                    **flags,
                )
        except (OSError, ForgeError) as error:
            detail = error.as_dict() if isinstance(error, ForgeError) else ForgeError("worker_start_failed", f"The worker could not start: {error}.").as_dict()
            self.store.move_job(job["id"], state.FAILED, "worker could not start", error=detail)

    def _follow(self, job: dict[str, Any]) -> None:
        identifier = job["id"]
        process = self._own.get(identifier)
        if job["state"] == state.RUNNING and (self.folder(identifier) / protocol.CANCEL).exists():
            # The request was written, then the application died before it told the database.
            job = self._record_cancel(identifier, "cancellation found on the disk")
            if job["state"] in state.TERMINAL:
                return
        alive = process.poll() is None if process else self._still_there(job)
        if alive:
            if job["state"] == state.CANCEL_REQUESTED:
                self._press(job, process)
            return
        self._own.pop(identifier, None)
        forced = self._cancel_seen.pop(identifier, None) == float("-inf")
        self._settle(job, process.returncode if process else None, forced)

    def _still_there(self, job: dict[str, Any]) -> bool:
        """For a job of an earlier session, whose process we do not hold. The lock is the only proof of life."""
        folder = self.folder(job["id"])
        if protocol.is_held(folder / protocol.LOCK):
            return True
        if (folder / protocol.HEARTBEAT).exists():  # written once the lock is taken: it was at work, and it is gone
            return False
        age = (datetime.fromisoformat(now()) - datetime.fromisoformat(job["started_at"])).total_seconds()
        if age < self.late:
            return True  # launched a moment ago by a session that died: it may still be starting
        # From now on a worker that arrives late finds this file and leaves. If it took the lock first, it is alive.
        fsio.write_json(folder / protocol.ABANDONED, {"at": now()})
        return protocol.is_held(folder / protocol.LOCK)

    def _press(self, job: dict[str, Any], process: subprocess.Popen | None) -> None:
        """Give a cancelled worker time to save its work, then stop it."""
        identifier = job["id"]
        first = self._cancel_seen.setdefault(identifier, time.monotonic())
        try:
            force = fsio.read_json(self.folder(identifier) / protocol.CANCEL).get("force", False)
        except ForgeError:
            force = False
        if first != float("-inf") and (force or time.monotonic() - first > self.grace):
            self._cancel_seen[identifier] = float("-inf")
            beat = self.heartbeat(identifier) or {}
            for pid in {process.pid if process else None, beat.get("pid")} - {None}:
                protocol.kill_tree(pid)

    def _settle(self, job: dict[str, Any], exit_code: int | None, forced: bool) -> None:
        """Turn the files left by a finished worker into a final state."""
        cancelling = job["state"] == state.CANCEL_REQUESTED
        target, reason, result, error = state.FAILED, "", None, None
        try:
            result = self._result(job["id"])
            status = result["status"]
            if status == "succeeded":
                self.check_outputs(job["id"], result.get("outputs", []))
                if exit_code not in (0, None):
                    result["warning"] = f"The process ended with code {exit_code} after its result was written and verified."
                if finisher := self.finishers.get(job["kind"]):
                    result = finisher(job, result)
                target, reason = state.SUCCEEDED, "result verified"
            elif status == "cancelled" and cancelling:
                target, reason = state.CANCELLED, "the worker stopped cleanly"
            else:
                error = result.get("error") or {"code": "unexplained_failure", "message": "The worker failed without an explanation."}
                target, reason = state.FAILED, error["code"]
        except ForgeError as caught:
            if caught.code == "missing_file" and forced:
                target, reason, result = state.CANCELLED, f"stopped by force after {self.grace:g} seconds or on request", {"forced": True}
            elif caught.code == "missing_file" and exit_code is None:
                target, reason = state.INTERRUPTED, "the worker disappeared while the application was closed"
                error = ForgeError(
                    "worker_vanished",
                    "The worker stopped while the application was closed. Its last steps are unknown.",
                    "Resume from the last verified checkpoint, or start again.",
                ).as_dict()
            elif caught.code == "missing_file" and cancelling:
                target, reason = state.INTERRUPTED, "the worker stopped without confirming the cancellation"
                error = ForgeError("cancel_unconfirmed", "The worker stopped before confirming the cancellation.").as_dict()
            elif caught.code == "missing_file":
                target, reason = state.FAILED, f"worker exited with code {exit_code}"
                error = ForgeError(
                    "worker_crashed",
                    f"The worker stopped unexpectedly (code {exit_code}).",
                    "If a checkpoint was saved, resume from it. Otherwise read the end of the journal, then start again.",
                    details={"exit_code": exit_code, "journal": self.log_tail(job["id"], 1500)},
                ).as_dict()
            else:
                target, reason, error = state.FAILED, caught.code, caught.as_dict()
        except Exception as caught:
            log.exception("could not settle job %s", job["id"])
            target, reason = state.FAILED, "the result could not be processed"
            error = ForgeError("result_processing_failed", f"The result could not be processed: {caught}.").as_dict()
        self.store.move_job(job["id"], target, reason, result=result, error=error)

    def _result(self, identifier: str) -> dict[str, Any]:
        folder = self.folder(identifier)
        result = fsio.read_json(folder / protocol.RESULT)
        envelope = fsio.read_json(folder / protocol.SPEC)
        if not isinstance(result, dict) or result.get("job_id") != identifier or result.get("nonce") != envelope["nonce"]:
            raise ForgeError("corrupt_result", "The result file does not belong to this job.")
        return {k: v for k, v in result.items() if k != "nonce"}

    def check_outputs(self, identifier: str, outputs: list[dict[str, Any]]) -> None:
        """The files on disk are still the ones the worker declared."""
        for entry in outputs:
            path = fsio.safe_child(self.folder(identifier), *entry["path"].split("/"))
            if not path.is_file() or path.stat().st_size != entry["size"] or fsio.sha256_file(path) != entry["sha256"]:
                raise ForgeError("output_corrupt", f"The file {entry['path']} does not match what the worker declared.", "Do not use it. Run the job again.")

    # --- life cycle ----------------------------------------------------------------------------

    def start(self, interval: float = 0.4) -> None:
        end = time.monotonic() + 1
        while True:
            try:
                self.tick()
                break
            except ForgeError as error:  # a command may hold the workspace for an instant; another session keeps it
                if error.code != "already_running" or time.monotonic() > end:
                    raise
                time.sleep(0.05)

        def loop() -> None:
            while not self._stop.wait(interval):
                try:
                    self.tick()
                except Exception:
                    log.exception("supervision round failed")

        self._thread = threading.Thread(target=loop, name="supervisor", daemon=True)
        self._thread.start()

    def wait(self, identifier: str, timeout: float, on_event: Callable[[dict], None] | None = None) -> dict[str, Any]:
        """Block until the job is final. Supervises by itself unless another session of the application does."""
        end, seen = time.monotonic() + timeout, 0
        while True:
            if self._thread is None:
                try:
                    self.tick()
                except ForgeError as error:
                    if error.code != "already_running":
                        raise
            job = self.store.get_job(identifier)
            if on_event:
                for event in self.events(identifier, seen):
                    seen = event["seq"]
                    on_event(event)
            if job["state"] in state.TERMINAL:
                return job
            if time.monotonic() > end:
                raise TimeoutError(f"{identifier} is still {job['state']}")
            time.sleep(0.05)

    def detach(self) -> dict[str, subprocess.Popen]:
        """Leave the workspace. Running workers continue and the next session adopts them."""
        self._stop.set()
        if self._thread:
            self._thread.join(10)
        with self._mutex:
            self._lock.release()
            left, self._own = self._own, {}
        return left

    def close(self) -> None:
        """Leave the workspace and stop the workers of this session."""
        for process in self.detach().values():
            if process.poll() is None:
                protocol.kill_tree(process.pid)
                process.wait(15)
