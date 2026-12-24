"""What every worker needs: a lock, a heartbeat, bounded events, a bounded journal, one result."""

from __future__ import annotations

import io
import os
import sys
import threading
import time
from collections import deque
from pathlib import Path
from typing import Any

from .. import fsio
from ..datasets.sensitive import scan
from ..errors import ForgeError
from ..ids import now
from ..jobs import protocol

HOME = os.path.expanduser("~")
_ALWAYS = {"phase", "checkpoint", "warning", "eval", "environment", "note"}


class Cancelled(Exception):
    """Raised at a safe point after the user asked to stop."""


def clean_line(line: str) -> str:
    """Mask credentials and the name of the user folder before anything is written."""
    if len(HOME) > 3:
        line = line.replace(HOME, "~").replace(HOME.replace("\\", "/"), "~").replace(HOME.replace("\\", "\\\\"), "~")
    for finding in reversed([f for f in scan(line[:4000]) if f["code"] in ("api_key", "password", "private_key")]):
        line = f"{line[: finding['start']]}[{finding['code'].upper()}]{line[finding['end'] :]}"
    return line


class Journal(io.TextIOBase):
    """Replacement for stdout and stderr: masks secrets, keeps the beginning and the end."""

    def __init__(self, descriptor: int):
        self._descriptor, self._written, self._skipped = descriptor, 0, 0
        self._partial, self._tail = "", deque[str](maxlen=300)
        self._in_key = False
        self._mutex = threading.Lock()

    def writable(self) -> bool:
        return True

    def write(self, text: str) -> int:
        with self._mutex:
            *lines, self._partial = (self._partial + text).replace("\r\n", "\n").replace("\r", "\n").split("\n")
            if len(self._partial) > 50_000:  # a line that never ends must not fill the memory
                lines, self._partial = [*lines, self._partial], ""
            for line in lines:
                self._line(line[:4000])
        return len(text)

    def _line(self, line: str) -> None:
        inside, begins = self._in_key, "PRIVATE KEY-----" in line and "BEGIN" in line
        self._in_key = (inside or begins) and "-----END" not in line
        if inside:  # the rest of a key that spans several lines
            return
        data = (clean_line(line) + "\n").encode("utf-8", errors="replace")
        if self._written + len(data) <= protocol.LOG_LIMIT:
            os.write(self._descriptor, data)
            self._written += len(data)
        else:
            self._skipped += 1
            self._tail.append(line)

    def finish(self) -> None:
        with self._mutex:
            if self._partial:
                self._line(self._partial)
                self._partial = ""
            if self._skipped:
                os.write(self._descriptor, f"[{self._skipped - len(self._tail)} lines omitted]\n".encode())
                for line in self._tail:
                    os.write(self._descriptor, (clean_line(line) + "\n").encode("utf-8", errors="replace"))
                self._skipped = 0
                self._tail.clear()


class Worker:
    def __init__(self, folder: Path):
        self.folder = Path(folder)
        envelope = fsio.read_json(self.folder / protocol.SPEC)
        if envelope.get("protocol") != protocol.VERSION:
            raise ForgeError("protocol_mismatch", "This job was prepared by another version of the application.")
        self.job_id, self.nonce, self.kind = envelope["job_id"], envelope["nonce"], envelope["kind"]
        self.spec: dict[str, Any] = envelope["spec"]
        self._lock = protocol.FileLock(self.folder / protocol.LOCK)
        end = time.monotonic() + 5
        while not self._lock.acquire():  # the application may be probing the lock right now
            if time.monotonic() > end:
                raise ForgeError("job_already_running", "Another process is already working on this job.")
            time.sleep(0.05)
        if (self.folder / protocol.ABANDONED).exists():
            raise ForgeError("job_abandoned", "This job was given up before its worker started.")
        if (self.folder / protocol.RESULT).exists():
            raise ForgeError("job_already_done", "This job already has a result; it is never run twice.")
        self.journal = Journal(1)
        sys.stdout = sys.stderr = self.journal  # type: ignore[assignment]
        self._events = open(self.folder / protocol.EVENTS, "ab", buffering=0)
        self._seq, self._mutex = 0, threading.Lock()
        self.status: dict[str, Any] = {"phase": "starting", "step": 0, "total_steps": None}
        self.outputs: list[str] = []
        self.started = time.monotonic()
        self._stopping = threading.Event()
        threading.Thread(target=self._beat, name="heartbeat", daemon=True).start()

    # --- telling the application what happens ----------------------------------------------

    def _beat(self) -> None:
        while True:
            try:
                fsio.write_json(self.folder / protocol.HEARTBEAT, {"pid": os.getpid(), "at": now(), **self.status})
            except (OSError, ForgeError):
                pass  # the lock proves life; a missed beat only delays the display
            if self._stopping.wait(2):
                return

    def event(self, kind: str, **fields: Any) -> None:
        with self._mutex:
            if (self._seq >= protocol.EVENT_LIMIT and kind not in _ALWAYS) or self._seq >= 2 * protocol.EVENT_LIMIT:
                return
            self._seq += 1
            line = fsio.canonical_json(fields)[1:]
            head = f'{{"seq":{self._seq},"at":"{now()}","type":"{kind}"'
            self._events.write((f"{head},{line}\n" if fields else f"{head}}}\n").encode())

    def phase(self, name: str, **fields: Any) -> None:
        self.status["phase"] = name
        self.event("phase", name=name, **fields)

    def warn(self, code: str, message: str, **fields: Any) -> None:
        self.event("warning", code=code, message=message, **fields)

    # --- listening to the application ----------------------------------------------------------

    def cancel_requested(self) -> bool:
        return (self.folder / protocol.CANCEL).exists()

    def check_cancel(self) -> None:
        if self.cancel_requested():
            raise Cancelled

    # --- the end -----------------------------------------------------------------------------------

    def input(self, name: str) -> list[dict[str, Any]]:
        return fsio.read_jsonl(self.folder / "input" / f"{name}.jsonl")

    def path(self, *names: str) -> Path:
        path = fsio.safe_child(self.folder, *names)
        path.parent.mkdir(parents=True, exist_ok=True)
        return path

    def declare(self, *relative: str) -> None:
        """Outputs the application must verify before it calls this job a success."""
        self.outputs += relative

    def finish(self, status: str, fields: dict[str, Any] | None = None, error: dict[str, Any] | None = None) -> None:
        self._stopping.set()
        outputs = []
        if status == "succeeded":
            for name in self.outputs:
                path = fsio.safe_child(self.folder, *name.split("/"))
                outputs.append({"path": name, "size": path.stat().st_size, "sha256": fsio.sha256_file(path)})
        seconds = round(time.monotonic() - self.started, 3)
        self.journal.finish()
        fsio.write_json(
            self.folder / protocol.RESULT,
            {
                "job_id": self.job_id,
                "nonce": self.nonce,
                "status": status,
                "finished_at": now(),
                "seconds": seconds,
                "outputs": outputs,
                **({"error": error} if error else {}),
                **(fields or {}),
            },
        )
