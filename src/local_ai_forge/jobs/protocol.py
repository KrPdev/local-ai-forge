"""The contract between the application and a worker process: a folder of plain files.

spec.json       written once by the application, read by the worker
events.jsonl    appended by the worker: phases, metrics, checkpoints, warnings
heartbeat.json  replaced every two seconds by the worker
cancel.json     written by the application to ask for a clean stop
abandoned.json  written by the application when it gives a job up: a worker that starts late must not begin
result.json     written once by the worker, last: no result means no success
worker.lock     held by the worker; the operating system releases it if the process dies

Files work the same on Windows, Linux and WSL, survive a crash of either side, and
can be inspected with a text editor. The lock answers "is it alive?" without trusting
process identifiers, which the operating system reuses.
"""

from __future__ import annotations

import json
import os
import re
import subprocess
import sys
from pathlib import Path
from typing import Any

SPEC, EVENTS, HEARTBEAT = "spec.json", "events.jsonl", "heartbeat.json"
CANCEL, RESULT, LOCK, LOG = "cancel.json", "result.json", "worker.lock", "worker.log"
ABANDONED = "abandoned.json"
VERSION = 1
LOG_LIMIT = 1_000_000
EVENT_LIMIT = 20_000
_SEQ = re.compile(rb'^\{"seq":(\d+),')


class FileLock:
    """Exclusive, non-blocking, released by the operating system when its owner dies."""

    def __init__(self, path: Path):
        self.path = Path(path)
        self._stream: Any = None

    @property
    def held(self) -> bool:
        return self._stream is not None

    def acquire(self) -> bool:
        if self._stream:
            return True
        stream = open(self.path, "a+b")
        try:
            if sys.platform == "win32":
                import msvcrt

                stream.seek(0)
                msvcrt.locking(stream.fileno(), msvcrt.LK_NBLCK, 1)
            else:
                import fcntl

                fcntl.flock(stream.fileno(), fcntl.LOCK_EX | fcntl.LOCK_NB)
        except OSError:
            stream.close()
            return False
        self._stream = stream
        return True

    def release(self) -> None:
        if self._stream:
            if sys.platform == "win32":
                import msvcrt

                self._stream.seek(0)
                msvcrt.locking(self._stream.fileno(), msvcrt.LK_UNLCK, 1)
            self._stream.close()
            self._stream = None


def is_held(path: Path) -> bool:
    if not path.exists():
        return False
    probe = FileLock(path)
    if probe.acquire():
        probe.release()
        return False
    return True


def read_events(path: Path, after: int = 0, limit: int = 5000) -> list[dict[str, Any]]:
    """Events with a sequence number above `after`. A line cut by a crash is ignored."""
    try:
        data = path.read_bytes()
    except FileNotFoundError:
        return []
    found: list[dict[str, Any]] = []
    for line in data.splitlines():
        match = _SEQ.match(line)
        if not match or int(match[1]) <= after:
            continue
        try:
            found.append(json.loads(line))
        except (json.JSONDecodeError, UnicodeDecodeError):
            continue
        if len(found) >= limit:
            break
    return found


def kill_tree(pid: int) -> None:
    """Stop a process and its children. Used only after a clean stop was refused."""
    if sys.platform == "win32":
        tool = Path(os.environ.get("SYSTEMROOT", r"C:\Windows")) / "System32" / "taskkill.exe"
        subprocess.run([str(tool), "/PID", str(int(pid)), "/T", "/F"], capture_output=True, check=False, timeout=30)
    else:
        import signal

        for target in (lambda: os.killpg(os.getpgid(pid), signal.SIGKILL), lambda: os.kill(pid, signal.SIGKILL)):
            try:
                target()
                return
            except ProcessLookupError:
                return
            except PermissionError:
                continue


_KEEP = (
    "PATH",
    "SYSTEMROOT",
    "SYSTEMDRIVE",
    "WINDIR",
    "TEMP",
    "TMP",
    "TMPDIR",
    "HOME",
    "USERPROFILE",
    "LANG",
    "LC_ALL",
    "NUMBER_OF_PROCESSORS",
    "PROCESSOR_ARCHITECTURE",
    "LD_LIBRARY_PATH",
    "CUDA_VISIBLE_DEVICES",
    "CUDA_DEVICE_ORDER",
)


ONLINE = frozenset({"create_env", "fetch_model"})  # the only kinds of job that may use the network, each after consent
_NETWORK = ("HTTP_PROXY", "HTTPS_PROXY", "NO_PROXY", "SSL_CERT_FILE", "REQUESTS_CA_BUNDLE")


def clean_environment(cache: Path, kind: str = "") -> dict[str, str]:
    """An allow-list, so tokens and keys of the user never reach a worker. Offline by construction."""
    allowed = _KEEP + _NETWORK if kind in ONLINE else _KEEP
    kept = {k: v for k, v in os.environ.items() if k.upper() in allowed}
    if kind == "create_env":
        kept |= {"UV_CACHE_DIR": str(cache / "uv"), "PIP_CACHE_DIR": str(cache / "pip"), "PIP_DISABLE_PIP_VERSION_CHECK": "1"}
    return {
        **kept,
        "HF_HOME": str(cache / "huggingface"),
        "HF_HUB_OFFLINE": "1",
        "TRANSFORMERS_OFFLINE": "1",
        "HF_DATASETS_OFFLINE": "1",
        "HF_HUB_DISABLE_TELEMETRY": "1",
        "USE_HUB_KERNELS": "NO",  # on a graphics card, Transformers would fetch compiled code from the hub and run it
        "DO_NOT_TRACK": "1",
        "TOKENIZERS_PARALLELISM": "false",
    }
