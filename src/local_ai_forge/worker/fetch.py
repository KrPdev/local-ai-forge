"""Download one pinned model. A file is published only after its checksum was verified."""

from __future__ import annotations

import http.client
import os
import shutil
import time
import urllib.error
import urllib.request
from pathlib import Path
from typing import Any
from urllib.parse import urlsplit

from .. import fsio
from ..errors import ForgeError
from ..models import catalog, inspect
from .runtime import Worker

BLOCK, ATTEMPTS = 1 << 20, 6
SILENCE = 30  # seconds without a byte before asking again; some antivirus filters hold a reply for ever


def _check_address(url: str, rehearsal: bool = False) -> str:
    """HTTPS only. Tests use a server of this computer, and only a job that names one may be sent to one."""
    parts = urlsplit(url)
    if parts.scheme != "https" and not (rehearsal and parts.scheme == "http" and parts.hostname == "127.0.0.1"):
        raise ForgeError("unsafe_address", "The download was redirected to an address without encryption.", "Nothing was kept. Try again later.")
    return url


class _Redirects(urllib.request.HTTPRedirectHandler):
    rehearsal = False

    def redirect_request(self, req, fp, code, msg, headers, newurl):
        _check_address(newurl, self.rehearsal)
        return super().redirect_request(req, fp, code, msg, headers, newurl)


def _write(stream, block: bytes) -> None:
    """A full disk is not a bad connection: asking again would not help."""
    try:
        stream.write(block)
        stream.flush()
    except OSError as error:
        raise ForgeError("disk_full", f"The file could not be written: {error.strerror}.", "Free some space, then start again.") from None


def _download(worker: Worker, opener, url: str, target: Path, size: int, before: int, total: int) -> None:
    """Continue a partial file when possible. The checksum decides at the end, not the server."""
    last = time.monotonic()
    for attempt in range(ATTEMPTS):
        have = target.stat().st_size if target.exists() else 0
        if have > size:
            target.unlink()
            have = 0
        if have == size:
            return
        request = urllib.request.Request(_check_address(url, url.startswith("http://127.0.0.1:")), headers={"User-Agent": "local-ai-forge"})  # noqa: S310 - checked above
        if have:
            request.add_header("Range", f"bytes={have}-")
        try:
            with opener.open(request, timeout=worker.spec.get("silence", SILENCE)) as reply, open(target, "ab" if reply.status == 206 else "wb") as stream:
                have = have if reply.status == 206 else 0
                while block := reply.read(BLOCK):
                    worker.check_cancel()
                    have += len(block)
                    if have > size:
                        raise ForgeError("checksum_mismatch", f"{target.name} is larger than announced.", "Nothing was kept.")
                    _write(stream, block)
                    worker.status["step"] = before + have
                    if time.monotonic() - last > 0.5:
                        last = time.monotonic()
                        worker.event("metric", step=before + have, total=total)
        except urllib.error.HTTPError as error:
            if error.code in (401, 403, 404, 410):
                raise ForgeError("download_refused", f"The server refused {target.name} (HTTP {error.code}).", "The model may have been removed.") from None
        except (OSError, http.client.HTTPException) as error:
            print(f"attempt {attempt + 1}: {type(error).__name__}")
        if target.exists() and target.stat().st_size == size:
            return
        worker.warn("download_retry", f"The connection stopped, attempt {attempt + 1} of {ATTEMPTS}.")
        time.sleep(min(8, 0.2 * 2**attempt))
    raise ForgeError("download_interrupted", "The connection stopped several times.", "Start again: the part already received is kept.")


def run(worker: Worker) -> dict[str, Any]:
    spec, files = worker.spec, worker.spec["files"]
    root = Path(worker.folder).parents[1] / "models"
    final = fsio.safe_child(root, spec["folder"])
    partial = fsio.safe_child(root, spec["folder"] + ".partial")
    total = sum(f["size"] for f in files)
    worker.status["total_steps"] = total
    if final.exists():
        worker.phase("checking_files")
        if all(catalog.matches(final / f["path"], f) for f in files):
            return {"folder": spec["folder"], "model": inspect.folder(final), "downloaded": False}
        raise ForgeError(
            "model_changed",
            "A folder with this name exists but its files are different.",
            "Rename or remove it, then try again.",
            details={"folder": spec["folder"]},
        )
    partial.mkdir(exist_ok=True)
    if strangers := [p.name for p in partial.iterdir() if fsio.is_link(p) or not p.is_file() or p.name not in {f["path"] for f in files}]:
        raise ForgeError("unsafe_path", f"The folder {partial.name} holds something else: {strangers[0]}.", "Delete this folder, then start again.")
    missing = total - sum(p.stat().st_size for p in partial.iterdir())
    if shutil.disk_usage(root).free < missing + 500 * 2**20:
        raise ForgeError("disk_space", "Not enough disk space for this model.", "Free some space, or move the workspace to another disk.")
    redirects = _Redirects()
    redirects.rehearsal = spec["hub"].startswith("http://127.0.0.1:")
    opener = urllib.request.build_opener(redirects)
    before = 0
    for entry in files:
        name = fsio.check_name(entry["path"])
        worker.phase("downloading", file=name)
        url = f"{spec['hub']}/{spec['repo']}/resolve/{spec['revision']}/{name}"
        _download(worker, opener, url, partial / name, entry["size"], before, total)
        worker.phase("checking_files", file=name)
        if not catalog.matches(partial / name, entry):
            (partial / name).unlink()
            raise ForgeError("checksum_mismatch", f"{name} is not the published file.", "It was deleted. Try again; if it persists, do not use this source.")
        before += entry["size"]
    os.replace(partial, final)
    return {"folder": spec["folder"], "model": inspect.folder(final), "downloaded": True}
