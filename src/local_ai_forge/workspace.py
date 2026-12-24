"""One folder holds everything the application writes. Nothing is stored elsewhere."""

from __future__ import annotations

import logging
import os
import shutil
from collections.abc import Callable
from functools import cached_property
from pathlib import Path

from . import fsio
from .errors import ForgeError
from .ids import now
from .jobs.protocol import FileLock
from .store import Store

log = logging.getLogger(__name__)
ENV_HOME = "LOCAL_AI_FORGE_HOME"
FORMAT = 1
TRASH = "deleted-"
FOLDERS = ("datasets", "models", "jobs", "exports", "envs", "cache")


def default_home() -> Path:
    # A visible folder in the user profile. AppData is avoided on purpose: packaged Windows
    # applications see a private copy of it, so two programs could disagree about its content.
    return Path(os.environ.get(ENV_HOME) or Path.home() / ".local-ai-forge").expanduser()


def _discard(path: Path) -> None:
    """Already forgotten: what cannot be erased now is erased at the next start."""
    try:
        if path.is_dir():
            shutil.rmtree(path)
        else:
            path.unlink(missing_ok=True)
    except OSError:
        log.warning("%s will be erased at the next start", path.name)


class Workspace:
    def __init__(self, home: Path | str | None = None):
        self.home = Path(home) if home else default_home()
        self.home = self.home.absolute()
        if self.home.exists() and not self.home.is_dir():
            raise ForgeError("not_a_workspace", f"{self.home} is a file.", "Choose an empty folder.")
        marker = self.home / "workspace.json"
        if not marker.exists():
            if self.home.exists() and any(p.name not in FOLDERS for p in self.home.iterdir()):
                raise ForgeError(
                    "not_a_workspace",
                    f"{self.home} already contains other files.",
                    "Choose an empty folder, so that nothing of yours can be mixed up or overwritten.",
                )
            self.home.mkdir(parents=True, exist_ok=True)
            if os.name == "posix":
                self.home.chmod(0o700)  # datasets, journals and the key of the interface are nobody else's business
            fsio.write_json(marker, {"application": "local-ai-forge", "format": FORMAT, "created_at": now()})
        elif fsio.read_json(marker).get("format", 0) > FORMAT:
            raise ForgeError(
                "newer_workspace", "This workspace was created by a newer version of Local AI Forge.", "Update the application, or choose another folder."
            )
        for name in FOLDERS:
            (self.home / name).mkdir(exist_ok=True)
        self.store = Store(self.home / "forge.db")
        self._finish_deletions()

    def path(self, *names: str) -> Path:
        """A path inside the workspace, or an error. Never follows links."""
        return fsio.safe_child(self.home, *names)

    # --- deleting: moved aside, forgotten by the database, then erased ------------------------------------

    def erase(self, paths: list[Path], forget: Callable[[], None]) -> None:
        """Delete files and what the database says about them: everything, or nothing if a file is still in use."""
        lock = FileLock(self.path("deletion.lock"))
        if not lock.acquire():
            raise ForgeError("files_in_use", "Another deletion is in progress. Nothing was deleted.", "Try again in a moment.", status=409)
        moved: list[tuple[Path, Path]] = []
        try:
            for path in paths:
                if path.exists():
                    # The name says where it comes from: after a power cut, the next start finishes or undoes the deletion.
                    target = self.path("cache", f"{TRASH}{fsio.secrets.token_hex(4)}.{path.parent.name}.{path.name}")
                    os.replace(path, target)
                    moved.append((path, target))
            forget()
        except BaseException as error:
            self._put_back(moved)
            if isinstance(error, OSError):
                raise ForgeError("files_in_use", "Another program is using these files. Nothing was deleted.", "Close it, then try again.") from None
            raise
        else:
            for _path, target in moved:
                _discard(target)
        finally:
            lock.release()

    def _put_back(self, moved: list[tuple[Path, Path]]) -> None:
        for path, target in reversed(moved):
            try:
                os.replace(target, path)
            except OSError:  # the next start tries again
                log.warning("%s could not be put back now", path.name)

    def _finish_deletions(self) -> None:
        """The database decides: what it still knows is put back, the rest is erased."""
        left = sorted(self.path("cache").glob(f"{TRASH}*"))
        lock = FileLock(self.path("deletion.lock"))
        if not left or not lock.acquire():
            return
        try:
            for target in left:
                _, folder, name = target.name.split(".", 2)
                home = self.path(folder, name) if folder in FOLDERS else None
                if home and self._known(folder, name) and not home.exists():
                    self._put_back([(home, target)])
                else:
                    _discard(target)
        finally:
            lock.release()

    def _known(self, folder: str, name: str) -> bool:
        if folder == "exports":  # they live in files only: without proof that the deletion was complete, they stay
            return True
        if folder == "models":
            return any(Path(m["path"]).name == name for m in self.store.list_models())
        try:
            return bool(self.store.get_job(name) if folder == "jobs" else self.store.get_dataset(name))
        except ForgeError:
            return False

    @cached_property
    def studio(self):
        from .datasets.studio import DatasetStudio

        return DatasetStudio(self)
