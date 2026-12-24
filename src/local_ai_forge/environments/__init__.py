"""Isolated Python environments for training. Installed on request, never by surprise.

Every package is pinned with its SHA-256 and installed as a wheel: no setup script of a
third party runs on the computer. The application itself does not need any of this.
"""

from __future__ import annotations

import json
import shutil
import sys
from functools import cache
from pathlib import Path
from typing import TYPE_CHECKING, Any

from .. import fsio
from ..errors import ForgeError, not_found

if TYPE_CHECKING:
    from ..workspace import Workspace

LOCKS = Path(__file__).parent / "locks"
MARKER = "forge-env.json"
INDEX = {"cpu": "https://download.pytorch.org/whl/cpu", "cuda": "https://download.pytorch.org/whl/cu132"}
PYTHONS = ((3, 11), (3, 14))  # first and last version with wheels for every locked package


@cache
def _sizes() -> dict[str, Any]:
    return json.loads((LOCKS / "sizes.json").read_text(encoding="utf-8"))["locks"]


def lock_file(name: str) -> Path:
    if name not in INDEX:
        raise not_found("environment", name)
    system = "windows" if sys.platform == "win32" else "linux"
    return LOCKS / f"worker-{'cpu' if name == 'cpu' else 'cu132'}-{system}.txt"


def is_real_python(path: Path) -> bool:
    """False for a missing file and for the empty Microsoft Store placeholder."""
    try:
        return path.is_file() and path.stat().st_size > 0
    except OSError:
        return False


class Environments:
    def __init__(self, space: Workspace):
        self.space = space

    def python_path(self, name: str) -> Path:
        folder = self.space.path("envs", name)
        return folder / "Scripts" / "python.exe" if sys.platform == "win32" else folder / "bin" / "python"

    def describe(self, name: str) -> dict[str, Any]:
        lock = lock_file(name)
        size = _sizes()[lock.name]
        info: dict[str, Any] = {
            "name": name,
            "device": name,
            "packages": size["packages"],
            "download_bytes": size["download_bytes"],
            "disk_bytes": int(size["download_bytes"] * (3.6 if name == "cpu" else 2.4)),  # measured for cpu, expected for cuda
            "lock_sha256": fsio.sha256_file(lock),
            "ready": False,
            "problem": "missing",
            "versions": {},
            "bf16": False,
            "bitsandbytes": False,
        }
        try:
            marker = fsio.read_json(self.space.path("envs", name) / MARKER)
        except ForgeError:
            return info
        probe = marker["probe"]
        info |= {"versions": probe["versions"], "bf16": probe["bf16"], "bitsandbytes": probe["bitsandbytes"], "card": probe.get("card")}
        if not self.python_path(name).exists():
            problem = "missing"
        elif marker["lock_sha256"] != info["lock_sha256"]:
            problem = "outdated"
        elif name == "cuda" and not probe["cuda"]:
            problem = "card_not_seen"
        else:
            problem = None
        return {**info, "ready": problem is None, "problem": problem}

    def listing(self) -> list[dict[str, Any]]:
        return [self.describe(name) for name in INDEX]

    def best(self) -> dict[str, Any]:
        """The graphics card when it works, otherwise the processor, otherwise what should be installed."""
        cuda, cpu = self.describe("cuda"), self.describe("cpu")
        return cuda if cuda["ready"] else cpu

    def python(self, name: str) -> Path:
        info = self.describe(name)
        if not info["ready"]:
            raise ForgeError("environment_missing", f"The {name} training environment is not ready.", "Install it from the Preflight page.", details=info)
        return self.python_path(name)

    def install_spec(self, name: str, accept_bytes: int | None) -> dict[str, Any]:
        """Job description for an installation. Refused unless the caller repeats the announced size."""
        if sys.platform == "darwin":  # no locked list of packages exists for it
            raise ForgeError(
                "system_not_supported", "Training is not available on macOS in this version.", "The simulation works. Use Windows or Linux to train."
            )
        info = self.describe(name)
        if accept_bytes != info["download_bytes"]:
            raise ForgeError(
                "consent_needed",
                f"This installs {info['packages']} packages and downloads about {info['download_bytes'] / 1e9:.2f} GB.",
                "Confirm that size to start.",
                details={"download_bytes": info["download_bytes"], "disk_bytes": info["disk_bytes"], "packages": info["packages"]},
            )
        if not PYTHONS[0] <= sys.version_info[:2] <= PYTHONS[1]:
            raise ForgeError("python_version", f"Python {sys.version_info[0]}.{sys.version_info[1]} is not supported for training.", "Use Python 3.11 to 3.14.")
        free = shutil.disk_usage(self.space.home).free
        if free < info["download_bytes"] + info["disk_bytes"]:
            raise ForgeError("disk_space", "Not enough disk space for this environment.", "Free some space, or move the workspace to another disk.")
        return {
            "name": name,
            "folder": str(self.space.path("envs", name)),
            "lock": str(lock_file(name)),
            "lock_sha256": info["lock_sha256"],
            "index": INDEX[name],
            "offline": False,
        }
