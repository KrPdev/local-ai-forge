"""Measure the machine as it is now. Every value here is read, none is assumed."""

from __future__ import annotations

import os
import platform
import re
import shutil
import subprocess
import sys
from pathlib import Path
from typing import Any

from ..ids import now

MIB = 2**20


def parse_gpu(output: str) -> list[dict[str, Any]]:
    found = []
    for line in output.splitlines():
        cells = [c.strip() for c in line.split(",")]
        if len(cells) == 5 and all(c.isdigit() for c in cells[2:]):
            total, used, free = (int(c) * MIB for c in cells[2:])
            found.append({"name": cells[0], "driver": cells[1], "total": total, "used": used, "free": free})
    return found


def _nvidia_smi() -> str | None:
    fixed = (
        [Path(os.environ.get("SYSTEMROOT", r"C:\Windows")) / "System32" / "nvidia-smi.exe"]
        if sys.platform == "win32"
        else [Path("/usr/lib/wsl/lib/nvidia-smi")]
    )
    return next((str(p) for p in fixed if p.is_file()), None) or shutil.which("nvidia-smi")


def gpus() -> list[dict[str, Any]]:
    tool = _nvidia_smi()
    if not tool:
        return []
    try:
        done = subprocess.run(
            [tool, "--query-gpu=name,driver_version,memory.total,memory.used,memory.free", "--format=csv,noheader,nounits"],
            capture_output=True,
            text=True,
            timeout=15,
            check=False,
        )
    except (OSError, subprocess.TimeoutExpired):
        return []
    return parse_gpu(done.stdout) if done.returncode == 0 else []


def parse_mac(pages: str, swap: str, total: int) -> dict[str, int]:
    """From `vm_stat` and `sysctl vm.swapusage`. Pages that macOS gives back at once count as available."""
    size = int(re.search(r"page size of (\d+) bytes", pages)[1])  # type: ignore[index]
    counts = {name: int(value) for name, value in re.findall(r"^Pages ([\w ]+):\s+(\d+)\.", pages, re.M)}
    available = min(total, size * sum(counts.get(n, 0) for n in ("free", "inactive", "speculative", "purgeable")))
    units = {"K": 2**10, "M": 2**20, "G": 2**30}
    extra = {name: int(float(value) * units[unit]) for name, value, unit in re.findall(r"(\w+) = ([\d.]+)([KMG])", swap)}
    return {
        "total": total,
        "available": available,
        "commit_total": total + extra.get("total", 0),
        "commit_available": available + extra.get("free", 0),
    }


def _told(*command: str) -> str:
    return subprocess.run(command, capture_output=True, text=True, timeout=15, check=True, env={"PATH": "/usr/bin:/usr/sbin:/bin", "LC_ALL": "C"}).stdout


def memory() -> dict[str, int]:
    """Physical memory, plus what the system still agrees to promise to programs."""
    if sys.platform == "win32":
        import ctypes

        class Status(ctypes.Structure):
            _fields_ = [("length", ctypes.c_ulong), ("load", ctypes.c_ulong)] + [
                (n, ctypes.c_ulonglong) for n in ("total", "available", "commit_total", "commit_available", "virtual_total", "virtual_available", "extended")
            ]

        status = Status(length=ctypes.sizeof(Status))
        ctypes.windll.kernel32.GlobalMemoryStatusEx(ctypes.byref(status))
        return {n: int(getattr(status, n)) for n in ("total", "available", "commit_total", "commit_available")}
    if sys.platform == "darwin":
        total = os.sysconf("SC_PHYS_PAGES") * os.sysconf("SC_PAGE_SIZE")
        return parse_mac(_told("vm_stat"), _told("sysctl", "vm.swapusage"), total)
    values = {}
    for line in Path("/proc/meminfo").read_text(encoding="ascii").splitlines():
        key, _, rest = line.partition(":")
        values[key] = int(rest.split()[0]) * 1024
    available = values.get("MemAvailable", values["MemFree"])
    return {
        "total": values["MemTotal"],
        "available": available,
        "commit_total": values["MemTotal"] + values.get("SwapTotal", 0),
        "commit_available": available + values.get("SwapFree", 0),
    }


def system() -> dict[str, Any]:
    release = platform.release()
    return {
        "os": platform.system(),
        "version": platform.version() if sys.platform == "win32" else release,
        "wsl": "microsoft" in release.lower() and sys.platform != "win32",
        "processor_count": os.cpu_count(),
        "python": platform.python_version(),
    }


def machine(home: Path) -> dict[str, Any]:
    disk = shutil.disk_usage(home)
    return {"measured_at": now(), "system": system(), "gpus": gpus(), "memory": memory(), "disk": {"free": disk.free, "total": disk.total}}
