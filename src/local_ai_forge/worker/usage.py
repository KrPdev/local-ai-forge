"""Memory really used by this process, read from the operating system."""

from __future__ import annotations

import sys
from pathlib import Path


def memory() -> dict[str, int]:
    if sys.platform == "win32":
        import ctypes
        from ctypes import wintypes

        class Counters(ctypes.Structure):
            _fields_ = [("cb", wintypes.DWORD), ("faults", wintypes.DWORD)] + [
                (name, ctypes.c_size_t) for name in ("peak_rss", "rss", "peak_paged", "paged", "peak_nonpaged", "nonpaged", "commit", "peak_commit")
            ]

        kernel = ctypes.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.restype = wintypes.HANDLE
        kernel.K32GetProcessMemoryInfo.argtypes = [wintypes.HANDLE, ctypes.POINTER(Counters), wintypes.DWORD]
        found = Counters(cb=ctypes.sizeof(Counters))
        if not kernel.K32GetProcessMemoryInfo(kernel.GetCurrentProcess(), ctypes.byref(found), found.cb):
            return {}
        return {name: int(getattr(found, name)) for name in ("rss", "peak_rss", "commit", "peak_commit")}
    if sys.platform == "darwin":
        import resource

        return {"peak_rss": int(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss)}
    names = {"VmRSS": "rss", "VmHWM": "peak_rss", "VmData": "commit"}
    found = {}
    for line in Path("/proc/self/status").read_text(encoding="ascii", errors="replace").splitlines():
        key, _, value = line.partition(":")
        if key in names:
            found[names[key]] = int(value.split()[0]) * 1024
    return found
