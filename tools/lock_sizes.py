"""Compute the download size of each worker lock and store it next to the locks.

The application shows these numbers BEFORE asking for consent to download, so they
must come from the package indexes, not from an estimate. Run after changing a lock:

    py -3 tools/lock_sizes.py
"""

from __future__ import annotations

import json
import re
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from datetime import date
from pathlib import Path

LOCKS = Path(__file__).resolve().parents[1] / "src/local_ai_forge/environments/locks"


def fetch_json(url: str) -> dict:
    with urllib.request.urlopen(url, timeout=40) as reply:
        return json.load(reply)


def head_size(url: str) -> int:
    with urllib.request.urlopen(urllib.request.Request(url, method="HEAD"), timeout=40) as reply:
        return int(reply.headers["Content-Length"])


def parse_lock(path: Path) -> list[tuple[str, str, set[str]]]:
    text = path.read_text(encoding="utf-8").replace("\\\n", " ")
    rows = []
    for line in text.splitlines():
        match = re.match(r"^([A-Za-z0-9_.\-]+)==([^\s;]+)", line)
        if match:
            rows.append((match[1], match[2], set(re.findall(r"sha256:([0-9a-f]{64})", line))))
    return rows


def wheel_size(name: str, version: str, hashes: set[str], platform: str) -> int:
    if "+" in version:  # PyTorch index: local version label, not on PyPI
        base, label = version.split("+")
        tag = "win_amd64" if platform == "windows" else "manylinux_2_28_x86_64"
        return head_size(f"https://download-r2.pytorch.org/whl/{label}/{name}-{base}%2B{label}-cp313-cp313-{tag}.whl")
    files = [f for f in fetch_json(f"https://pypi.org/pypi/{name}/{version}/json")["urls"] if f["digests"]["sha256"] in hashes]
    wanted = ("win_amd64",) if platform == "windows" else ("x86_64",)

    def fits(f: dict) -> int:
        n = f["filename"]
        if not n.endswith(".whl"):
            return 0
        if n.endswith("-any.whl"):
            return 1
        python_ok = "cp313-cp313-" in n or "-abi3-" in n or "-none-" in n
        return 2 if python_ok and any(w in n for w in wanted) and "musllinux" not in n else 0

    best = sorted((f for f in files if fits(f)), key=fits)
    if best:
        return best[-1]["size"]
    return min(f["size"] for f in files)


def main() -> None:
    result = {"measured_on": date.today().isoformat(), "source": "pypi.org JSON API and download.pytorch.org HEAD requests", "locks": {}}
    for lock in sorted(LOCKS.glob("worker-*.txt")):
        platform = lock.stem.rsplit("-", 1)[-1]
        rows = parse_lock(lock)
        with ThreadPoolExecutor(12) as pool:
            sizes = list(pool.map(wheel_size, *zip(*rows, strict=True), [platform] * len(rows)))
        biggest = sorted(zip(sizes, (r[0] for r in rows), strict=True), reverse=True)[:5]
        result["locks"][lock.name] = {"packages": len(rows), "download_bytes": sum(sizes), "largest": [{"name": n, "bytes": s} for s, n in biggest]}
        print(f"{lock.name:<28} {len(rows):>3} packages  {sum(sizes) / 1e9:5.2f} GB  largest: {biggest[0][1]} {biggest[0][0] / 1e9:.2f} GB")
    (LOCKS / "sizes.json").write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
