"""Create a locked environment, then ask it what it can really do."""

from __future__ import annotations

import json
import shutil
import subprocess
import sys
import time
from pathlib import Path
from typing import Any

from .. import fsio
from ..environments import MARKER
from ..errors import ForgeError
from ..ids import now
from ..jobs import protocol
from .runtime import Cancelled, Worker, clean_line

# Runs inside the new environment. The 4-bit check quantises a small layer for real.
PROBE = """
import json, importlib.metadata as m
names = ["torch", "transformers", "peft", "trl", "accelerate", "datasets", "tokenizers", "safetensors"]
out = {"versions": {n: m.version(n) for n in names}, "cuda": False, "bf16": False, "bitsandbytes": False, "card": None}
import torch, transformers, peft, trl
if torch.cuda.is_available():
    out.update(cuda=True, bf16=bool(torch.cuda.is_bf16_supported(including_emulation=False)), card=torch.cuda.get_device_name())
    try:
        import bitsandbytes as bnb
        layer = bnb.nn.Linear4bit(64, 64, compute_dtype=torch.float16, quant_type="nf4").to("cuda")
        out["bitsandbytes"] = bool(layer(torch.ones(1, 64, device="cuda", dtype=torch.float16)).isfinite().all())
        out["versions"]["bitsandbytes"] = m.version("bitsandbytes")
    except Exception as error:
        out["bitsandbytes_error"] = str(error)[:300]
print("PROBE" + json.dumps(out))
"""


def _run(worker: Worker, command: list[str], code: str) -> str:
    """Run one tool, copy its output to the journal, and stay able to cancel."""
    # Its own process group: stopping the tool must not stop the worker that has to report it.
    options: dict[str, Any] = {"creationflags": subprocess.CREATE_NO_WINDOW} if sys.platform == "win32" else {"start_new_session": True}
    capture = worker.path("tool-output.txt")
    try:
        with open(capture, "wb") as stream:
            process = subprocess.Popen(command, stdin=subprocess.DEVNULL, stdout=stream, stderr=subprocess.STDOUT, cwd=worker.folder, **options)
            while process.poll() is None:
                if worker.cancel_requested():
                    protocol.kill_tree(process.pid)
                    process.wait(20)
                    raise Cancelled
                time.sleep(0.2)
        output = capture.read_bytes()[-200_000:].decode("utf-8", errors="replace")
    finally:
        capture.unlink(missing_ok=True)
    print(output)  # through the journal, which masks secrets and the user folder
    if process.returncode:
        last = [clean_line(line.strip()) for line in output.splitlines() if line.strip()][-3:]
        raise ForgeError(
            code, "The installation did not finish.", "Check the connection and the journal, then try again.", details={"end": " ".join(last)[:600]}
        )
    return output


def run(worker: Worker) -> dict[str, Any]:
    spec = worker.spec
    folder, lock = Path(spec["folder"]), spec["lock"]
    if spec["lock_sha256"] != fsio.sha256_file(Path(lock)):
        raise ForgeError("install_failed", "The list of packages changed since you agreed.", "Start the installation again.")
    (folder / MARKER).unlink(missing_ok=True)  # not ready until proven again
    if (folder / "pyvenv.cfg").is_file():
        shutil.rmtree(folder)  # always from a clean folder: nothing old or modified survives a new installation
    python = folder / ("Scripts/python.exe" if sys.platform == "win32" else "bin/python")
    uv = shutil.which("uv")
    worker.phase("creating_environment", tool="uv" if uv else "pip")
    if uv:
        _run(worker, [uv, "venv", "--no-python-downloads", "--python", sys.executable, str(folder)], "install_failed")
    elif not python.exists():
        _run(worker, [sys.executable, "-m", "venv", str(folder)], "install_failed")
    worker.phase("installing_packages")
    extra = ["--extra-index-url", spec["index"]] if spec["index"] else []
    if uv:
        # The lock pins hashes, so looking at every index cannot swap a package for another one.
        command = [uv, "pip", "sync", "--python", str(python), "--require-hashes", "--no-build", "--index-strategy", "unsafe-best-match", *extra]
        command += ["--offline"] if spec["offline"] else []
    else:
        command = [str(python), "-I", "-m", "pip", "install", "--require-hashes", "--no-deps", "--only-binary", ":all:", "--no-input", *extra]
        command += ["--no-index"] if spec["offline"] else []
        command += ["-r"]
    _run(worker, [*command, lock], "install_failed")
    worker.phase("testing_environment")
    output = _run(worker, [str(python), "-I", "-X", "utf8", "-c", PROBE], "environment_broken")
    line = next((x for x in output.splitlines() if x.startswith("PROBE")), None)
    if line is None:
        raise ForgeError("environment_broken", "The environment was installed but does not answer.", "Read the journal, then install it again.")
    probe = json.loads(line[5:])
    fsio.write_json(folder / MARKER, {"name": spec["name"], "lock_sha256": spec["lock_sha256"], "probe": probe, "installed_at": now()})
    return {"environment": spec["name"], "probe": probe}
