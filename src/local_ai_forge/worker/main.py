"""Pick the handler of a job, run it, and always leave an honest result behind."""

from __future__ import annotations

import argparse
import importlib
import traceback
from pathlib import Path

from ..errors import ForgeError
from .runtime import Cancelled, Worker, clean_line

# kind -> backend -> "module:function". The function receives the worker and returns the facts of its result.
HANDLERS = {
    "drill": {None: "drill:run"},
    "create_env": {None: "install:run"},
    "fetch_model": {None: "fetch:run"},
    "make_micro": {"transformers": "micro:create"},
    "train": {"simulation": "simulation:train", "transformers": "transformers_backend:train"},
    "rehearse": {"transformers": "transformers_backend:train"},
    "evaluate": {"simulation": "simulation:evaluate", "transformers": "transformers_backend:evaluate"},
    "verify": {"simulation": "simulation:verify", "transformers": "transformers_backend:verify"},
}


def handler_for(kind: str, backend: str | None):
    try:
        module, function = HANDLERS[kind][backend].split(":")
    except KeyError:
        raise ForgeError("unknown_job", f"No worker can run {kind!r} with {backend!r}.") from None
    return getattr(importlib.import_module(f"local_ai_forge.worker.{module}"), function)


def explain(error: BaseException) -> ForgeError:
    """Turn the failures we expect from training libraries into advice."""
    kind, text = type(error).__name__, clean_line(str(error))[:600]
    if kind in ("OutOfMemoryError", "MemoryError") or "out of memory" in text.lower() or "not enough memory" in text.lower():
        return ForgeError(
            "out_of_memory",
            "The graphics card or the computer ran out of memory.",
            "Close other applications, then resume. Or start again with a shorter context or the conservative profile.",
            details={"cause": text or kind},
        )
    if isinstance(error, OSError) and getattr(error, "winerror", None) == 1455:
        return ForgeError(
            "commit_limit",
            "Windows refused to reserve more memory: the paging file is too small.",
            "Close other applications or enlarge the paging file.",
            details={"cause": text},
        )
    if isinstance(error, OSError) and error.errno == 28:
        return ForgeError("disk_full", "The disk is full.", "Free some space, then resume from the last checkpoint.")
    return ForgeError("unexpected_error", f"{kind}: {text}", "This is probably a defect. The journal holds the technical details.")


def main(argv: list[str]) -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--job-dir", type=Path, required=True)
    folder = parser.parse_args(argv).job_dir
    try:
        worker = Worker(folder)
    except ForgeError as error:
        print(f"{error.code}: {error.message}")
        return 3
    try:
        fields = handler_for(worker.kind, worker.spec.get("backend"))(worker)
        worker.finish("succeeded", fields)
        return 0
    except Cancelled:
        worker.finish("cancelled", {"stopped_at_step": worker.status["step"]})
        return 0
    except ForgeError as error:
        print(f"{error.code}: {error.message}")
        worker.finish("failed", error=error.as_dict())
        return 1
    except BaseException as error:
        traceback.print_exc()
        worker.finish("failed", error=explain(error).as_dict())
        return 1
