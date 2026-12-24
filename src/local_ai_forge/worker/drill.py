"""A job that does nothing useful, on purpose: it rehearses success, failure, crash and cancellation.

The tests run it to show that a stopped or broken worker is reported as such.
"""

from __future__ import annotations

import os
import time

from ..errors import ForgeError
from .runtime import Worker


def run(worker: Worker) -> dict:
    spec = worker.spec
    if spec.get("report_environment"):
        worker.event("environment", names=sorted(os.environ))
    if spec.get("print"):
        print(spec["print"])
    for number in range(spec.get("flood", 0)):
        print(f"flood line {number} " + "of a very chatty library " * 5)
    if spec.get("flood"):
        print("last line of the flood")
    worker.phase("stepping")
    worker.status["total_steps"] = spec["steps"]
    for step in range(1, spec["steps"] + 1):
        if not spec.get("ignore_cancel"):
            worker.check_cancel()
        if step == spec.get("fail_at"):
            raise ForgeError("drill_failure", "This drill was asked to fail.", "Nothing to fix: the failure was reported as intended.")
        if step == spec.get("allocate_at"):
            bytearray(1 << 60)  # more than any computer has: the refusal is real
        if step == spec.get("crash_at"):
            os._exit(9)
        time.sleep(spec.get("step_seconds", 0))
        worker.status["step"] = step
        worker.event("metric", step=step)
    worker.path("output", "drill.txt").write_text("done\n", encoding="utf-8")
    worker.declare("output/drill.txt")
    if spec.get("wrong_nonce"):
        worker.nonce = "0" * 32
    if spec.get("lie"):
        finish = worker.finish

        def lying_finish(status, fields=None, error=None):
            finish(status, fields, error)
            worker.path("output", "drill.txt").write_text("changed after the declaration\n", encoding="utf-8")

        worker.finish = lying_finish  # type: ignore[method-assign]
    return {}
