"""Where a project stands, computed from facts each time. Nothing here is stored, so nothing can be out of date.

A stage is done only while the settings that produced it are still the current ones.
"""

from __future__ import annotations

from typing import Any

from . import fsio
from .jobs import state

KEYS = ("project", "dataset", "model", "preflight", "training", "evaluation", "export")
RESUMABLE = frozenset({state.CANCELLED, state.FAILED, state.INTERRUPTED})


def adapter_hash(job: dict[str, Any] | None) -> str | None:
    outputs = ((job or {}).get("result") or {}).get("outputs", [])
    return next((o["sha256"] for o in outputs if o["path"].endswith("adapter_model.safetensors")), None)


def _stage(key: str, status: str, seal: str | None = None, **facts: Any) -> dict[str, Any]:
    return {"key": key, "state": status, "seal": seal, **facts}


def _busy(jobs: list[dict[str, Any]]) -> dict[str, Any] | None:
    return next((j for j in jobs if j["state"] not in state.TERMINAL), None)


def current_training(jobs: list[dict[str, Any]], inputs: str | None) -> dict[str, Any] | None:
    """The latest successful training made with exactly these settings."""
    done = [j for j in jobs if j["kind"] == "train" and j["state"] == state.SUCCEEDED and inputs and j["spec"]["inputs"] == inputs]
    return done[-1] if done else None


def compute(
    project: dict[str, Any],
    dataset: dict[str, Any] | None,
    model: dict[str, Any] | None,
    inputs: str | None,
    check: dict[str, Any] | None,
    jobs: list[dict[str, Any]],
    exports: list[dict[str, Any]],
) -> list[dict[str, Any]]:
    """`jobs` in the order of their creation; `inputs` is the fingerprint of the current settings, or None."""
    found = [_stage("project", "done", fsio.digest([project["id"], project["created_at"]]))]
    if not dataset:
        found.append(_stage("dataset", "todo"))
    elif dataset["status"] != "sealed":
        found.append(_stage("dataset", "attention", dataset_id=dataset["id"]))
    else:
        found.append(_stage("dataset", "done", dataset["fingerprint"], dataset_id=dataset["id"]))
    found.append(_stage("model", "done", model["fingerprint"], model_id=model["id"]) if model else _stage("model", "todo"))

    if check and check["inputs"]:
        status = "stale" if check["inputs"] != inputs else "failed" if check["result"]["verdict"] == "blocked" else "done"
        found.append(_stage("preflight", status, fsio.digest([check["inputs"], check["at"]]) if status == "done" else None, verdict=check["result"]["verdict"]))
    else:
        found.append(_stage("preflight", "ready" if inputs else "todo"))
    checked = found[-1]["state"] == "done"

    trainings = [j for j in jobs if j["kind"] == "train"]
    training, busy = current_training(jobs, inputs), _busy(trainings)
    same = [j for j in trainings if inputs and j["spec"]["inputs"] == inputs]
    if busy:
        found.append(_stage("training", "running", job_id=busy["id"]))
    elif training:
        found.append(_stage("training", "done", adapter_hash(training), job_id=training["id"], stop_reason=training["result"]["stop_reason"]))
    elif same:
        last = same[-1]
        found.append(_stage("training", "attention" if last["state"] == state.CANCELLED else "failed", job_id=last["id"]))
    elif trainings:
        old = next((j for j in reversed(trainings) if j["state"] == state.SUCCEEDED), trainings[-1])
        found.append(_stage("training", "stale", job_id=old["id"]))
    else:
        found.append(_stage("training", "ready" if checked else "todo"))

    evaluations = [j for j in jobs if j["kind"] == "evaluate"]
    mine = [j for j in evaluations if training and j["parent_id"] == training["id"]]
    good = [j for j in mine if j["state"] == state.SUCCEEDED]
    if busy := _busy(evaluations):
        found.append(_stage("evaluation", "running", job_id=busy["id"]))
    elif good:
        result = good[-1]["result"]
        found.append(_stage("evaluation", "done", result["report_sha256"], job_id=good[-1]["id"], verdict=result["verdict"]))
    elif mine:
        found.append(_stage("evaluation", "failed", job_id=mine[-1]["id"]))
    elif training:
        found.append(_stage("evaluation", "ready"))
    else:
        found.append(_stage("evaluation", "stale", job_id=evaluations[-1]["id"]) if evaluations else _stage("evaluation", "todo"))

    own = [e for e in exports if training and e["training_id"] == training["id"]]  # most recent first
    if own:
        status = {"checking": "running", "verified": "done", "failed": "failed", "unverified": "attention"}[own[0]["status"]]
        found.append(_stage("export", status, own[0]["manifest_sha256"] if status == "done" else None, export_id=own[0]["id"], job_id=own[0]["job_id"]))
    elif training:
        found.append(_stage("export", "ready"))
    else:
        found.append(_stage("export", "stale", export_id=exports[0]["id"]) if exports else _stage("export", "todo"))
    return found


def following(found: list[dict[str, Any]]) -> str | None:
    """The first stage that still needs somebody."""
    return next((s["key"] for s in found if s["state"] != "done"), None)
