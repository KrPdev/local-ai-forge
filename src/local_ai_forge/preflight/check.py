"""Compare the need with the machine and give one verdict with its reasons."""

from __future__ import annotations

from typing import Any

from ..errors import ForgeError
from ..models import architecture
from . import estimate

SMALL_TRAINING_SET, SMALL_TEST = 50, 20


def judge(machine: dict, environment: dict, model: dict | None, dataset: dict | None, recipe: dict) -> dict[str, Any]:
    checks: list[dict[str, Any]] = []

    def add(code: str, level: str, message: str, hint: str = "", **params: Any) -> None:
        checks.append({"code": code, "level": level, "message": message, "hint": hint, "params": params})

    device = environment.get("device", "cpu")
    if environment.get("ready"):
        add(
            "environment", "ok", f"Training environment ready ({environment['versions'].get('torch', '?')}).", version=environment["versions"].get("torch", "?")
        )
    else:
        add("environment", "error", "The training environment is not installed.", "Install it from the Preflight page. Nothing is downloaded before you agree.")
    if recipe["method"] == "qlora" and not (device == "cuda" and environment.get("bitsandbytes")):
        add("quantization", "error", "QLoRA needs an NVIDIA graphics card and bitsandbytes.", "Choose the LoRA method.")
    if (recipe["precision"] == "bf16" and device == "cuda" and not environment.get("bf16")) or (device == "cpu" and recipe["precision"] in ("bf16", "fp16")):
        add(
            "precision",
            "error",
            f"This machine does not support {recipe['precision']} for training.",
            "Set the precision to auto.",
            precision=recipe["precision"],
        )

    shape = _check_model(model, device, recipe, add)
    _check_dataset(dataset, recipe, add)
    budget: dict[str, Any] = {"accelerator": None, "memory": None, "commit": None, "disk": None, "duration": None}
    if shape:
        budget.update(_check_budget(machine, device, estimate.memory(shape, recipe, device), add))

    levels = {c["level"] for c in checks}
    verdict = "blocked" if "error" in levels else "ready_with_warnings" if "warning" in levels else "ready"
    return {"verdict": verdict, "checks": checks, "budget": budget, "machine": machine, "device": device}


def simulation(machine: dict, dataset: dict | None) -> dict[str, Any]:
    """The toy needs no environment, no graphics card and no budget worth estimating."""
    checks: list[dict[str, Any]] = []
    recipe = {"context": 10**9}

    def add(code: str, level: str, message: str, hint: str = "", **params: Any) -> None:
        checks.append({"code": code, "level": level, "message": message, "hint": hint, "params": params})

    add("simulation", "ok", "The simulation runs on the processor with the application itself. Nothing is downloaded.")
    _check_dataset(dataset, recipe, add)
    if dataset and dataset["info"]["origin"].get("builtin") != "forge-diagnostic":
        add("simulation_dataset", "error", "The simulation only understands the Forge Diagnostic dataset.", "Choose that dataset, or another model.")
    if machine["disk"]["free"] < 100 * 2**20:
        add("disk", "error", "Not enough disk space.", "Free some space.")
    verdict = "blocked" if any(c["level"] == "error" for c in checks) else "ready"
    empty = {"accelerator": None, "memory": None, "commit": None, "disk": None, "duration": None}
    return {"verdict": verdict, "checks": checks, "budget": empty, "machine": machine, "device": "cpu"}


def _check_model(model: dict | None, device: str, recipe: dict, add) -> architecture.Architecture | None:
    if not model:
        add("model", "error", "No model is selected.", "Choose one in the Model stage.")
        return None
    info = model["info"]
    try:
        shape = architecture.parse(info["config"])
    except ForgeError as error:
        add("model_config", "error", error.message, "Choose another model.")
        return None
    if blocking := [p for p in info["problems"] if p["severity"] == "error"]:
        add("model_problem", "error", blocking[0]["message"], "Choose another model.", problem=blocking[0]["code"])
    else:
        add("model", "ok", "The model is complete and needs no code of its own.")
    if not info.get("license"):
        add("license", "warning", "The licence of this model is unknown.", "Check that you are allowed to adapt and share it.")
    if shape.context and recipe["context"] > shape.context:
        add("context_model", "error", f"The model only accepts {shape.context} tokens.", "Reduce the context.", limit=shape.context)
    if device == "cpu" and architecture.total_parameters(shape) > 50_000_000:
        add(
            "slow_device",
            "warning",
            "Training this model without a graphics card can take hours or days.",
            "Use the micro model to try the whole path on the processor.",
        )
    return shape


def _check_dataset(dataset: dict | None, recipe: dict, add) -> None:
    if not dataset or dataset["status"] != "sealed":
        add("dataset", "error", "No sealed dataset is selected.", "Choose or seal one in the Dataset stage.")
        return
    report = dataset["info"]["report"]
    if report["leak_count"]:
        add(
            "leaks",
            "error",
            "Some test examples were already seen in training.",
            "Fix the split of this dataset, on the Datasets page.",
            count=report["leak_count"],
        )
        return
    examples = report["splits"]["train"]["records"]
    add("dataset", "ok", f"{examples} training examples, no leak found between splits.", count=examples)
    if examples < SMALL_TRAINING_SET:
        add("small_dataset", "warning", f"Only {examples} training examples.", "Expect memorisation rather than learning.", count=examples)
    families = report["splits"]["test"].get("groups", 0)
    if families < SMALL_TEST:
        add(
            "small_test",
            "warning",
            f"Only {families} test families: whatever the result, the verdict will be incomplete.",
            f"Add examples of other situations, until {SMALL_TEST} families are kept for the test.",
            count=families,
            needed=SMALL_TEST,
        )
    longest = report["lengths"].get("estimated_tokens_p95", 0)
    if longest > recipe["context"]:
        add(
            "context_length",
            "warning",
            f"Long examples (about {longest} tokens) exceed the context of {recipe['context']} and would be left out.",
            "Increase the context, or shorten the examples.",
            tokens=longest,
            context=recipe["context"],
        )


def _check_budget(machine: dict, device: str, need: dict, add) -> dict[str, Any]:
    memory, disk = machine["memory"], machine["disk"]
    card = max(machine["gpus"], key=lambda g: g["free"], default=None)
    budget = {
        "memory": {"estimated": need["memory"], "measured_free": memory["available"]},
        "commit": {"estimated": need["commit"], "measured_free": memory["commit_available"]},
        "disk": {"estimated": need["disk"], "measured_free": disk["free"]},
        "adapter_parameters": need["adapter_parameters"],
        "precision": need["precision"],
    }

    def compare(code: str, what: str, needed: dict, free: int, hint: str) -> None:
        params = {"need": needed["expected"], "high": needed["high"], "free": free}
        if needed["expected"] > free:
            add(code, "error", f"Not enough {what}.", hint, **params)
        elif needed["high"] > free:
            add(code, "warning", f"The {what} is tight: it may fail.", hint, **params)
        else:
            add(code, "ok", f"Enough {what}.", **params)

    if device == "cuda":
        budget["accelerator"] = {"estimated": need["accelerator"], "measured_free": card["free"] if card else 0}
        compare(
            "accelerator_memory",
            "graphics memory",
            need["accelerator"],
            card["free"] if card else 0,
            "Close applications that use the graphics card, reduce the context or the rank, or choose a smaller model.",
        )
    compare("memory", "free memory", need["memory"], memory["available"], "Close a few applications.")
    if machine["system"]["os"] == "Windows":
        compare(
            "commit_memory",
            "memory that Windows can still reserve",
            need["commit"],
            memory["commit_available"],
            "Close applications, or enlarge the Windows paging file. This limit is reached before the memory looks full.",
        )
    compare("disk", "disk space", {"expected": need["disk"], "high": 2 * need["disk"]}, disk["free"], "Free some space or move the workspace to another disk.")
    return budget
