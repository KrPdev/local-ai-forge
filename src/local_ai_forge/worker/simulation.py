"""SIMULATION backend: a toy that learns for real, without any language model.

The "base model" is a small frozen table that links words to verdicts, filled with noise.
The "adapter" is a genuine low-rank correction (two small matrices), trained by gradient
descent in plain Python on the training split. Losses, checkpoints, resume, reload and
scores are therefore real, but they say nothing about language models. Its only purpose
is to let anyone walk the whole path in seconds, offline, on any computer.
"""

from __future__ import annotations

import json
import math
import random
import re
import struct
import time
import zlib
from array import array
from pathlib import Path
from typing import Any

from .. import fsio
from ..diagnostic.policy import VERDICTS
from ..errors import ForgeError
from ..jobs import checkpoints
from ..models import inspect, weights
from .runtime import Worker

FEATURES, CLASSES = 1024, len(VERDICTS)
BASE, LEFT, RIGHT = "verdict_table", "lora_B", "lora_A"
_WORD = re.compile(r"[^\W\d_]+|\b[2-5]\d\d\b")  # words, and HTTP status codes
_COMMON = frozenset("the a an of to is it its in on and that this for with has have was were be been at by from as so our".split())
_CHECKS = {
    "server_unreachable": ["start_server", "confirm_port"],
    "wrong_endpoint": ["confirm_base_path"],
    "model_not_found": ["install_model"],
    "timeout": ["retry_longer_timeout", "check_load"],
    "generation_unverified": ["run_generation"],
    "contradictory_evidence": ["repeat_probe", "compare_environments"],
    "insufficient_evidence": ["list_models", "run_generation"],
    "generation_confirmed": ["none"],
}
Tensors = dict[str, tuple[list[int], list[float]]]

# --- files -------------------------------------------------------------------------


def save_tensors(path: Path, tensors: Tensors, dtype: str = "F32") -> None:
    code = {"F32": "f", "F64": "d"}[dtype]
    header, offset, body = {}, 0, bytearray()
    for name, (shape, values) in tensors.items():
        data = array(code, values).tobytes()
        header[name] = {"dtype": dtype, "shape": shape, "data_offsets": [offset, offset + len(data)]}
        offset += len(data)
        body += data
    raw = json.dumps(header, separators=(",", ":")).encode()
    fsio.write_bytes(path, struct.pack("<Q", len(raw)) + raw + bytes(body))


def load_tensors(path: Path, expected: dict[str, list[int]]) -> Tensors:
    """Only the tensors we know, in the shape we know: a crafted file cannot make us allocate anything else."""
    header = weights.header(path)
    if {name: info["shape"] for name, info in header.items()} != expected or any(info["dtype"] not in ("F32", "F64") for info in header.values()):
        raise ForgeError("invalid_weights", f"{path.name} does not hold the tensors of the simulation.", "Make it again.")
    data = path.read_bytes()
    start = 8 + struct.unpack("<Q", data[:8])[0]
    out: Tensors = {}
    for name, info in header.items():
        values = array({"F32": "f", "F64": "d"}[info["dtype"]])
        values.frombytes(data[start + info["data_offsets"][0] : start + info["data_offsets"][1]])
        out[name] = (info["shape"], values.tolist())
    return out


def create_model(folder: Path) -> None:
    """The frozen base: small random numbers, identical on every computer."""
    folder.mkdir(parents=True, exist_ok=True)
    noise = random.Random("local-ai-forge simulation base")  # noqa: S311 - a reproducible toy, not security
    table = [noise.gauss(0, 0.3) for _ in range(CLASSES * FEATURES)]
    fsio.write_json(folder / "config.json", {"model_type": "forge-simulation", "features": FEATURES, "verdicts": list(VERDICTS)})
    save_tensors(folder / "model.safetensors", {BASE: ([CLASSES, FEATURES], table)})


def _adapter_shapes(rank: Any) -> dict[str, list[int]]:
    if type(rank) is not int or not 1 <= rank <= 64:
        raise ForgeError("invalid_weights", "The rank of this simulation adapter is not possible.")
    return {RIGHT: [rank, FEATURES], LEFT: [CLASSES, rank]}


# --- the toy --------------------------------------------------------------------------


def _lines(prompt: list[dict[str, str]]) -> tuple[list[str], list[dict[int, float]]]:
    """Observation numbers, and for each one its words as numbered features."""
    head, found, body = prompt[-1]["content"].partition("Observations:\n")
    model = re.search(r"Expected model: (.+)", head)
    if not found or not model:
        raise ForgeError(
            "simulation_only_for_diagnostic",
            "The simulation only understands the Forge Diagnostic dataset.",
            "Choose that dataset, or a real model for your own data.",
        )
    names, rows = [], []
    for line in body.splitlines():
        name, _, text = line.partition(". ")
        words = _WORD.findall(text.replace(model[1], " expectedmodel ").casefold())
        features = {zlib.crc32(word.encode()) % FEATURES: 1.0 for word in words if word not in _COMMON}
        names.append(name)
        rows.append(features)
    size = math.sqrt(sum(v * v for row in rows for v in row.values())) or 1.0
    return names, [{k: v / size for k, v in row.items()} for row in rows]


class Toy:
    def __init__(self, folder: Path, adapter: Tensors | None = None, scale: float = 0.0):
        self.base = load_tensors(folder / "model.safetensors", {BASE: [CLASSES, FEATURES]})[BASE][1]
        self.rank = adapter[RIGHT][0][0] if adapter else 0
        self.right = adapter[RIGHT][1] if adapter else []
        self.left = adapter[LEFT][1] if adapter else []
        self.scale = scale

    def hidden(self, features: dict[int, float]) -> list[float]:
        return [sum(self.right[r * FEATURES + k] * v for k, v in features.items()) for r in range(self.rank)]

    def scores(self, features: dict[int, float]) -> list[float]:
        hidden = self.hidden(features)
        return [
            sum(self.base[c * FEATURES + k] * v for k, v in features.items())
            + self.scale * sum(self.left[c * self.rank + r] * hidden[r] for r in range(self.rank))
            for c in range(CLASSES)
        ]

    def answer(self, prompt: list[dict[str, str]]) -> str:
        names, rows = _lines(prompt)
        by_line = [self.scores(row) for row in rows]
        totals = [sum(column) for column in zip(*by_line, strict=True)]
        best = max(range(CLASSES), key=lambda c: totals[c])
        verdict = VERDICTS[best]
        wanted = 2 if verdict == "contradictory_evidence" else 1
        strongest = sorted(range(len(names)), key=lambda i: -by_line[i][best])[:wanted]
        return json.dumps(
            {
                "evidence": [names[i] for i in sorted(strongest)],
                "verdict": verdict,
                "generation_proven": verdict == "generation_confirmed",
                "next_checks": _CHECKS[verdict],
            }
        )

    def adapter(self) -> Tensors:
        return {RIGHT: ([self.rank, FEATURES], self.right), LEFT: ([CLASSES, self.rank], self.left)}


def _softmax(values: list[float]) -> list[float]:
    top = max(values)
    exps = [math.exp(v - top) for v in values]
    total = sum(exps)
    return [e / total for e in exps]


def _together(prompt: list[dict[str, str]]) -> dict[int, float]:
    merged: dict[int, float] = {}
    for row in _lines(prompt)[1]:
        for key, value in row.items():
            merged[key] = merged.get(key, 0.0) + value
    return merged


def _loss(toy: Toy, data: list[tuple[dict[int, float], int]]) -> float:
    return sum(-math.log(max(_softmax(toy.scores(x))[y], 1e-300)) for x, y in data) / len(data)


# --- jobs ----------------------------------------------------------------------------------

BATCH = 8


def _base(spec: dict[str, Any]) -> Path:
    """The files may have changed while the job was waiting: check them just before they are read."""
    path = Path(spec["model"]["path"])
    if "manifest" in spec["model"]:
        inspect.intact(path, spec["model"]["manifest"])
    return path


def _prepare(rows: list[dict[str, Any]]) -> list[tuple[dict[int, float], int]]:
    out = []
    for row in rows:
        features = _together(row["prompt"])
        if row["label"] not in VERDICTS:
            raise ForgeError("simulation_only_for_diagnostic", "The simulation only understands the Forge Diagnostic dataset.")
        out.append((features, VERDICTS.index(row["label"])))
    return out


def _step(toy: Toy, batch: list[tuple[dict[int, float], int]], rate: float) -> tuple[float, float]:
    """One exact gradient step on the two small matrices. The base table is only read."""
    rank, scale = toy.rank, toy.scale
    grad_left = [0.0] * (CLASSES * rank)
    grad_right: dict[int, float] = {}
    loss = 0.0
    for features, label in batch:
        hidden = toy.hidden(features)
        chances = _softmax(toy.scores(features))
        loss -= math.log(max(chances[label], 1e-300))
        error = [(p - (c == label)) * scale / len(batch) for c, p in enumerate(chances)]
        back = [sum(error[c] * toy.left[c * rank + r] for c in range(CLASSES)) for r in range(rank)]
        for c in range(CLASSES):
            for r in range(rank):
                grad_left[c * rank + r] += error[c] * hidden[r]
        for r in range(rank):
            for key, value in features.items():
                slot = r * FEATURES + key
                grad_right[slot] = grad_right.get(slot, 0.0) + back[r] * value
    for i, g in enumerate(grad_left):
        toy.left[i] -= rate * g
    for i, g in grad_right.items():
        toy.right[i] -= rate * g
    return loss / len(batch), math.sqrt(sum(g * g for g in grad_left) + sum(g * g for g in grad_right.values()))


def _save_checkpoint(worker: Worker, toy: Toy, step: int, recipe: dict[str, Any], measured: dict[str, Any]) -> None:
    folder = worker.path("checkpoints", f"step-{step:06d}")
    folder.mkdir(exist_ok=True)
    save_tensors(folder / "adapter_model.safetensors", toy.adapter(), "F64")  # full precision: resuming changes nothing
    fsio.write_json(folder / "state.json", {"step": step})
    checkpoints.seal(folder, step, **checkpoints.origin(worker.spec), measured=measured)
    checkpoints.prune(folder.parent, recipe["keep_checkpoints"])
    worker.event("checkpoint", step=step, name=folder.name)


def train(worker: Worker) -> dict[str, Any]:
    spec, recipe = worker.spec, worker.spec["recipe"]
    model = _base(spec)
    worker.phase("preparing_data")
    data = _prepare(worker.input("train"))
    held = _prepare(worker.input("validation"))
    before = fsio.sha256_file(model / "model.safetensors")
    noise = random.Random(recipe["seed"])  # noqa: S311 - reproducible initialisation
    right = [noise.gauss(0, 0.05) for _ in range(recipe["rank"] * FEATURES)]
    adapter = {RIGHT: ([recipe["rank"], FEATURES], right), LEFT: ([CLASSES, recipe["rank"]], [0.0] * (CLASSES * recipe["rank"]))}
    initial = fsio.digest([v for _, v in adapter.values()])  # before any learning, also when the training is resumed
    start, before_it = 0, {"first_loss": None, "last_loss": None, "largest_gradient": 0.0}
    if resume := spec.get("resume"):
        folder = Path(resume["path"])
        manifest = checkpoints.resumable(folder, spec)
        start, before_it = manifest["step"], manifest["measured"]
        adapter = load_tensors(folder / "adapter_model.safetensors", _adapter_shapes(recipe["rank"]))
    toy = Toy(model, adapter, recipe["alpha"] / recipe["rank"])

    per_epoch = math.ceil(len(data) / BATCH)
    total = recipe["max_steps"] or per_epoch * recipe["epochs"]
    worker.status["total_steps"] = total
    worker.phase("training")
    measured = dict(before_it)  # a training resumed after its last step has nothing left to measure, yet its proofs remain
    losses, norms = [], []
    began = time.perf_counter()
    for step in range(start + 1, total + 1):
        epoch, position = divmod(step - 1, per_epoch)
        order = list(range(len(data)))
        random.Random(f"{recipe['seed']}-{epoch}").shuffle(order)  # noqa: S311 - reproducible order
        batch = [data[i] for i in order[position * BATCH : (position + 1) * BATCH]]
        rate = recipe["learning_rate"] * (1 - (step - 1) / total)
        loss, norm = _step(toy, batch, rate)
        if not math.isfinite(loss):
            raise ForgeError("loss_not_finite", "The loss is no longer a number.", "Lower the learning rate.")
        losses.append(loss)
        norms.append(norm)
        first = loss if measured["first_loss"] is None else measured["first_loss"]
        measured = {"first_loss": first, "last_loss": loss, "largest_gradient": max(measured["largest_gradient"], norm)}
        worker.status["step"] = step
        worker.event("metric", step=step, epoch=round(step / per_epoch, 3), loss=round(loss, 6), learning_rate=rate, grad_norm=round(norm, 6))
        if held and (step % recipe["eval_every"] == 0 or step == total):
            worker.event("eval", step=step, validation_loss=round(_loss(toy, held), 6))
        stopping = worker.cancel_requested() and step < total
        if step % recipe["save_every"] == 0 or stopping or step == total:
            _save_checkpoint(worker, toy, step, recipe, measured)
        if stopping:
            worker.check_cancel()

    worker.phase("saving")
    folder = worker.path("adapter", "adapter_model.safetensors").parent
    save_tensors(folder / "adapter_model.safetensors", toy.adapter())
    facts = {"format": "forge-simulation", "r": recipe["rank"], "lora_alpha": recipe["alpha"], "base_sha256": before}
    fsio.write_json(folder / "adapter_config.json", facts)
    reloaded = _with_adapter(model, folder)
    samples = [{"prompt": p, "text": reloaded.answer(p)} for p in spec.get("sample_prompts", [])]
    fsio.write_json(folder / "samples.json", {"items": samples})
    worker.declare("adapter/adapter_model.safetensors", "adapter/adapter_config.json", "adapter/samples.json")
    return {
        "steps": total,
        "resumed_from_step": start or None,
        "stop_reason": "finished",
        "loss": {"first": measured["first_loss"], "last": measured["last_loss"]},
        "seconds_per_step": (time.perf_counter() - began) / max(1, len(losses)),
        "proofs": {
            "finite_loss": all(math.isfinite(v) for v in losses),
            "gradients": {"finite": all(math.isfinite(v) for v in norms), "largest": measured["largest_gradient"]},
            "adapter_changed": fsio.digest([v for _, v in toy.adapter().values()]) != initial,
            "base_unchanged": fsio.sha256_file(model / "model.safetensors") == before,
        },
        "trainable_parameters": recipe["rank"] * (FEATURES + CLASSES),
    }


def _with_adapter(model: Path, folder: Path) -> Toy:
    config = fsio.read_json(folder / "adapter_config.json")
    if config.get("format") != "forge-simulation" or config["base_sha256"] != fsio.sha256_file(model / "model.safetensors"):
        raise ForgeError("wrong_base", "This adapter was made for another base model.", "Select the base model named in its manifest.")
    return Toy(model, load_tensors(folder / "adapter_model.safetensors", _adapter_shapes(config.get("r"))), config["lora_alpha"] / config["r"])


def _reload_check(toy: Toy, folder: Path) -> dict[str, int]:
    items = fsio.read_json(folder / "samples.json")["items"]
    return {"identical": sum(toy.answer(i["prompt"]) == i["text"] for i in items), "of": len(items)}


def verify(worker: Worker) -> dict[str, Any]:
    folder = Path(worker.spec["adapter"]["path"])
    worker.phase("generating")
    return {"reload": _reload_check(_with_adapter(_base(worker.spec), folder), folder), "device": "cpu"}


def evaluate(worker: Worker) -> dict[str, Any]:
    spec = worker.spec
    model, cases = _base(spec), worker.input("cases")
    adapter = Path(spec["adapter"]["path"]) if spec.get("adapter") else None
    done, reload = 0, None
    worker.status["total_steps"] = len(cases) * len(spec["contenders"])
    for name in spec["contenders"]:
        worker.phase(f"generating_{name}")
        if name == "adapter":
            toy = _with_adapter(model, adapter)
            reload = _reload_check(toy, adapter)
        else:
            toy = Toy(model)
        rows = []
        for case in cases:
            began = time.perf_counter()
            text = toy.answer(case["prompt"])
            rows.append({"id": case["id"], "text": text, "seconds": round(time.perf_counter() - began, 6), "tokens": None})
            done += 1
            worker.status["step"] = done
            if done % 20 == 0:
                worker.event("metric", step=done, contender=name)
                worker.check_cancel()
        fsio.write_jsonl(worker.path("output", f"{name}.jsonl"), rows)
        worker.declare(f"output/{name}.jsonl")
    return {"reload": reload, "device": "cpu"}
