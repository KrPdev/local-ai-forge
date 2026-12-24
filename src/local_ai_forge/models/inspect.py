"""Look at a model folder and say what it is, whether it is safe, and what is missing."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

from .. import fsio
from ..errors import ForgeError
from . import architecture, weights

_PICKLED = (".bin", ".pt", ".pth", ".ckpt", ".pkl")
_IDENTITY = (".safetensors", ".json", ".jinja", ".model", ".txt")
_LOADED = (*_IDENTITY, *_PICKLED, ".py")  # a new file of this kind could change what is loaded


def _read(path: Path) -> dict[str, Any]:
    if not path.is_file():
        return {}
    try:
        value = json.loads(path.read_text(encoding="utf-8"))
    except (UnicodeDecodeError, json.JSONDecodeError):
        raise ForgeError("corrupt_file", f"{path.name} is not valid JSON.") from None
    return value if isinstance(value, dict) else {}


def _license(folder: Path) -> str | None:
    """What the model card or the licence file declares. A declaration, not legal advice."""
    card = folder / "README.md"
    if card.is_file():
        found = re.search(r"^license:\s*([\w.\-]+)", card.read_text(encoding="utf-8", errors="replace")[:4000], re.MULTILINE)
        if found:
            return found[1].lower()
    text = (folder / "LICENSE").read_text(encoding="utf-8", errors="replace")[:600] if (folder / "LICENSE").is_file() else ""
    if "Apache License" in text and "Version 2.0" in text:
        return "apache-2.0"
    return "mit" if "MIT License" in text else None


def chat_template(folder: Path) -> str | None:
    separate = folder / "chat_template.jinja"
    if separate.is_file():
        return separate.read_text(encoding="utf-8")
    template = _read(folder / "tokenizer_config.json").get("chat_template")
    return template if isinstance(template, str) and template.strip() else None


def folder(path: Path) -> dict[str, Any]:
    """Facts and problems. Raises only when the folder is not a model at all."""
    path = Path(path)
    if fsio.is_link(path) or not path.is_dir():
        raise ForgeError("not_a_model", "This is not a folder.", "Choose the folder that contains config.json.")
    if not (path / "config.json").is_file():
        raise ForgeError("not_a_model", "This folder has no config.json.", "Choose the folder that contains config.json and the .safetensors files.")
    files = [p for p in fsio.walk_files(path) if p.parent == path]
    config, tokenizer = _read(path / "config.json"), _read(path / "tokenizer_config.json")
    problems: list[dict[str, str]] = []

    def problem(code: str, message: str, severity: str = "error") -> None:
        problems.append({"code": code, "severity": severity, "message": message})

    if config.get("auto_map") or tokenizer.get("auto_map"):
        problem("remote_code", "This model needs Python code that ships with it. Local AI Forge never runs it.")
    if config.get("quantization_config"):
        problem("already_quantized", "This model is already quantised. Start from the original weights.")
    try:
        shape = architecture.parse(config)
        if shape.family not in architecture.FAMILIES:
            problem("unsupported_architecture", f"The architecture {shape.family!r} is not supported yet.")
    except ForgeError as error:
        shape = None
        problem(error.code, error.message)

    tensors = [p for p in files if p.suffix == ".safetensors"]
    facts: dict[str, Any] = {"parameters": None, "by_type": {}, "shapes": {}}
    if tensors:
        facts = weights.summary(tensors)
        embedding = facts["shapes"].get("model.embed_tokens.weight")
        if shape and embedding and embedding != [shape.vocabulary, shape.hidden]:
            problem("shape_mismatch", "The weights do not match config.json. Files from two models may be mixed.")
    elif any(p.suffix in _PICKLED for p in files):
        problem("unsafe_weights", "The weights are stored in a format that can run code when it is opened. Use a safetensors version.")
    else:
        problem("no_weights", "No .safetensors file was found.")
    if (path / "adapter_config.json").exists():
        problem("embedded_adapter", "This folder also holds an adapter, which would be applied without a word. Choose the folder of the base model alone.")
    if not any((path / n).is_file() for n in ("tokenizer.json", "tokenizer.model", "vocab.json")):
        problem("no_tokenizer", "The tokenizer is missing.")
    template = chat_template(path)
    if template is None:
        problem("no_chat_template", "The conversation template is missing. Choose an instruct or chat version of this model.")

    manifest = [{"path": p.name, "size": p.stat().st_size, "sha256": fsio.sha256_file(p)} for p in files if p.suffix in _IDENTITY]
    return {
        "config": config,
        "family": config.get("model_type"),
        "parameters": facts["parameters"],
        "by_type": facts["by_type"],
        "weight_bytes": sum(p.stat().st_size for p in tensors),
        "license": _license(path),
        "chat_template_sha256": hashlib.sha256(template.encode()).hexdigest() if template else None,
        "files": manifest,
        "others": sorted(p.relative_to(path).as_posix() for p in fsio.walk_files(path) if not (p.parent == path and p.suffix in _IDENTITY)),
        "fingerprint": fsio.digest([[f["path"], f["size"], f["sha256"]] for f in manifest]),
        "problems": problems,
    }


def verify(path: Path, info: dict[str, Any]) -> list[dict[str, str]]:
    """The model on disk is byte for byte the one that was registered, and nothing was added that a loader would read."""
    known = set(info.get("others", ()))
    found = fsio.verify_tree(path, info["files"])
    return [p for p in found if p["problem"] != "unexpected" or (p["path"] not in known and p["path"].lower().endswith(_LOADED))]


def intact(path: Path, info: dict[str, Any]) -> None:
    """The check that comes just before loading, in the application and again in the worker."""
    problems = verify(path, info) if Path(path).is_dir() else [{"path": Path(path).name, "problem": "missing"}]
    if problems:
        raise ForgeError(
            "model_changed",
            "The files of the base model changed since it was added.",
            "Results would not be comparable. Restore the files, or add the model again.",
            status=409,
            details=problems[:10],
        )
