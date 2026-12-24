"""An exported adapter: a small folder, or its zip, that proves what it is.

Only a fixed list of file names exists, every file is hashed in the manifest, and the
manifest is written last, after another process reloaded the adapter and obtained the
same text. A bundle never contains training or test examples of the user.
"""

from __future__ import annotations

import os
import re
import shutil
import zipfile
import zlib
from pathlib import Path
from typing import Any

from . import __version__, fsio
from .errors import ForgeError
from .ids import now
from .models import weights

FORMAT = 1
MANIFEST = "manifest.json"
WEIGHTS, CONFIG, SAMPLES, EVALUATION, CARD, LICENSES = (
    "adapter_model.safetensors",
    "adapter_config.json",
    "samples.json",
    "evaluation.json",
    "README.md",
    "LICENSES.md",
)
FILES = (WEIGHTS, CONFIG, SAMPLES, EVALUATION, CARD, LICENSES)
_TOLD_TWICE = ("verdict", "scorer", "main", "criteria", "not_measured", "test_set_uses")
_REQUIRED = set(FILES) - {EVALUATION}
_LIMIT = {WEIGHTS: 4 * 2**30}
_SMALL = 32 * 2**20
_LOCAL = re.compile(r"[A-Za-z]:[\\/]|^[\\/~]|\\")

_VERDICTS = {
    "improved": "Improvement demonstrated on the criteria fixed before training.",
    "improved_with_regressions": "Improvement demonstrated, but at least one safeguard failed.",
    "not_demonstrated": "Improvement NOT demonstrated: the measured difference is too small or too uncertain.",
    "closer_wording": "Closer to the expected wording. This does NOT show that the facts are right.",
    "closer_wording_with_regressions": "Closer to the expected wording, but at least one safeguard failed. This does NOT show that the facts are right.",
    "worse": "The adapter is WORSE than its base model on the test set.",
    "incomplete": "The evaluation is incomplete: some criteria could not be measured.",
}
_EVIDENCE = {
    "simulation": "SIMULATION: this is a toy made to try the application. It is not a language model.",
    "micro": "MICRO: trained with the real libraries on a tiny network made on the spot. It proves the path works, not that the result is useful.",
    "real": "REAL: trained and measured on a published language model.",
    "local": "LOCAL MODEL: trained and measured on a model from a folder of a computer. Its origin was not checked.",
}


def invalid(detail: str, hint: str = "Ask for the file again, or export it again.") -> ForgeError:
    return ForgeError("invalid_bundle", f"This is not a valid Local AI Forge export: {detail}.", hint)


# --- writing --------------------------------------------------------------------------------------


def _check_config(path: Path) -> None:
    """An adapter configuration is data. Refuse what could load code or reveal a local folder."""
    config = fsio.read_json(path)
    problem = None
    if not isinstance(config, dict) or (config.get("peft_type") != "LORA" and config.get("format") != "forge-simulation"):
        problem = "it is not a LoRA configuration"
    elif config.get("auto_mapping") or config.get("custom_module") or config.get("trust_remote_code"):
        problem = "it asks to load custom code"
    elif _LOCAL.search(str(config.get("base_model_name_or_path") or "")):
        problem = "it names a folder of a computer"
    if problem:
        raise ForgeError("unsafe_adapter", f"The adapter configuration was refused: {problem}.", "Only plain LoRA adapters are supported.")


def _percent(value: float) -> str:
    return f"{100 * value:.1f}%"


def _card(facts: dict[str, Any]) -> str:
    base, data, run, verdict = facts["base_model"], facts["dataset"], facts["training"], facts["evaluation"]
    peft = facts["kind"] == "peft-lora"
    head = [
        "---",
        *(["library_name: peft"] if peft else []),
        *([f"base_model: {base['repo']}"] if base.get("repo") else []),
        "tags: [lora, local-ai-forge]",
        "---",
    ]
    lines = [*head, "", f"# {facts['name']}", "", _EVIDENCE[facts["evidence"]], "", "## Result", ""]
    if verdict is None:
        lines.append("Not evaluated. Nothing is known about the quality of this adapter.")
    else:
        lines.append(_VERDICTS[verdict["verdict"]])
        if main := verdict["main"]:
            criteria = facts["contract"]
            metric = "Shared words" if criteria["primary"] == "overlap" else "Exact answers" if criteria["scorer"] == "text.v1" else "Right verdicts"
            lines += [
                "",
                f"| Measure | Test examples | Families | Base model | With adapter | Difference | {criteria['confidence']:.0%} interval |",
                "|---|---|---|---|---|---|---|",
                f"| {metric} | {main['examples']} | {main['families']} | {_percent(main['before'])} | {_percent(main['after'])} "
                f"| {_percent(main['difference'])} | {_percent(main['low'])} to {_percent(main['high'])} |",
                "",
                "The interval treats variants of one scenario as a whole. Details are in `evaluation.json`.",
            ]
        lines += [
            "",
            f"Uses of this test set before this export: {verdict['test_set_uses']}. The more often, the more a good result owes to chance.",
        ]
    lines += ["", "## Origin", "", f"- Base model: {base.get('repo') or base['name']}, revision {base.get('revision') or 'none (made locally)'}"]
    lines += [f"- Fingerprint of the base files: `{base['fingerprint']}`", f"- Training data: {data['name']}, fingerprint `{data['fingerprint']}`"]
    lines += [f"- {run['steps']} steps on {run['device']}, seed {run['recipe'].get('seed')}. The full recipe is in `manifest.json`.", ""]
    if peft and base.get("repo"):
        load = f'"{base["repo"]}", revision="{base["revision"]}"'
        lines += ["## Use", "", "```python", "from peft import PeftModel", "from transformers import AutoModelForCausalLM, AutoTokenizer", ""]
        lines += [f"tokenizer = AutoTokenizer.from_pretrained({load})", f"model = AutoModelForCausalLM.from_pretrained({load})"]
        lines += ['model = PeftModel.from_pretrained(model, "path/to/this/folder")', "```", ""]
    lines += ["## Limits", "", "- An adapter can memorise training examples. Do not share one that was trained on private data."]
    lines += ["- The result holds for this test set. It says nothing about other uses.", ""]
    return "\n".join(lines)


def _licenses(facts: dict[str, Any]) -> str:
    base, data = facts["base_model"], facts["dataset"]
    return "\n".join(
        [
            "# Licences",
            "",
            f"- Base model, not included here: {base.get('repo') or base['name']}, declared licence: {base.get('license') or 'unknown'}",
            f"- Training data, not included here: {data['name']}, declared licence: {data.get('license') or 'unknown'}, "
            f"source: {data.get('source') or 'unknown'}",
            "- Adapter: its licence was not chosen by the application. Check both lines above before you share it.",
            "",
        ]
    )


def prepare(folder: Path, adapter: Path, facts: dict[str, Any], report: dict[str, Any] | None) -> None:
    """Everything except the manifest. Without it the folder is not a valid bundle yet."""
    _check_config(adapter / CONFIG)
    weights.header(adapter / WEIGHTS)
    folder.mkdir(parents=True)
    for name in (WEIGHTS, CONFIG, SAMPLES):
        shutil.copyfile(adapter / name, folder / name)
    if report is not None:
        fsio.write_json(folder / EVALUATION, report)
    fsio.write_text(folder / CARD, _card(facts))
    fsio.write_text(folder / LICENSES, _licenses(facts))


def seal(folder: Path, facts: dict[str, Any], verification: dict[str, Any]) -> dict[str, Any]:
    if not verification.get("of") or verification["identical"] != verification["of"]:
        raise ForgeError(
            "export_not_identical",
            f"The exported adapter gave the same text for {verification.get('identical', 0)} of {verification.get('of', 0)} samples.",
            "Do not use this export. Export again; if it happens twice, report it.",
        )
    (folder / MANIFEST).unlink(missing_ok=True)  # sealing again after a crash must give the same bundle
    application = {"name": "local-ai-forge", "version": __version__}
    manifest = {"format": FORMAT, "application": application, "created_at": now(), **facts, "verification": verification, "files": fsio.tree_manifest(folder)}
    fsio.write_json(folder / MANIFEST, manifest)
    return manifest


def pack(folder: Path, target: Path) -> Path:
    """The same content always gives the same zip."""
    check(folder)
    temporary = target.with_name(f".{target.name}.{fsio.secrets.token_hex(4)}.tmp")
    try:
        with zipfile.ZipFile(temporary, "x") as archive:
            for path in fsio.walk_files(folder):
                info = zipfile.ZipInfo(path.name, date_time=(2020, 1, 1, 0, 0, 0))
                info.compress_type = zipfile.ZIP_STORED if path.name == WEIGHTS else zipfile.ZIP_DEFLATED
                info.external_attr = 0o644 << 16
                with open(path, "rb") as source, archive.open(info, "w", force_zip64=True) as stream:
                    shutil.copyfileobj(source, stream, fsio.CHUNK)
        os.replace(temporary, target)
    finally:
        temporary.unlink(missing_ok=True)
    return target


# --- reading ------------------------------------------------------------------------------------------


def check(folder: Path) -> dict[str, Any]:
    """The manifest of an intact bundle, or an error that says what is wrong."""
    if not (folder / MANIFEST).is_file():
        raise invalid("it has no manifest, so it was never completed or comes from another tool")
    manifest = fsio.read_json(folder / MANIFEST)
    try:
        names = {f["path"] for f in manifest["files"]}
        complete = manifest["format"] == FORMAT and names >= _REQUIRED and names <= set(FILES) and bool(manifest["base_model"]["fingerprint"])
        complete = complete and manifest["verification"]["of"] > 0 and isinstance(manifest["name"], str) and manifest["evidence"] in _EVIDENCE
        complete = complete and (manifest["evidence"] == "simulation") == (manifest["kind"] == "forge-simulation")
    except (KeyError, TypeError):
        complete = False
    if not complete:
        raise invalid("its manifest is incomplete or was made by a newer version")
    if problems := fsio.verify_tree(folder, manifest["files"], ignore=frozenset({MANIFEST})):
        raise ForgeError("bundle_damaged", "Some files changed after the export.", "Ask for the file again, or export it again.", details=problems[:10])
    _check_config(folder / CONFIG)
    if (fsio.read_json(folder / CONFIG).get("format") == "forge-simulation") != (manifest["evidence"] == "simulation"):
        raise invalid("its label does not match the kind of adapter it contains")
    weights.header(folder / WEIGHTS)
    _check_evaluation(folder, manifest.get("evaluation"))
    return manifest


def _check_evaluation(folder: Path, told: dict[str, Any] | None) -> None:
    """The summary of the manifest and the detailed file must tell the same story. This detects a careless edit, not a careful lie."""
    detailed = fsio.read_json(folder / EVALUATION) if (folder / EVALUATION).is_file() else None
    if told is None and detailed is None:
        return
    if (
        not isinstance(told, dict)
        or not isinstance(detailed, dict)
        or told.get("verdict") not in _VERDICTS
        or any(told.get(k) != detailed.get(k) for k in _TOLD_TWICE)
    ):
        raise invalid("its evaluation file and its manifest contradict each other")


def _copy_limited(archive: zipfile.ZipFile, info: zipfile.ZipInfo, target: Path) -> None:
    limit, done = _LIMIT.get(info.filename, _SMALL), 0
    with archive.open(info) as source, open(target, "xb") as stream:
        while block := source.read(fsio.CHUNK):
            done += len(block)
            if done > limit:  # the size written in the archive may be a lie
                raise invalid(f"{info.filename} is too large")
            stream.write(block)


def unpack(archive_path: Path, target: Path) -> dict[str, Any]:
    """Extract known file names only, check everything, then publish the folder in one move."""
    part = target.with_name(f".{target.name}.part")
    shutil.rmtree(part, ignore_errors=True)
    try:
        with zipfile.ZipFile(archive_path) as archive:
            entries = archive.infolist()
            names = [e.filename for e in entries]
            if len(set(names)) != len(names) or set(names) - {*FILES, MANIFEST}:
                raise invalid("it contains files that do not belong to an export")
            for entry in entries:
                if (entry.external_attr >> 16) & 0o170000 == 0o120000 or entry.flag_bits & 1:
                    raise invalid(f"{entry.filename} is a link or is encrypted")
                if entry.file_size > _LIMIT.get(entry.filename, _SMALL):
                    raise invalid(f"{entry.filename} is too large")
            part.mkdir(parents=True)
            for entry in entries:
                _copy_limited(archive, entry, part / entry.filename)
        manifest = check(part)
        os.replace(part, target)
        return manifest
    except (zipfile.BadZipFile, zipfile.LargeZipFile, zlib.error, EOFError, NotImplementedError) as error:
        raise invalid(f"the archive cannot be read ({type(error).__name__})") from None
    finally:
        shutil.rmtree(part, ignore_errors=True)
