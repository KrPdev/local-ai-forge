"""An exported adapter: complete, sealed, and refused when anything looks wrong."""

import json
import struct
import zipfile

import pytest

from local_ai_forge import bundle, fsio
from local_ai_forge.errors import ForgeError

FACTS = {
    "name": "Diagnostic helper",
    "evidence": "micro",
    "kind": "peft-lora",
    "base_model": {"name": "tiny", "repo": None, "revision": None, "license": "mit", "fingerprint": "a" * 64},
    "dataset": {"name": "corpus", "fingerprint": "b" * 64, "license": "CC-BY-4.0", "source": "hand-written", "splits": {"train": 3, "test": 2}},
    "training": {
        "recipe": {"rank": 4, "seed": 7},
        "steps": 12,
        "stop_reason": "finished",
        "device": "cpu",
        "loss": {"first": 2.0, "last": 1.0},
        "versions": {"torch": "2.16.0"},
    },
    "contract": {"minimum_gain": 0.1, "primary": "correct", "scorer": "forge-diagnostic.v1", "confidence": 0.9},
    "evaluation": {
        "verdict": "not_demonstrated",
        "test_set_uses": 4,
        "main": {"before": 0.1, "after": 0.12, "difference": 0.02, "low": -0.05, "high": 0.09, "examples": 72, "families": 24},
    },
}


def adapter(folder):
    folder.mkdir()
    head = json.dumps({"base_model.model.q_proj.lora_A.weight": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}}).encode()
    (folder / "adapter_model.safetensors").write_bytes(struct.pack("<Q", len(head)) + head + b"\0" * 8)
    fsio.write_json(folder / "adapter_config.json", {"peft_type": "LORA", "base_model_name_or_path": "tiny", "r": 4})
    fsio.write_json(folder / "samples.json", {"items": [{"prompt": [{"role": "user", "content": "hi"}], "text": "hello"}]})
    return folder


@pytest.fixture
def made(tmp_path):
    folder = tmp_path / "bundle"
    bundle.prepare(folder, adapter(tmp_path / "adapter"), FACTS, report=FACTS["evaluation"])
    bundle.seal(folder, FACTS, {"identical": 1, "of": 1})
    return folder


def packed(tmp_path, made, name="b.zip"):
    return bundle.pack(made, tmp_path / name)


def test_bundle_is_complete_and_checks_itself(made):
    manifest = bundle.check(made)
    assert {f["path"] for f in manifest["files"]} == {
        "adapter_model.safetensors",
        "adapter_config.json",
        "samples.json",
        "evaluation.json",
        "README.md",
        "LICENSES.md",
    }
    assert manifest["verification"] == {"identical": 1, "of": 1}
    assert manifest["base_model"]["fingerprint"] == "a" * 64


def test_model_card_tells_the_truth(made):
    card = (made / "README.md").read_text(encoding="utf-8")
    assert "library_name: peft" in card
    assert "not demonstrated" in card.lower()
    assert "MICRO" in card and "before this export: 4" in card
    assert "| Right verdicts | 72 | 24 |" in card and "90% interval" in card and "95%" not in card
    assert "CC-BY-4.0" in (made / "LICENSES.md").read_text(encoding="utf-8")


def test_card_never_claims_an_evaluation_that_did_not_happen(tmp_path):
    folder = tmp_path / "bundle"
    bundle.prepare(folder, adapter(tmp_path / "adapter"), {**FACTS, "evaluation": None}, report=None)
    card = (folder / "README.md").read_text(encoding="utf-8")
    assert "not evaluated" in card.lower() and not (folder / "evaluation.json").exists()


def test_round_trip_through_a_zip(tmp_path, made):
    target = tmp_path / "again"
    manifest = bundle.unpack(packed(tmp_path, made), target)
    assert manifest == bundle.check(made)
    assert fsio.tree_manifest(target) == fsio.tree_manifest(made)


@pytest.mark.parametrize("damage", ["changed", "missing", "extra", "manifest"])
def test_damaged_folders_are_refused(made, damage):
    if damage == "changed":
        (made / "adapter_config.json").write_text("{}", encoding="utf-8")
    elif damage == "missing":
        (made / "samples.json").unlink()
    elif damage == "extra":
        (made / "run_me.py").write_text("print(1)", encoding="utf-8")
    else:
        (made / "manifest.json").write_text('{"format": 1}', encoding="utf-8")
    with pytest.raises(ForgeError) as caught:
        bundle.check(made)
    assert caught.value.code in ("bundle_damaged", "invalid_bundle")


def rewrite(source, target, change):
    with zipfile.ZipFile(source) as old, zipfile.ZipFile(target, "w") as new:
        change(old, new)
    return target


@pytest.mark.parametrize("name", ["../evil.txt", "/abs.txt", "a/../../b", "C:\\x.txt", "sub/inside.txt", "nul"])
def test_hostile_names_never_leave_the_folder(tmp_path, made, name):
    def change(old, new):
        for item in old.infolist():
            new.writestr(item, old.read(item))
        new.writestr(name, "x")

    bad = rewrite(packed(tmp_path, made), tmp_path / "bad.zip", change)
    with pytest.raises(ForgeError):
        bundle.unpack(bad, tmp_path / "out")
    assert not (tmp_path / "out").exists() and not (tmp_path / "evil.txt").exists()


def test_links_and_bombs_are_refused(tmp_path, made):
    def link(old, new):
        info = zipfile.ZipInfo("samples.json")
        info.external_attr = 0o120777 << 16
        new.writestr(info, "/etc/passwd")

    with pytest.raises(ForgeError):
        bundle.unpack(rewrite(packed(tmp_path, made), tmp_path / "link.zip", link), tmp_path / "o1")

    def bomb(old, new):
        info = zipfile.ZipInfo("evaluation.json")
        info.compress_type = zipfile.ZIP_DEFLATED
        new.writestr(info, b"0" * 80_000_000)

    with pytest.raises(ForgeError) as caught:
        bundle.unpack(rewrite(packed(tmp_path, made), tmp_path / "bomb.zip", bomb), tmp_path / "o2")
    assert caught.value.code == "invalid_bundle"


def test_a_file_that_is_not_a_zip_is_explained(tmp_path):
    (tmp_path / "x.zip").write_bytes(b"hello")
    with pytest.raises(ForgeError) as caught:
        bundle.unpack(tmp_path / "x.zip", tmp_path / "o")
    assert caught.value.code == "invalid_bundle"


@pytest.mark.parametrize(
    "config", [{"auto_mapping": {"base_model_class": "X"}}, {"base_model_name_or_path": "C:\\Users" + "\\someone\\model"}, {"peft_type": "EVIL"}]
)
def test_adapter_configuration_cannot_carry_code_or_local_paths(tmp_path, config):
    source = adapter(tmp_path / "adapter")
    fsio.write_json(source / "adapter_config.json", {"peft_type": "LORA", "base_model_name_or_path": "tiny", **config})
    with pytest.raises(ForgeError) as caught:
        bundle.prepare(tmp_path / "bundle", source, FACTS, report=None)
    assert caught.value.code == "unsafe_adapter"
