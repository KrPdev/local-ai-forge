import json
import struct

import pytest

from helpers import tiny_model, write_safetensors
from local_ai_forge import fsio
from local_ai_forge.errors import ForgeError
from local_ai_forge.models import architecture, catalog, inspect, weights


def test_header_gives_parameters_and_types_without_loading_weights(tmp_path):
    write_safetensors(tmp_path / "m.safetensors", {"a": ("F32", (3, 4)), "b": ("BF16", (10,))})
    info = weights.summary([tmp_path / "m.safetensors"])
    assert info["parameters"] == 22
    assert info["by_type"] == {"BF16": 10, "F32": 12}
    assert info["shapes"]["a"] == [3, 4]


@pytest.mark.parametrize(
    "content",
    [b"", b"\x05\0\0", struct.pack("<Q", 10**12) + b"{}", struct.pack("<Q", 4) + b"nope", struct.pack("<Q", 2) + b"[]"],
)
def test_malformed_weights_are_refused(tmp_path, content):
    (tmp_path / "m.safetensors").write_bytes(content)
    with pytest.raises(ForgeError) as caught:
        weights.summary([tmp_path / "m.safetensors"])
    assert caught.value.code == "invalid_weights"


def test_offsets_outside_the_file_are_refused(tmp_path):
    raw = json.dumps({"a": {"dtype": "F32", "shape": [2], "data_offsets": [0, 8]}}).encode()
    (tmp_path / "m.safetensors").write_bytes(struct.pack("<Q", len(raw)) + raw + b"\0" * 4)
    with pytest.raises(ForgeError):
        weights.summary([tmp_path / "m.safetensors"])


def test_a_healthy_local_model_is_accepted_and_fingerprinted(tmp_path):
    info = inspect.folder(tiny_model(tmp_path / "m"))
    assert info["problems"] == []
    assert info["parameters"] == 32 * 8 + 8
    assert info["chat_template_sha256"]
    assert info["fingerprint"] == inspect.folder(tmp_path / "m")["fingerprint"]


def test_fingerprint_follows_weights_but_not_the_readme(tmp_path):
    folder = tiny_model(tmp_path / "m")
    before = inspect.folder(folder)["fingerprint"]
    (folder / "README.md").write_text("hello", encoding="utf-8")
    assert inspect.folder(folder)["fingerprint"] == before
    data = bytearray((folder / "model.safetensors").read_bytes())
    data[-1] ^= 1
    (folder / "model.safetensors").write_bytes(data)
    assert inspect.folder(folder)["fingerprint"] != before


def problems(folder):
    return {p["code"]: p["severity"] for p in inspect.folder(folder)["problems"]}


def test_a_model_that_needs_its_own_code_is_refused(tmp_path):
    assert problems(tiny_model(tmp_path / "a", config={"auto_map": {"AutoModel": "modeling_evil.Evil"}}))["remote_code"] == "error"
    assert problems(tiny_model(tmp_path / "b", tokenizer={"auto_map": {"AutoTokenizer": ["tok.Evil", None]}}))["remote_code"] == "error"


def test_pickled_weights_are_refused(tmp_path):
    folder = tiny_model(tmp_path / "m")
    (folder / "model.safetensors").unlink()
    (folder / "pytorch_model.bin").write_bytes(b"\x80\x04.")
    assert problems(folder)["unsafe_weights"] == "error"


def test_missing_pieces_are_named(tmp_path):
    folder = tiny_model(tmp_path / "m", tokenizer={"chat_template": None}, config={"model_type": "mamba"})
    (folder / "tokenizer.json").unlink()
    assert problems(folder) == {"no_tokenizer": "error", "no_chat_template": "error", "unsupported_architecture": "error"}


def test_already_quantised_and_inconsistent_models_are_refused(tmp_path):
    assert problems(tiny_model(tmp_path / "q", config={"quantization_config": {"bits": 4}}))["already_quantized"] == "error"
    assert problems(tiny_model(tmp_path / "s", config={"vocab_size": 999}))["shape_mismatch"] == "error"


def test_a_folder_without_config_is_not_a_model(tmp_path):
    with pytest.raises(ForgeError) as caught:
        inspect.folder(tmp_path)
    assert caught.value.code == "not_a_model"


def test_lora_shapes_match_the_real_dimensions_of_qwen():
    qwen = architecture.parse(catalog.get("qwen2.5-0.5b-instruct")["config"])
    shapes = architecture.lora_shapes(qwen, "attention")
    assert shapes == {"q_proj": (896, 896), "k_proj": (896, 128), "v_proj": (896, 128), "o_proj": (896, 896)}
    assert architecture.lora_parameters(qwen, "attention", 8) == 24 * 8 * (2 * 1792 + 2 * 1024)


def test_formula_for_total_parameters_matches_the_published_count():
    for entry in catalog.entries():
        assert architecture.total_parameters(architecture.parse(entry["config"])) == entry["parameters"], entry["slug"]


def test_catalog_entries_are_pinned_licensed_and_safe():
    for entry in catalog.entries():
        assert len(entry["revision"]) == 40
        assert entry["license"] == "apache-2.0"
        names = {f["path"] for f in entry["files"]}
        assert {"config.json", "tokenizer.json", "model.safetensors"} <= names
        assert all(fsio.check_name(n) and not n.endswith((".bin", ".py", ".pt")) for n in names)
        assert all(("sha256" in f) != ("git_sha1" in f) for f in entry["files"])
        assert entry["download_bytes"] == sum(f["size"] for f in entry["files"])


def test_published_checksums_are_verified_in_both_forms(tmp_path):
    (tmp_path / "f").write_bytes(b"hello\n")
    assert catalog.matches(tmp_path / "f", {"size": 6, "git_sha1": "ce013625030ba8dba906f756967f9e9ca394464a"})
    assert catalog.matches(tmp_path / "f", {"size": 6, "sha256": "5891b5b522d5df086d0ff0b110fbd9d21bb4fc7163af34d08286a2e846f6be03"})
    assert not catalog.matches(tmp_path / "f", {"size": 6, "sha256": "0" * 64})
    assert not catalog.matches(tmp_path / "f", {"size": 7, "git_sha1": "ce013625030ba8dba906f756967f9e9ca394464a"})
