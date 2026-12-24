import json

import pytest

from local_ai_forge import fsio
from local_ai_forge.errors import ForgeError
from local_ai_forge.workspace import Workspace

TOPICS = ["kettle", "bicycle", "harbour", "violin", "orchard", "glacier", "lantern", "compass", "quarry", "theatre"]


def source(n=60):
    lines = [
        {
            "question": f"What makes the {TOPICS[i % 10]} special in story {i} about {TOPICS[(i * 3 + 1) % 10]}?",
            "answer": f"The {TOPICS[i % 10]} glows.",
            "family": TOPICS[i % 10],
        }
        for i in range(n)
    ]
    return "\n".join(json.dumps(x) for x in lines).encode()


@pytest.fixture
def space(tmp_path):
    return Workspace(tmp_path / "home")


def prepared(space):
    made = space.studio.import_file("Stories", "stories.jsonl", source())
    space.studio.decide(made["id"], {"details": {"source": "written for the test", "license": "CC0-1.0"}})
    return made["id"]


def test_import_proposes_a_mapping_and_stays_a_draft(space):
    made = space.studio.import_file("Stories", "stories.jsonl", source())
    assert made["status"] == "draft"
    assert made["info"]["decisions"]["mapping"]["prompt"] == "question"
    assert made["info"]["report"]["blocking"] == ["missing_source", "missing_license"]


def test_seal_refuses_while_something_blocks(space):
    made = space.studio.import_file("Stories", "stories.jsonl", source())
    with pytest.raises(ForgeError) as caught:
        space.studio.seal(made["id"])
    assert caught.value.code == "dataset_not_ready"
    assert caught.value.details["blocking"] == ["missing_source", "missing_license"]


def test_sealed_dataset_is_fingerprinted_verified_and_immutable(space):
    identifier = prepared(space)
    sealed = space.studio.seal(identifier)
    assert sealed["status"] == "sealed"
    assert len(sealed["fingerprint"]) == 64
    assert space.studio.verify(identifier) == []
    with pytest.raises(ForgeError) as caught:
        space.studio.decide(identifier, {"redact": True})
    assert caught.value.code == "dataset_sealed"
    folder = space.path("datasets", identifier)
    assert not (folder / "rows.jsonl").exists()  # raw rows may hold what the user chose to drop


def test_same_content_gives_the_same_fingerprint_whatever_the_name(space):
    first = space.studio.seal(prepared(space))
    second = space.studio.seal(prepared(space))
    assert first["id"] != second["id"]
    assert first["fingerprint"] == second["fingerprint"]


def test_a_modified_file_is_detected_and_refused_for_training(space):
    identifier = prepared(space)
    space.studio.seal(identifier)
    target = space.path("datasets", identifier) / "records.jsonl"
    target.write_text(target.read_text(encoding="utf-8").replace("glows", "glowz", 1), encoding="utf-8", newline="\n")
    assert [p["path"] for p in space.studio.verify(identifier)] == ["records.jsonl"]
    with pytest.raises(ForgeError) as caught:
        space.studio.load(identifier, "train")
    assert caught.value.code == "dataset_changed"


def test_load_returns_only_the_requested_split(space):
    identifier = prepared(space)
    space.studio.seal(identifier)
    parts = {name: {r["id"] for r in space.studio.load(identifier, name)} for name in ("train", "validation", "test")}
    assert sum(len(p) for p in parts.values()) == 60
    assert not parts["train"] & parts["test"]


def test_preview_is_paged_and_can_be_filtered_by_split(space):
    identifier = prepared(space)
    page = space.studio.preview(identifier, offset=0, limit=5, split="test")
    assert page["total"] == 12
    assert len(page["records"]) == 5
    assert all(r["split"] == "test" for r in page["records"])


def test_decisions_are_validated(space):
    made = space.studio.import_file("Stories", "stories.jsonl", source())
    for bad in ({"unknown": 1}, {"split": {"train": 0.5, "test": 0.2, "seed": 1}}, {"mapping": {"prompt": "nope"}}, {"drop": ["everything"]}):
        with pytest.raises(ForgeError):
            space.studio.decide(made["id"], bad)


def test_workspace_folders_are_created_and_a_foreign_folder_is_refused(tmp_path):
    Workspace(tmp_path / "home")
    assert fsio.read_json(tmp_path / "home" / "workspace.json")["format"] == 1
    foreign = tmp_path / "foreign"
    foreign.mkdir()
    (foreign / "thesis.docx").write_text("precious", encoding="utf-8")
    with pytest.raises(ForgeError) as caught:
        Workspace(foreign)
    assert caught.value.code == "not_a_workspace"
    assert [p.name for p in foreign.iterdir()] == ["thesis.docx"]
