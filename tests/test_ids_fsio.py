import json
import os
import subprocess
import sys

import pytest

from local_ai_forge import fsio, ids
from local_ai_forge.errors import ForgeError


def test_new_ids_are_unique_sortable_and_valid():
    made = [ids.new_id("run") for _ in range(200)]
    assert len(set(made)) == 200
    assert all(ids.check_id(i, "run") == i for i in made)


@pytest.mark.parametrize("bad", ["", "run-1", "../run", "run-20261224-abcdefghj/", "RUN-20261224-abcdefghjk", "run-20261224-abcdefghjk\n", None, 7])
def test_ids_that_could_escape_a_folder_are_refused(bad):
    with pytest.raises(ForgeError) as caught:
        ids.check_id(bad, "run")
    assert caught.value.code == "invalid_id"


def test_id_of_another_kind_is_refused():
    with pytest.raises(ForgeError):
        ids.check_id(ids.new_id("run"), "dataset")


def test_atomic_write_replaces_content_and_leaves_no_temporary_file(tmp_path):
    target = tmp_path / "state.json"
    fsio.write_json(target, {"n": 1})
    fsio.write_json(target, {"n": 2, "é": "ü"})
    assert json.loads(target.read_text(encoding="utf-8")) == {"n": 2, "é": "ü"}
    assert [p.name for p in tmp_path.iterdir()] == ["state.json"]


def test_atomic_write_keeps_the_old_file_when_serialisation_fails(tmp_path):
    target = tmp_path / "state.json"
    fsio.write_json(target, {"n": 1})
    with pytest.raises(ForgeError):
        fsio.write_json(target, {"loss": float("nan")})
    assert fsio.read_json(target) == {"n": 1}


def test_canonical_digest_ignores_key_order_but_not_values():
    assert fsio.digest({"a": 1, "b": [1, 2]}) == fsio.digest({"b": [1, 2], "a": 1})
    assert fsio.digest({"a": 1}) != fsio.digest({"a": 2})


@pytest.mark.parametrize("name", ["..", ".", "a/b", "a\\b", "C:", "con", "NUL.txt", "com1.json", "name.", " space", "", "x" * 200, "a\x00b", "a:b"])
def test_unsafe_file_names_are_refused(tmp_path, name):
    with pytest.raises(ForgeError) as caught:
        fsio.safe_child(tmp_path, name)
    assert caught.value.code == "unsafe_path"


def test_safe_child_accepts_plain_nested_names(tmp_path):
    assert fsio.safe_child(tmp_path, "runs", "run-1", "model.safetensors") == tmp_path / "runs" / "run-1" / "model.safetensors"


def make_dir_link(link, target):
    """Symlink where allowed, junction on Windows without the symlink privilege."""
    try:
        os.symlink(target, link, target_is_directory=True)
    except OSError:
        if sys.platform != "win32":
            raise
        subprocess.run(["cmd", "/c", "mklink", "/J", str(link), str(target)], check=True, capture_output=True)


def test_links_and_junctions_inside_the_workspace_are_refused(tmp_path):
    outside = tmp_path / "outside"
    outside.mkdir()
    root = tmp_path / "root"
    root.mkdir()
    make_dir_link(root / "door", outside)
    with pytest.raises(ForgeError) as caught:
        fsio.safe_child(root, "door", "file.json")
    assert caught.value.code == "unsafe_path"
    with pytest.raises(ForgeError):
        fsio.tree_manifest(root)


def test_tree_manifest_detects_changed_missing_and_extra_files(tmp_path):
    (tmp_path / "a.txt").write_text("alpha", encoding="utf-8")
    (tmp_path / "sub").mkdir()
    (tmp_path / "sub" / "b.txt").write_text("beta", encoding="utf-8")
    manifest = fsio.tree_manifest(tmp_path)
    assert [f["path"] for f in manifest] == ["a.txt", "sub/b.txt"]
    assert fsio.verify_tree(tmp_path, manifest) == []
    (tmp_path / "a.txt").write_text("alphA", encoding="utf-8")
    (tmp_path / "sub" / "b.txt").unlink()
    (tmp_path / "c.txt").write_text("new", encoding="utf-8")
    problems = {(p["path"], p["problem"]) for p in fsio.verify_tree(tmp_path, manifest)}
    assert problems == {("a.txt", "changed"), ("sub/b.txt", "missing"), ("c.txt", "unexpected")}
