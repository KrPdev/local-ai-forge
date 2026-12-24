"""The whole path through the application layer, with the offline simulation."""

import json
import shutil
import zipfile

import pytest

from local_ai_forge import fsio
from local_ai_forge.app import Forge
from local_ai_forge.errors import ForgeError
from local_ai_forge.jobs import checkpoints


@pytest.fixture(scope="module")
def forge(tmp_path_factory):
    made = Forge(tmp_path_factory.mktemp("app") / "home")
    yield made
    made.close()


@pytest.fixture(scope="module")
def demo(forge):
    """One complete run, made once: project, corpus, toy model, training, evaluation, export."""
    return forge.demo()


def stage(forge, project, key):
    return next(s for s in forge.project(project)["stages"] if s["key"] == key)


# --- a new workspace ---------------------------------------------------------------------------


def test_an_empty_project_says_what_to_do_next(forge):
    project = forge.create_project("Empty", goal="try")
    states = {s["key"]: s["state"] for s in project["stages"]}
    assert states == {"project": "done", "dataset": "todo", "model": "todo", "preflight": "todo", "training": "todo", "evaluation": "todo", "export": "todo"}
    assert project["next"] == "dataset"
    with pytest.raises(ForgeError) as caught:
        forge.train(project["id"])
    assert caught.value.code == "preflight_blocked"
    assert {c["code"] for c in caught.value.details["checks"] if c["level"] == "error"} >= {"dataset", "model"}


def test_settings_are_checked_before_they_are_saved(forge):
    project = forge.create_project("Settings")
    for change in ({"recipe": {"rank": 0}}, {"contract": {"minimum_gain": 3}}, {"dataset_id": "../x"}, {"surprise": 1}, {"device": "tpu"}):
        with pytest.raises(ForgeError):
            forge.configure(project["id"], change)
    assert forge.project(project["id"])["revision"] == 1


# --- the demonstration ---------------------------------------------------------------------------


def test_demo_completes_every_stage(forge, demo):
    project = forge.project(demo["project_id"])
    assert {s["key"]: s["state"] for s in project["stages"]} == dict.fromkeys(
        ("project", "dataset", "model", "preflight", "training", "evaluation", "export"), "done"
    )
    assert project["evidence"] == "simulation" and project["next"] is None
    assert all(s["seal"] for s in project["stages"])


def test_jobs_only_see_what_they_need(forge, demo):
    held = {c["id"] for c in forge.space.studio.load(demo["dataset_id"], "test")}
    training = forge.jobs.folder(demo["training_id"])
    seen = "".join(p.read_text(encoding="utf-8") for p in training.rglob("*") if p.suffix in (".json", ".jsonl", ".log"))
    assert not any(i in seen for i in held)
    evaluation = forge.jobs.folder(demo["evaluation_id"]) / "input"
    assert [p.name for p in evaluation.iterdir()] == ["cases.jsonl"]
    assert {k for c in fsio.read_jsonl(evaluation / "cases.jsonl") for k in c} == {"id", "split", "prompt"}


def test_report_uses_the_criteria_that_were_fixed_before_training(forge, demo):
    report = forge.report(demo["evaluation_id"])
    training = forge.job(demo["training_id"])
    assert report["contract_sha256"] == training["spec"]["contract_sha256"]
    assert report["evidence"] == "simulation"
    assert report["reload"]["identical"] == report["reload"]["of"] > 0
    assert set(report["summary"]["contenders"]) == {"base", "adapter", "rules", "nearest"}
    assert report["test_set_uses"] == 1


def test_changing_the_recipe_makes_results_stale(forge, demo):
    copy = forge.duplicate(demo["project_id"])
    assert stage(forge, copy["id"], "training")["state"] == "todo"  # experiments are not copied
    source = forge.project(demo["project_id"])["config"]["recipe"]
    forge.configure(demo["project_id"], {"recipe": {**source, "epochs": 9}})
    states = {s["key"]: s["state"] for s in forge.project(demo["project_id"])["stages"]}
    assert (states["preflight"], states["training"], states["evaluation"], states["export"]) == ("stale", "stale", "stale", "stale")
    forge.configure(demo["project_id"], {"recipe": source})
    assert stage(forge, demo["project_id"], "training")["state"] == "done"


def test_history_lists_every_experiment(forge, demo):
    kinds = [j["kind"] for j in forge.history(demo["project_id"])]
    assert kinds.count("train") == 1 and kinds.count("evaluate") == 1 and kinds.count("verify") == 1


# --- failures ---------------------------------------------------------------------------------------


def test_a_modified_adapter_is_never_evaluated(forge, demo):
    path = forge.jobs.folder(demo["training_id"]) / "adapter" / "adapter_model.safetensors"
    original = path.read_bytes()
    try:
        path.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
        for action in (lambda: forge.evaluate(demo["training_id"]), lambda: forge.export(demo["training_id"])):
            with pytest.raises(ForgeError) as caught:
                action()
            assert caught.value.code == "output_corrupt"
    finally:
        path.write_bytes(original)


def test_a_modified_base_model_stops_everything(forge, demo):
    model = forge.store.get_model(demo["model_id"])
    path = forge.space.home / "models" / "simulation-base" / "model.safetensors"
    assert str(path) == model["path"] + ("\\" if "\\" in model["path"] else "/") + "model.safetensors"
    original = path.read_bytes()
    try:
        path.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
        with pytest.raises(ForgeError) as caught:
            forge.train(demo["project_id"])
        assert caught.value.code == "model_changed"
    finally:
        path.write_bytes(original)


def test_cancel_then_resume_gives_the_same_adapter(forge, demo):
    project = forge.duplicate(demo["project_id"], "Resume")["id"]
    forge.preflight(project)
    job = forge.train(project)["id"]
    while not any(e["type"] == "metric" and e["step"] >= 50 for e in forge.jobs.events(job)):
        forge.jobs.tick()
    forge.cancel(job)
    stopped = forge.jobs.wait(job, 60)
    assert stopped["state"] == "cancelled"
    assert stage(forge, project, "training")["state"] == "attention"
    resumed = forge.jobs.wait(forge.resume(job)["id"], 60)
    assert resumed["state"] == "succeeded" and resumed["parent_id"] == job
    assert resumed["result"]["resumed_from_step"] == stopped["result"]["stopped_at_step"]
    weights = [next(o["sha256"] for o in forge.job(i)["result"]["outputs"] if o["path"].endswith("safetensors")) for i in (demo["training_id"], resumed["id"])]
    assert weights[0] == weights[1]


def test_resume_explains_when_there_is_nothing_to_resume(forge, demo):
    with pytest.raises(ForgeError) as caught:
        forge.resume(demo["training_id"])
    assert caught.value.code == "nothing_to_resume"


def test_resume_skips_a_damaged_checkpoint(forge, demo, tmp_path):
    root = forge.jobs.folder(demo["training_id"]) / "checkpoints"
    names = [c["name"] for c in checkpoints.listing(root)]
    assert len(names) == 2
    (root / names[0] / "state.json").write_text("{}", encoding="utf-8")
    assert forge.checkpoints(demo["training_id"])[0]["valid"] is False
    assert checkpoints.latest_valid(root).name == names[1]


# --- exports --------------------------------------------------------------------------------------------


def test_export_is_verified_by_another_process_and_travels(forge, demo, tmp_path):
    export = forge.export_info(demo["export_id"])
    assert export["status"] == "verified" and export["manifest"]["verification"]["identical"] > 0
    archive = forge.export_file(demo["export_id"])
    with zipfile.ZipFile(archive) as content:
        text = "".join(content.read(n).decode("utf-8", "ignore") for n in content.namelist() if not n.endswith("safetensors"))
    home = str(forge.space.home)
    assert home not in text and home.replace("\\", "\\\\") not in text and home.replace("\\", "/") not in text
    assert '"examples": [' not in json.dumps(fsio.read_json(forge.space.path("exports", demo["export_id"], "evaluation.json")))[:1]

    elsewhere = Forge(tmp_path / "other")
    try:
        made = elsewhere.import_export(archive)
        done = elsewhere.jobs.wait(made["job_id"], 60)
        assert done["state"] == "succeeded", done["error"]
        again = elsewhere.export_info(made["id"])
        assert again["status"] == "verified" and again["origin"] == "imported"
        assert again["manifest"] == export["manifest"]
    finally:
        elsewhere.close()


def test_a_tampered_export_is_refused(forge, demo, tmp_path):
    data = bytearray(forge.export_file(demo["export_id"]).read_bytes())
    data[len(data) // 3] ^= 0xFF
    before = {e["id"] for e in forge.exports()}
    (tmp_path / "bad.zip").write_bytes(data)
    with pytest.raises(ForgeError):
        forge.import_export(tmp_path / "bad.zip")
    assert {e["id"] for e in forge.exports()} == before


def test_exports_folder_left_by_a_crash_is_not_listed_as_valid(forge, demo):
    source = forge.space.path("exports", demo["export_id"])
    half = forge.space.path("exports", "export-20261224-0000000000")
    shutil.copytree(source, half)
    (half / "manifest.json").unlink()
    assert "export-20261224-0000000000" not in {e["id"] for e in forge.exports()}


def test_one_workspace_one_supervisor(forge, demo):
    other = Forge(forge.space.home)
    with pytest.raises(ForgeError) as caught:
        other.jobs.tick()
    assert caught.value.code == "already_running"
    other.close()


def test_demo_is_reproducible(forge, demo, tmp_path):
    again = Forge(tmp_path / "again")
    try:
        second = again.demo()
        first = forge.report(demo["evaluation_id"])
        other = again.report(second["evaluation_id"])
        for key in ("verdict", "criteria", "main", "contract_sha256"):
            assert first[key] == other[key], key
        assert second["adapter_sha256"] == demo["adapter_sha256"]
    finally:
        again.close()


def test_uses_of_the_test_set_are_counted_when_the_export_is_made(forge, demo):
    """The number of attempts matters most for the adapter that is finally shared."""
    forge.finish(forge.evaluate(demo["training_id"])["id"])
    made = forge.export(demo["training_id"], "Counted")
    forge.finish(made["job_id"])
    uses = forge.export_info(made["id"])["manifest"]["evaluation"]["test_set_uses"]
    assert uses == sum(j["kind"] == "evaluate" and j["state"] == "succeeded" for j in forge.store.list_jobs()) >= 2
    assert f"before this export: {uses}" in (forge.space.path("exports", made["id"]) / "README.md").read_text(encoding="utf-8")


def test_ordinary_data_gets_criteria_that_fit_its_answers(forge, demo):
    topics = [f"topic{i}" for i in range(40)]
    long = [
        {"q": f"Explain {t} for a beginner in shop {i}?", "a": f"The {t} works because its parts move together when you turn the key slowly.", "g": t}
        for i, t in enumerate(topics)
    ]
    short = [{**r, "a": "yes" if i % 2 else "no"} for i, r in enumerate(long)]
    model = forge.store.get_model(demo["model_id"])
    for rows, primary in ((long, "overlap"), (short, "correct")):
        made = forge.space.studio.import_file("d", "d.jsonl", "\n".join(json.dumps(r) for r in rows).encode())
        mapping = {**made["info"]["decisions"]["mapping"], "prompt": "q", "completion": "a", "group": "g"}
        made = forge.space.studio.decide(made["id"], {"mapping": mapping, "grouping": "field", "details": {"source": "s", "license": "l"}})
        assert forge._default_contract(made, {**model, "kind": "catalog"})["primary"] == primary
