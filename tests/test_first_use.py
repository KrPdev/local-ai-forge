"""Defects found by a developer who used the application for the first time. Each test is one of their steps."""

import hashlib
import json
import subprocess
import sys
import time
import zipfile
from pathlib import Path

import pytest

from local_ai_forge import cli
from local_ai_forge.app import Forge
from local_ai_forge.errors import ForgeError
from local_ai_forge.jobs import protocol, state

ROOT = Path(__file__).resolve().parents[1]


@pytest.fixture(scope="module")
def home(tmp_path_factory):
    return tmp_path_factory.mktemp("first") / "home"


@pytest.fixture(scope="module")
def demo(home):
    forge = Forge(home)
    try:
        return forge.demo()
    finally:
        forge.close()


@pytest.fixture
def run(home, capsys):
    def call(*args, code=0, at=home):
        found = cli.main(["--home", str(at), *map(str, args)])
        out = capsys.readouterr()
        assert found == code, out.out + out.err
        assert "Traceback" not in out.err
        return out.out if code == 0 else out.out + out.err

    return call


def agreed(forge, kind, identifier):
    """Read what would go, then agree to exactly that."""
    with pytest.raises(ForgeError) as asked:
        forge.delete(kind, identifier)
    return asked.value.details["accept"]


# --- a job whose session and worker both died ---------------------------------------------------------


def orphan(home, demo, **moves):
    """A training that is `running` in the database, with a lock file that nobody holds any more."""
    forge = Forge(home)
    old = forge.store.get_job(demo["training_id"])
    job = forge.jobs.submit("train", demo["project_id"], old["spec"])
    forge.store.move_job(job["id"], state.RUNNING, "worker started")
    (forge.jobs.folder(job["id"]) / protocol.LOCK).touch()
    (forge.jobs.folder(job["id"]) / protocol.HEARTBEAT).write_text("{}", encoding="utf-8")  # it was at work
    forge.close()
    return job["id"]


@pytest.mark.parametrize("command", [["jobs"], ["status"], ["project", "show", "{project}"]])
def test_any_command_settles_a_dead_job_first(run, home, demo, command):
    job = orphan(home, demo)
    run(*[c.format(project=demo["project_id"]) for c in command])
    found = Forge(home).store.get_job(job)
    assert (found["state"], found["error"]["code"]) == (state.INTERRUPTED, "worker_vanished")


def test_a_dead_job_cannot_be_cancelled_and_says_so(run, home, demo):
    assert "already interrupted" in run("cancel", orphan(home, demo), code=1)


def test_settling_leaves_living_and_waiting_jobs_alone(home, demo):
    forge = Forge(home)
    spec = forge.store.get_job(demo["training_id"])["spec"]
    waiting, living = (forge.jobs.submit("train", demo["project_id"], spec)["id"] for _ in range(2))
    forge.store.move_job(living, state.RUNNING, "worker started")
    lock = protocol.FileLock(forge.jobs.folder(living) / protocol.LOCK)
    assert lock.acquire()
    try:
        forge.jobs.settle()
        assert forge.store.get_job(living)["state"] == state.RUNNING
        assert forge.store.get_job(waiting)["state"] == state.QUEUED  # another command may be about to start it
    finally:
        lock.release()
        forge.jobs.settle()
        forge.cancel(waiting)
        forge.close()


def test_the_interface_can_open_while_a_command_settles(home, demo):
    first, second = Forge(home), Forge(home)
    assert first.jobs._lock.acquire()
    import threading

    threading.Timer(0.3, first.jobs._lock.release).start()
    try:
        second.jobs.start()
    finally:
        second.close()


# --- an export rewritten by its sender ------------------------------------------------------------------


def rewritten(home, demo, target, change):
    source = home / "exports" / demo["export_id"]
    files = {p.name: p.read_bytes() for p in source.iterdir()}
    manifest, evaluation = json.loads(files["manifest.json"]), json.loads(files["evaluation.json"])
    change(manifest, evaluation)
    files["evaluation.json"] = json.dumps(evaluation).encode()
    for entry in manifest["files"]:
        entry.update(size=len(files[entry["path"]]), sha256=hashlib.sha256(files[entry["path"]]).hexdigest())
    files["manifest.json"] = json.dumps(manifest).encode()
    with zipfile.ZipFile(target, "w") as archive:
        for name, data in files.items():
            archive.writestr(name, data)
    return target


def test_scores_that_contradict_the_manifest_are_refused(run, home, demo, tmp_path):
    def change(_manifest, evaluation):
        evaluation["verdict"] = "improved"

    assert "evaluation" in run("import", rewritten(home, demo, tmp_path / "a.zip", change), code=1)


def test_a_simulation_cannot_be_relabelled(run, home, demo, tmp_path):
    def change(manifest, evaluation):
        manifest["evidence"] = evaluation["evidence"] = "real"

    assert "invalid_bundle" in run("import", rewritten(home, demo, tmp_path / "b.zip", change), code=1)


def test_an_import_never_vouches_for_the_scores_of_its_sender(run, home, demo, tmp_path):
    def change(manifest, evaluation):
        manifest["evaluation"]["verdict"] = evaluation["verdict"] = "improved"

    text = run("import", rewritten(home, demo, tmp_path / "c.zip", change))
    assert "were not measured here" in text and "identical" in text


# --- mistakes of the command line --------------------------------------------------------------------------


@pytest.mark.parametrize(
    "command",
    [
        ["model", "add"],
        ["model", "download"],
        ["dataset", "show"],
        ["dataset", "seal"],
        ["dataset", "import"],
        ["dataset", "verify"],
        ["dataset", "change"],
        ["dataset", "delete"],
        ["project", "show"],
        ["project", "new"],
        ["project", "set"],
    ],
)
def test_a_missing_target_is_explained(run, demo, command):
    assert "argument_needed" in run(*command, code=1)


def test_other_ordinary_mistakes(run, demo, tmp_path):
    data = tmp_path / "f.csv"
    data.write_text("question,answer\na,b\nc,d\n", encoding="utf-8")
    assert "ROLE=COLUMN" in run("dataset", "import", data, "--column", "question", code=1)
    assert "invalid_port" in run("serve", "--no-browser", "--port", "99999", code=1)
    assert "not_a_workspace" in run("status", code=1, at=data)
    before = run("--json", "jobs")
    assert "missing" in run("export", demo["project_id"], "--output", tmp_path / "no" / "a.zip", code=1)
    assert "file_exists" in run("export", demo["project_id"], "--output", data, code=1)
    assert run("--json", "jobs") == before  # refused before the work, not after


def test_a_criterion_before_its_dataset_is_explained(run, demo):
    made = json.loads(run("--json", "project", "new", "Empty"))
    assert "dataset and a model" in run("project", "set", made["id"], "minimum_gain=0.05", code=1)


def test_a_failed_import_keeps_nothing(run, home, demo, tmp_path):
    data = tmp_path / "private.csv"
    data.write_text("question,answer\na,b\nc,d\n", encoding="utf-8")
    before = sorted(p.name for p in (home / "datasets").iterdir())
    run("dataset", "import", data, "--column", "prompt=nowhere", code=1)
    assert sorted(p.name for p in (home / "datasets").iterdir()) == before


# --- defective data, from the terminal only ------------------------------------------------------------------


@pytest.fixture
def messy(tmp_path):
    topics = ["kettle", "bicycle", "harbour", "violin", "orchard", "glacier", "lantern", "compass", "quarry", "theatre"]
    rows = [f"What makes the {topics[i % 10]} special in story {i} about {topics[(i * 3 + 1) % 10]}?,It glows {i}.,{topics[i % 10]}" for i in range(60)]
    rows += [rows[0], rows[1].replace("It glows 1.", "It sleeps."), "Write to jane.roe@acme-widgets.fr now?,Yes.,mail", ",No question.,none"]
    path = tmp_path / "messy.csv"
    path.write_text("question,answer,family\n" + "\n".join(rows), encoding="utf-8")
    return path


def test_defects_are_shown_with_their_row_and_their_remedy(run, demo, messy):
    text = run("dataset", "import", messy)
    for word in ("--drop invalid", "--drop duplicates", "--drop conflicts", "--drop sensitive", "--redact", "--source", "--license", "row 6"):
        assert word in text, word
    assert "jane.roe@acme-widgets.fr" not in text  # shown masked


def test_a_draft_is_settled_and_sealed_without_the_interface(run, demo, messy):
    made = json.loads(run("--json", "dataset", "import", messy, "--name", "Messy"))
    assert "--drop duplicates" in run("dataset", "seal", made["id"], code=1)
    run("dataset", "change", made["id"], "--drop", "invalid", "--drop", "duplicates", "--drop", "conflicts", "--redact")
    text = run("dataset", "change", made["id"], "--source", "test", "--license", "CC0-1.0", "--shares", "60/20/20")
    assert "To settle" not in text
    run("dataset", "seal", made["id"])
    assert "Intact" in run("dataset", "verify", made["id"])


def test_a_damaged_dataset_fails_the_command(run, home, demo, messy):
    made = json.loads(
        run(
            "--json",
            "dataset",
            "import",
            messy,
            "--source",
            "t",
            "--license",
            "t",
            "--redact",
            *("--drop", "invalid", "--drop", "duplicates", "--drop", "conflicts"),
        )
    )
    run("dataset", "seal", made["id"])
    with open(home / "datasets" / made["id"] / "records.jsonl", "ab") as file:
        file.write(b"\n")
    assert "records.jsonl" in run("dataset", "verify", made["id"], code=1)


# --- deleting -----------------------------------------------------------------------------------------------------


def test_everything_can_be_deleted_after_a_clear_yes(home, demo, run, tmp_path):
    other = tmp_path / "other"
    forge = Forge(other)
    try:
        made = forge.demo()
        training = forge.jobs.folder(made["training_id"])
        with pytest.raises(ForgeError) as refused:
            forge.delete("dataset", made["dataset_id"])
        assert refused.value.code == "still_used" and "Forge Diagnostic (simulation)" in refused.value.message
        with pytest.raises(ForgeError) as refused:
            forge.delete("project", made["project_id"])
        assert refused.value.code == "confirm_delete" and training.is_dir()

        forge.delete("project", made["project_id"], accept=refused.value.details["accept"])
        assert not training.exists() and not forge.store.list_jobs() and not forge.store.list_projects()
        assert forge.export_info(made["export_id"])["status"] == "verified"  # an export lives on its own
        for kind in ("export", "dataset", "model"):
            forge.delete(kind, made[f"{kind}_id"], accept=agreed(forge, kind, made[f"{kind}_id"]))
        assert not forge.exports() and not forge.datasets() and not forge.models.listing()
        left = [p for name in ("datasets", "models", "jobs", "exports", "cache") for p in (other / name).rglob("*")]
        assert left == []
    finally:
        forge.close()


def test_deleting_a_project_does_not_reset_the_count_of_the_test_set(tmp_path):
    forge = Forge(tmp_path / "count")
    try:
        first = forge.demo()
        fingerprint = forge.store.get_dataset(first["dataset_id"])["fingerprint"]
        assert forge._uses(fingerprint) == 1
        forge.delete("project", first["project_id"], accept=agreed(forge, "project", first["project_id"]))
        assert forge._uses(fingerprint) == 1
    finally:
        forge.close()


def test_a_project_at_work_cannot_be_deleted(home, demo):
    forge = Forge(home)
    copy = forge.duplicate(demo["project_id"])["id"]
    job = forge.jobs.submit("train", copy, forge.store.get_job(demo["training_id"])["spec"])["id"]
    try:
        with pytest.raises(ForgeError) as refused:
            forge.delete("project", copy, accept=copy)
        assert refused.value.code == "job_active"
        forge.cancel(job)
        forge.delete("project", copy, accept=agreed(forge, "project", copy))
    finally:
        forge.close()


def test_a_training_started_during_the_deletion_wins(home, demo, monkeypatch):
    forge = Forge(home)
    copy = forge.duplicate(demo["project_id"])["id"]
    spec, real, accept = forge.store.get_job(demo["training_id"])["spec"], forge.store.forget, agreed(forge, "project", copy)
    monkeypatch.setattr(forge.store, "forget", lambda *a: (forge.jobs.submit("train", copy, spec), real(*a)))
    try:
        with pytest.raises(ForgeError) as refused:
            forge.delete("project", copy, accept=accept)
        assert refused.value.code == "job_active" and forge.project(copy)["name"]
    finally:
        for job in forge.store.list_jobs(project_id=copy):
            forge.cancel(job["id"])
        forge.close()


def test_a_model_added_from_a_folder_is_forgotten_never_erased(tmp_path):
    from helpers import tiny_model

    folder = tiny_model(tmp_path / "mine")
    forge = Forge(tmp_path / "home")
    try:
        made = forge.models.add_local(str(folder))
        forge.delete("model", made["id"], accept=agreed(forge, "model", made["id"]))
        assert (folder / "model.safetensors").is_file() and not forge.models.listing()
    finally:
        forge.close()


# --- repairs ------------------------------------------------------------------------------------------------------------


def test_a_damaged_toy_model_is_made_again(tmp_path):
    forge = Forge(tmp_path / "home")
    try:
        first = forge.models.simulation()
        weights = Path(first["path"]) / "model.safetensors"
        data = bytearray(weights.read_bytes())
        data[-1] ^= 1
        weights.write_bytes(data)
        again = forge.models.simulation()
        forge.models.intact(again)
        assert again["id"] == first["id"]
    finally:
        forge.close()


@pytest.mark.skipif(sys.platform != "win32", reason="a Windows launcher")
def test_the_launcher_returns_the_exit_code():
    for arguments, code in ((["nonsense"], 2), (["--version"], 0)):
        done = subprocess.run(["cmd", "/c", str(ROOT / "start.cmd"), *arguments], capture_output=True, stdin=subprocess.DEVNULL, timeout=30, check=False)
        assert done.returncode == code
    done = subprocess.run(
        ["powershell", "-NoProfile", "-Command", f"& '{ROOT / 'start.cmd'}' nonsense; exit $LASTEXITCODE"],
        capture_output=True,
        stdin=subprocess.DEVNULL,
        timeout=40,
        check=False,
    )
    assert done.returncode == 2


def test_time_is_not_wasted_on_settling(home, demo):
    forge = Forge(home)
    start = time.monotonic()
    forge.jobs.settle()
    forge.close()
    assert time.monotonic() - start < 2


# --- after a second independent review of the code above ---------------------------------------------------------


def test_a_yes_covers_only_what_was_shown(home, demo):
    forge = Forge(home)
    copy = forge.duplicate(demo["project_id"])["id"]
    try:
        accept = agreed(forge, "project", copy)
        job = forge.jobs.submit("train", copy, forge.store.get_job(demo["training_id"])["spec"])["id"]
        forge.cancel(job)
        with pytest.raises(ForgeError) as refused:
            forge.delete("project", copy, accept=accept)
        assert refused.value.code == "confirm_delete" and refused.value.details["jobs"] == 1
        forge.delete("project", copy, accept=refused.value.details["accept"])
    finally:
        forge.close()


@pytest.mark.parametrize("committed", [False, True])
def test_a_deletion_cut_in_the_middle_is_finished_or_undone(tmp_path, monkeypatch, committed):
    from local_ai_forge.workspace import Workspace

    forge = Forge(tmp_path / "home")
    dataset = forge.add_diagnostic()["id"]
    accept, real = agreed(forge, "dataset", dataset), forge.store.forget

    class PowerCut(BaseException):
        pass

    def cut(*arguments):
        if committed:
            real(*arguments)
        raise PowerCut

    monkeypatch.setattr(forge.store, "forget", cut)
    monkeypatch.setattr(Workspace, "_put_back", lambda self, moved: None)  # the program is gone: nothing is undone now
    with pytest.raises(PowerCut):
        forge.delete("dataset", dataset, accept=accept)
    forge.close()
    monkeypatch.undo()
    again = Forge(tmp_path / "home")
    try:
        assert not list((again.space.home / "cache").iterdir())
        if committed:
            assert not again.datasets() and not list((again.space.home / "datasets").iterdir())
        else:
            assert again.space.studio.verify(dataset) == []
    finally:
        again.close()


def test_another_program_never_empties_the_trash_of_a_deletion_in_progress(tmp_path, monkeypatch):
    forge = Forge(tmp_path / "home")
    dataset = forge.add_diagnostic()["id"]
    accept = agreed(forge, "dataset", dataset)

    def fail(*_):
        Forge(tmp_path / "home").close()  # a second window opens right now
        raise ForgeError("job_active", "no")

    monkeypatch.setattr(forge.store, "forget", fail)
    try:
        with pytest.raises(ForgeError):
            forge.delete("dataset", dataset, accept=accept)
        assert forge.space.studio.verify(dataset) == []
    finally:
        forge.close()


def test_a_project_cannot_choose_what_was_just_deleted(tmp_path, monkeypatch):
    forge = Forge(tmp_path / "home")
    try:
        dataset, project = forge.add_diagnostic()["id"], forge.create_project("P")["id"]
        accept, real = agreed(forge, "dataset", dataset), forge.store.forget
        monkeypatch.setattr(forge.store, "forget", lambda *a: (forge.configure(project, {"dataset_id": dataset}), real(*a)))
        with pytest.raises(ForgeError) as refused:
            forge.delete("dataset", dataset, accept=accept)
        assert refused.value.code == "still_used" and forge.space.studio.verify(dataset) == []
        with pytest.raises(ForgeError) as missing:
            forge.store.update_project(project, {"config": {"dataset_id": "dataset-20261224-aaaaaaaaaa"}})
        assert missing.value.code == "not_found"
    finally:
        forge.close()


def test_a_file_of_the_user_next_to_the_toy_model_survives_its_repair(tmp_path):
    forge = Forge(tmp_path / "home")
    try:
        folder = Path(forge.models.simulation()["path"])
        (folder / "notes.txt").write_text("mine", encoding="utf-8")
        (folder / "config.json").write_text("{}", encoding="utf-8")
        forge.models.simulation()
        assert (folder / "notes.txt").read_text(encoding="utf-8") == "mine" and "forge-simulation" in (folder / "config.json").read_text(encoding="utf-8")
    finally:
        forge.close()


def test_an_export_that_was_verified_once_survives_its_project(tmp_path):
    forge = Forge(tmp_path / "home")
    try:
        made = forge.demo()
        record = forge._exports._record(made["export_id"])
        failed = forge.jobs.submit("verify", made["project_id"], {"export_id": made["export_id"]})["id"]
        forge.cancel(failed)
        forge._exports._save({**record, "status": "checking", "job_id": failed})
        forge.delete("project", made["project_id"], accept=agreed(forge, "project", made["project_id"]))
        assert [e["status"] for e in forge.exports()] == ["unverified"]
        assert forge.jobs.wait(forge.verify_export(made["export_id"])["job_id"], 30)["state"] == "succeeded"
    finally:
        forge.close()


def test_a_worker_that_is_just_starting_is_not_declared_dead(home, demo):
    forge = Forge(home)
    job = forge.jobs.submit("train", demo["project_id"], forge.store.get_job(demo["training_id"])["spec"])["id"]
    forge.store.move_job(job, state.RUNNING, "worker started")
    (forge.jobs.folder(job) / protocol.LOCK).touch()  # created, not locked yet, no heartbeat yet
    try:
        forge.jobs.settle()
        assert forge.store.get_job(job)["state"] == state.RUNNING
        forge.jobs.late = 0
        forge.jobs.settle()
        assert forge.store.get_job(job)["state"] == state.INTERRUPTED
    finally:
        forge.close()


def test_changes_of_a_draft_are_all_or_nothing(run, demo, messy):
    made = json.loads(run("--json", "dataset", "import", messy, "--name", "Before"))
    run("dataset", "change", made["id"], "--name", "After", "--shares", "10/20", code=1)
    assert json.loads(run("--json", "dataset", "show", made["id"]))["name"] == "Before"


def test_a_conversation_column_can_be_named(run, demo, tmp_path):
    path = tmp_path / "chat.jsonl"
    rows = [{"chat": [{"role": "user", "content": f"Question number {i}?"}, {"role": "assistant", "content": f"Answer {i}"}]} for i in range(30)]
    path.write_text("\n".join(map(json.dumps, rows)), encoding="utf-8")
    assert json.loads(run("--json", "dataset", "import", path, "--column", "messages=chat"))["records"] == 30
