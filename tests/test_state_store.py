import sqlite3
import threading

import pytest

from local_ai_forge.errors import ForgeError
from local_ai_forge.jobs import state
from local_ai_forge.store import Store


@pytest.fixture
def store(tmp_path):
    return Store(tmp_path / "forge.db")


def test_the_seven_states_and_their_only_legal_moves():
    assert set(state.STATES) == {"queued", "running", "cancel_requested", "cancelled", "succeeded", "failed", "interrupted"}
    assert state.TERMINAL == {"cancelled", "succeeded", "failed", "interrupted"}
    for terminal in state.TERMINAL:
        assert state.MOVES[terminal] == frozenset()
    assert not state.can_move("queued", "succeeded")
    assert not state.can_move("running", "queued")
    assert state.can_move("running", "cancel_requested")
    assert state.can_move("cancel_requested", "succeeded")  # it finished before the request was seen


def test_job_transitions_are_recorded_with_their_reason(store):
    job = store.create_job("train", None, {"x": 1})
    store.move_job(job["id"], "running", "worker started")
    done = store.move_job(job["id"], "succeeded", "result verified", result={"loss": 0.5})
    assert done["state"] == "succeeded"
    assert done["result"] == {"loss": 0.5}
    assert done["finished_at"]
    assert [(m["from"], m["to"], m["reason"]) for m in store.job_moves(job["id"])] == [
        (None, "queued", "created"),
        ("queued", "running", "worker started"),
        ("running", "succeeded", "result verified"),
    ]


def test_illegal_move_is_refused_and_state_is_unchanged(store):
    job = store.create_job("train", None, {})
    with pytest.raises(ForgeError) as caught:
        store.move_job(job["id"], "succeeded", "wishful thinking")
    assert caught.value.code == "illegal_transition"
    assert store.get_job(job["id"])["state"] == "queued"


def test_only_one_of_two_racing_transitions_wins(store):
    job = store.create_job("train", None, {})
    store.move_job(job["id"], "running", "start")
    outcomes = []

    def finish(target):
        try:
            store.move_job(job["id"], target, "race", expected="running")
            outcomes.append(target)
        except ForgeError as error:
            outcomes.append(error.code)

    threads = [threading.Thread(target=finish, args=(t,)) for t in ("failed", "interrupted")]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert sorted(outcomes, key=lambda x: x == "illegal_transition")[1] == "illegal_transition"
    assert len(store.job_moves(job["id"])) == 3


def test_state_survives_reopening_the_database(tmp_path):
    first = Store(tmp_path / "forge.db")
    project = first.create_project("Bench", "Learn", "text")
    job = first.create_job("train", project["id"], {"seed": 7})
    first.move_job(job["id"], "running", "start")
    again = Store(tmp_path / "forge.db")
    assert (again.get_job(job["id"])["state"], again.get_job(job["id"])["spec"]) == ("running", {"seed": 7})
    assert again.get_project(project["id"])["name"] == "Bench"


def test_project_updates_detect_a_concurrent_edit(store):
    project = store.create_project("Bench", "", "text")
    store.update_project(project["id"], {"goal": "first"}, revision=project["revision"])
    with pytest.raises(ForgeError) as caught:
        store.update_project(project["id"], {"goal": "second"}, revision=project["revision"])
    assert caught.value.code == "edit_conflict"
    assert store.get_project(project["id"])["goal"] == "first"


def test_duplicate_project_copies_settings_but_not_experiments(store):
    project = store.create_project("Bench", "Learn", "diagnostic")
    store.update_project(project["id"], {"config": {"recipe": {"rank": 8}}})
    store.create_job("train", project["id"], {})
    copy = store.duplicate_project(project["id"])
    assert copy["id"] != project["id"]
    assert copy["name"] == "Bench (copy)"
    assert copy["config"] == {"recipe": {"rank": 8}}
    assert store.list_jobs(project_id=copy["id"]) == []


def test_unknown_ids_give_a_clean_not_found(store):
    with pytest.raises(ForgeError) as caught:
        store.get_job("job-20261224-abcdefghjk")
    assert (caught.value.code, caught.value.status) == ("not_found", 404)


def test_a_database_from_a_newer_version_is_not_touched(tmp_path):
    Store(tmp_path / "forge.db")
    with sqlite3.connect(tmp_path / "forge.db") as raw:
        raw.execute("PRAGMA user_version = 999")
    with pytest.raises(ForgeError) as caught:
        Store(tmp_path / "forge.db")
    assert caught.value.code == "newer_workspace"


def test_two_processes_can_create_the_workspace_at_the_same_time(tmp_path):
    errors = []

    def start():
        try:
            Store(tmp_path / "forge.db").create_project("p", "", "text")
        except Exception as error:
            errors.append(error)

    threads = [threading.Thread(target=start) for _ in range(8)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert errors == []
    assert len(Store(tmp_path / "forge.db").list_projects()) == 8
