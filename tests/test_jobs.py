import json
import os
import subprocess
import time

import pytest

from local_ai_forge import fsio
from local_ai_forge.errors import ForgeError
from local_ai_forge.jobs import protocol
from local_ai_forge.jobs.supervisor import Supervisor
from local_ai_forge.workspace import Workspace

DEADLINE = 40


@pytest.fixture
def space(tmp_path):
    return Workspace(tmp_path / "home")


@pytest.fixture
def boss(space):
    supervisor = Supervisor(space, grace_seconds=2)
    yield supervisor
    supervisor.close()


def until(condition, supervisor=None, seconds=DEADLINE):
    end = time.monotonic() + seconds
    while time.monotonic() < end:
        if supervisor:
            supervisor.tick()
        if value := condition():
            return value
        time.sleep(0.03)
    raise AssertionError("condition not met in time")


def started(space, boss, **spec):
    """Launch a drill and wait until its worker reports its first step."""
    job = boss.submit("drill", None, {"steps": 400, "step_seconds": 0.05, **spec})
    until(lambda: any(e["type"] == "metric" for e in boss.events(job["id"])), boss)
    return job


def test_a_job_succeeds_only_with_a_verified_result(space, boss):
    job = boss.wait(boss.submit("drill", None, {"steps": 3})["id"], DEADLINE)
    assert job["state"] == "succeeded"
    assert job["result"]["outputs"][0]["path"] == "output/drill.txt"
    events = boss.events(job["id"])
    assert [e["seq"] for e in events] == list(range(1, len(events) + 1))
    assert [e["step"] for e in events if e["type"] == "metric"] == [1, 2, 3]
    assert boss.events(job["id"], after=events[-2]["seq"]) == events[-1:]


def test_an_explained_failure_keeps_its_code_and_hint(boss):
    job = boss.wait(boss.submit("drill", None, {"steps": 3, "fail_at": 2})["id"], DEADLINE)
    assert job["state"] == "failed"
    assert job["error"]["code"] == "drill_failure"
    assert job["error"]["hint"]


def test_a_crash_without_result_is_a_failure_with_its_exit_code(boss):
    job = boss.wait(boss.submit("drill", None, {"steps": 3, "crash_at": 2})["id"], DEADLINE)
    assert job["state"] == "failed"
    assert job["error"]["code"] == "worker_crashed"
    assert job["error"]["details"]["exit_code"] == 9


def test_a_result_whose_files_do_not_match_is_not_a_success(boss):
    job = boss.wait(boss.submit("drill", None, {"steps": 1, "lie": True})["id"], DEADLINE)
    assert (job["state"], job["error"]["code"]) == ("failed", "output_corrupt")


def test_a_result_written_for_another_job_is_rejected(space, boss):
    job = boss.wait(boss.submit("drill", None, {"steps": 1, "wrong_nonce": True})["id"], DEADLINE)
    assert (job["state"], job["error"]["code"]) == ("failed", "corrupt_result")


def test_cancelling_a_running_job_lets_the_worker_stop_cleanly(space, boss):
    job = started(space, boss)
    assert boss.cancel(job["id"])["state"] == "cancel_requested"
    done = boss.wait(job["id"], DEADLINE)
    assert done["state"] == "cancelled"
    assert done["result"]["stopped_at_step"] >= 1
    assert [m["to"] for m in space.store.job_moves(job["id"])] == ["queued", "running", "cancel_requested", "cancelled"]


def test_a_worker_that_ignores_the_request_is_stopped_by_force(space, boss):
    job = started(space, boss, ignore_cancel=True)
    boss.cancel(job["id"])
    done = boss.wait(job["id"], DEADLINE)
    assert done["state"] == "cancelled"
    assert "force" in space.store.job_moves(job["id"])[-1]["reason"]
    assert not protocol.is_held(space.path("jobs", job["id"]) / protocol.LOCK)


def test_a_queued_job_is_cancelled_without_ever_starting(space, boss):
    job = boss.submit("drill", None, {"steps": 1})
    assert boss.cancel(job["id"])["state"] == "cancelled"
    boss.tick()
    assert not (space.path("jobs", job["id"]) / protocol.LOG).exists()


def test_a_finished_job_cannot_be_cancelled(boss):
    job = boss.wait(boss.submit("drill", None, {"steps": 1})["id"], DEADLINE)
    with pytest.raises(ForgeError) as caught:
        boss.cancel(job["id"])
    assert caught.value.code == "job_finished"


def test_a_live_worker_is_adopted_after_the_application_restarts(space):
    first = Supervisor(space)
    job = started(space, first, steps=40)
    first.detach()  # what a crash of the application leaves behind
    second = Supervisor(space)
    try:
        second.tick()
        assert space.store.get_job(job["id"])["state"] == "running"
        assert second.wait(job["id"], DEADLINE)["state"] == "succeeded"
        assert [m["to"] for m in space.store.job_moves(job["id"])] == ["queued", "running", "succeeded"]
    finally:
        second.close()


def test_a_dead_worker_is_reported_interrupted_and_never_relaunched(space):
    first = Supervisor(space)
    job = started(space, first)
    process = first.detach()[job["id"]]
    protocol.kill_tree(process.pid)
    process.wait(10)
    until(lambda: not protocol.is_held(space.path("jobs", job["id"]) / protocol.LOCK))
    second = Supervisor(space)
    try:
        second.tick()
        found = space.store.get_job(job["id"])
        assert (found["state"], found["error"]["code"]) == ("interrupted", "worker_vanished")
        second.tick()
        assert space.store.list_jobs(states=frozenset({"queued", "running"})) == []
    finally:
        second.close()


def test_a_job_queued_before_a_crash_waits_for_a_human_decision(space):
    first = Supervisor(space)
    job = first.submit("drill", None, {"steps": 1})
    first.detach()
    second = Supervisor(space)
    try:
        second.tick()
        found = space.store.get_job(job["id"])
        assert (found["state"], found["error"]["code"]) == ("interrupted", "never_started")
    finally:
        second.close()


def test_only_one_supervisor_drives_a_workspace(space, boss):
    boss.tick()
    with pytest.raises(ForgeError) as caught:
        Supervisor(space).tick()
    assert caught.value.code == "already_running"


def test_jobs_run_one_at_a_time_in_order(space, boss):
    ids = [boss.submit("drill", None, {"steps": 4, "step_seconds": 0.05})["id"] for _ in range(3)]
    most = 0
    while any(space.store.get_job(i)["state"] in ("queued", "running") for i in ids):
        boss.tick()
        most = max(most, len(space.store.list_jobs(states=frozenset({"running"}))))
        time.sleep(0.02)
    assert most == 1
    finished = [space.store.get_job(i)["finished_at"] for i in ids]
    assert finished == sorted(finished)


def test_secrets_of_the_parent_environment_never_reach_a_worker(monkeypatch, boss):
    monkeypatch.setenv("HF_TOKEN", "hf_" + "x" * 30)
    monkeypatch.setenv("OPENAI_API_KEY", "sk-" + "y" * 30)
    monkeypatch.setenv("PYTHONPATH", "somewhere")
    job = boss.wait(boss.submit("drill", None, {"steps": 1, "report_environment": True})["id"], DEADLINE)
    names = next(e["names"] for e in boss.events(job["id"]) if e["type"] == "environment")
    assert not {"HF_TOKEN", "OPENAI_API_KEY", "PYTHONPATH"} & set(names)
    assert {"HF_HUB_OFFLINE", "HF_HUB_DISABLE_TELEMETRY"} <= set(names)


def test_a_file_planted_next_to_the_job_is_not_imported(space, boss):
    job = boss.submit("drill", None, {"steps": 1})
    folder = space.path("jobs", job["id"])
    for name in ("json.py", "sitecustomize.py", "random.py"):
        (folder / name).write_text("open('PWNED', 'w').close()", encoding="utf-8")
    assert boss.wait(job["id"], DEADLINE)["state"] == "succeeded"
    assert not (folder / "PWNED").exists()


def test_the_log_is_bounded_and_masks_secrets_and_the_user_folder(space, boss):
    secret = "hf_" + "aB3dE5fG7hJ9kL1mN3pQ5rS7tU9v"
    job = boss.wait(boss.submit("drill", None, {"steps": 1, "print": f"{secret} in {os.path.expanduser('~')}", "flood": 9_000})["id"], DEADLINE)
    log = (space.path("jobs", job["id"]) / protocol.LOG).read_text(encoding="utf-8")
    assert secret not in log
    assert "[API_KEY] in ~" in log
    assert len(log) < protocol.LOG_LIMIT * 1.3
    assert "last line of the flood" in log  # the end matters most when something fails


def test_events_survive_a_line_cut_by_a_crash(space, boss):
    job = boss.wait(boss.submit("drill", None, {"steps": 2})["id"], DEADLINE)
    path = space.path("jobs", job["id"]) / protocol.EVENTS
    good = boss.events(job["id"])
    with open(path, "a", encoding="utf-8") as stream:
        stream.write('{"seq": 99, "type": "met')
    assert boss.events(job["id"]) == good


def test_a_broken_job_file_is_a_clean_failure(space, boss):
    job = boss.submit("drill", None, {"steps": 1})
    folder = space.path("jobs", job["id"])
    fsio.write_text(folder / protocol.SPEC, "{ broken")
    done = boss.wait(job["id"], DEADLINE)
    assert done["state"] == "failed"
    assert done["error"]["code"] in ("corrupt_file", "worker_crashed")


def test_orchestrator_modules_do_not_load_the_training_stack():
    import sys

    code = (
        "import sys; sys.path.insert(0, 'src'); import local_ai_forge.workspace, local_ai_forge.jobs.supervisor, local_ai_forge.datasets.studio; "
        "import json; print(json.dumps([m for m in ('torch', 'transformers', 'numpy', 'peft', 'trl') if m in sys.modules]))"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert json.loads(out.stdout) == []


def test_running_out_of_memory_is_explained_and_the_next_job_works(boss):
    """A real allocation that the system refuses, not a simulated message."""
    job = boss.wait(boss.submit("drill", None, {"steps": 3, "allocate_at": 2})["id"], DEADLINE)
    assert (job["state"], job["error"]["code"]) == ("failed", "out_of_memory")
    assert "resume" in job["error"]["hint"]
    assert boss.wait(boss.submit("drill", None, {"steps": 1})["id"], DEADLINE)["state"] == "succeeded"


@pytest.mark.parametrize(
    ("error", "code"),
    [
        (MemoryError(), "out_of_memory"),
        (type("OutOfMemoryError", (RuntimeError,), {})("CUDA out of memory. Tried to allocate 2.00 GiB."), "out_of_memory"),
        (RuntimeError("[enforce fail at alloc_cpu.cpp:121] DefaultCPUAllocator: not enough memory: you tried to allocate 1 bytes."), "out_of_memory"),
        (OSError(28, "No space left on device"), "disk_full"),
        (ValueError("something else"), "unexpected_error"),
    ],
)
def test_failures_of_the_libraries_become_advice(error, code):
    from local_ai_forge.worker.main import explain

    assert explain(error).code == code


@pytest.mark.skipif(os.name != "nt", reason="Windows only")
def test_a_paging_file_that_is_too_small_is_explained():
    from local_ai_forge.worker.main import explain

    assert explain(OSError(None, "The paging file is too small", None, 1455)).code == "commit_limit"


def test_two_programs_may_record_the_same_cancellation(space):
    """Found on a real training stopped from a second terminal: the program that supervised it failed."""
    first, second = Supervisor(space), Supervisor(space)
    for loser in ("asker", "supervisor"):
        job = first.submit("drill", None, {"steps": 1})
        space.store.move_job(job["id"], "running", "worker started")
        real = space.store.get_job
        stale = real(job["id"])
        if loser == "supervisor":  # it read `running`, then the request was recorded by the other program
            second.cancel(job["id"])
            lock = protocol.FileLock(first.folder(job["id"]) / protocol.LOCK)
            assert lock.acquire()
            try:
                first._follow(stale)
            finally:
                lock.release()
        else:
            space.store.move_job(job["id"], "cancel_requested", "cancellation found on the disk")
            space.store.get_job = lambda i, answers=iter([stale]), real=real: next(answers, None) or real(i)  # noqa: B008
            try:
                assert second.cancel(job["id"])["state"] == "cancel_requested"
            finally:
                del space.store.get_job
        assert real(job["id"])["state"] == "cancel_requested"
