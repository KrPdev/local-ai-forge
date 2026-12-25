"""One test for each weakness found by the independent security review of 2026-12-24."""

import hashlib
import http.client
import json
import os
import re
import struct
import threading
import time
import zipfile
from pathlib import Path

import pytest

from helpers import tiny_model
from local_ai_forge import bundle, fsio
from local_ai_forge.app import Forge
from local_ai_forge.arena import contract, report
from local_ai_forge.datasets import readers, records, sensitive
from local_ai_forge.errors import ForgeError
from local_ai_forge.jobs import checkpoints, protocol
from local_ai_forge.jobs.supervisor import Supervisor
from local_ai_forge.models import inspect, weights
from local_ai_forge.server import Server
from local_ai_forge.worker import simulation
from local_ai_forge.worker.runtime import Journal
from local_ai_forge.workspace import Workspace

SECRET = "PRIVATE-MARKER-9317"


@pytest.fixture(scope="module")
def forge(tmp_path_factory):
    made = Forge(tmp_path_factory.mktemp("hard") / "home")
    yield made
    made.close()


@pytest.fixture(scope="module")
def demo(forge):
    return forge.demo()


# --- privacy -----------------------------------------------------------------------------------------


def test_nothing_of_the_examples_reaches_a_shared_report():
    train = [
        {
            "id": f"{SECRET}-{i}",
            "group": f"{SECRET}-g{i}",
            "label": SECRET,
            "prompt": [{"role": "user", "content": f"{SECRET} question {i}"}],
            "completion": f"{SECRET} {i}",
        }
        for i in range(4)
    ]
    cases = [{**r, "id": f"{r['id']}-t", "group": f"{r['group']}-t", "split": "test"} for r in train]
    answers = {n: {c["id"]: {"id": c["id"], "text": SECRET, "seconds": 1, "tokens": 1} for c in cases} for n in ("base", "prompt", "adapter")}
    criteria = contract.default("text.v1", retention=False)
    spec = {
        "evidence": "real",
        "model": {"name": "m", "path": f"C:/{SECRET}"},
        "contract": criteria,
        "contract_sha256": "x",
        "contenders": ["base", "prompt", "adapter"],
    }
    spec["dataset"] = {"id": "dataset-1", "name": "n", "fingerprint": "f", "license": "l", "source": "s"}
    made = report.build(spec, {"reload": {"identical": 1, "of": 1}, "device": "cpu"}, {"info": {"origin": {"kind": "file"}}}, train, cases, answers)
    made |= {"prompts": {"prompt": report.few_shot(train, 1)}, "training": {"id": "job", "error": SECRET}, "test_set_uses": 1, "anything_added_later": SECRET}
    assert SECRET in json.dumps(made)
    assert SECRET not in json.dumps(report.shareable(made))


@pytest.mark.skipif(os.name != "posix", reason="POSIX permissions")
def test_other_accounts_cannot_read_the_workspace(tmp_path):
    forge = Forge(tmp_path / "home")
    assert forge.space.home.stat().st_mode & 0o077 == 0
    forge.close()


def test_a_private_key_on_several_lines_is_masked(tmp_path):
    target = os.open(tmp_path / "log", os.O_CREAT | os.O_WRONLY | getattr(os, "O_BINARY", 0))
    journal = Journal(target)
    journal.write(f"before\n-----BEGIN RSA PRIVATE KEY-----\n{SECRET}\n{SECRET}\n-----END RSA PRIVATE KEY-----\nafter\n")
    journal.write("x" * 3_000_000)  # no end of line: must not grow in memory
    assert len(journal._partial) < 100_000
    journal.finish()
    os.close(target)
    text = (tmp_path / "log").read_text(encoding="utf-8")
    assert SECRET not in text and "before" in text and "after" in text


# --- base models and adapters ------------------------------------------------------------------------


@pytest.mark.parametrize("name", ["chat_template.jinja", "adapter_config.json", "generation_config.json", "model-extra.safetensors", "modeling.py"])
def test_a_file_added_to_a_registered_model_is_noticed(tmp_path, name):
    folder = tiny_model(tmp_path / "model")
    (folder / "notes.md").write_text("mine", encoding="utf-8")
    info = inspect.folder(folder)
    assert inspect.verify(folder, info) == []
    (folder / name).write_text("{}", encoding="utf-8")
    assert [p["path"] for p in inspect.verify(folder, info)] == [name]


def test_a_folder_that_holds_an_adapter_is_not_a_base_model(tmp_path):
    folder = tiny_model(tmp_path / "model")
    (folder / "adapter_config.json").write_text("{}", encoding="utf-8")
    assert "embedded_adapter" in {p["code"] for p in inspect.folder(folder)["problems"]}


def test_worker_checks_the_base_again_just_before_loading(forge, demo):
    """The files may change while the job waits in the queue."""
    spec = {**forge.job(demo["training_id"])["spec"], "inputs": None}
    path = forge.space.path("models", "simulation-base", "model.safetensors")
    original = path.read_bytes()
    try:
        path.write_bytes(original[:-1] + bytes([original[-1] ^ 1]))
        done = forge.jobs.wait(forge.jobs.submit("train", None, spec, inputs=forge._training_inputs(demo["dataset_id"]))["id"], 60)
        assert (done["state"], done["error"]["code"]) == ("failed", "model_changed")
    finally:
        path.write_bytes(original)


def test_a_rewritten_manifest_does_not_keep_the_verified_status(forge, demo, tmp_path):
    made = forge.import_export(forge.export_file(demo["export_id"]))
    forge.finish(made["job_id"])
    folder = forge.space.path("exports", made["id"])
    samples = fsio.read_json(folder / "samples.json")
    fsio.write_json(folder / "samples.json", {**samples, "note": "changed"})
    manifest = fsio.read_json(folder / "manifest.json")
    manifest["files"] = [f for f in fsio.tree_manifest(folder) if f["path"] != "manifest.json"]
    fsio.write_json(folder / "manifest.json", manifest)
    bundle.check(folder)  # consistent with itself, which is exactly the trap
    for action in (forge.export_info, forge.export_file):
        with pytest.raises(ForgeError) as caught:
            action(made["id"])
        assert caught.value.code == "bundle_damaged"


def test_only_a_verified_export_can_be_downloaded(forge, demo):
    record = forge.space.path("exports", f"{demo['export_id']}.json")
    original = fsio.read_json(record)
    try:
        fsio.write_json(record, {**original, "status": "unverified"})
        with pytest.raises(ForgeError) as caught:
            forge.export_file(demo["export_id"])
        assert caught.value.code == "export_not_verified"
    finally:
        fsio.write_json(record, original)


def test_two_downloads_at_once_do_not_disturb_each_other(forge, demo):
    found = []
    threads = [threading.Thread(target=lambda: found.append(forge.export_file(demo["export_id"]))) for _ in range(6)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert len({p.name for p in found}) == 6 and len({hashlib.sha256(p.read_bytes()).hexdigest() for p in found}) == 1
    assert all(zipfile.ZipFile(p).testzip() is None for p in found)
    [p.unlink() for p in found]


def test_sealing_twice_gives_a_valid_export(tmp_path, forge, demo):
    """A crash between the seal and the end of the job makes the application seal again."""
    source = forge.space.path("exports", demo["export_id"])
    manifest = bundle.check(source)
    facts = {k: manifest[k] for k in ("name", "evidence", "kind", "base_model", "dataset", "training", "contract", "evaluation")}
    folder = tmp_path / "again"
    folder.mkdir()
    for path in source.iterdir():
        (folder / path.name).write_bytes(path.read_bytes())
    assert "manifest.json" not in {f["path"] for f in bundle.seal(folder, facts, manifest["verification"])["files"]}
    bundle.check(folder)


def write_tensors(path, header, size):
    raw = json.dumps(header).encode()
    path.write_bytes(struct.pack("<Q", len(raw)) + raw + b"\0" * size)


@pytest.mark.parametrize(
    "tensors",
    [
        {"a": [0, 8], "b": [0, 8]},  # the same bytes counted twice: a small file that fills the memory
        {"a": [0, 8], "b": [12, 20]},  # a hole
        {"a": [0, 8], "b": [8, 16]},  # bytes left over at the end
    ],
)
def test_overlapping_or_partial_tensors_are_refused(tmp_path, tensors):
    write_tensors(tmp_path / "x.safetensors", {k: {"dtype": "F32", "shape": [2], "data_offsets": v} for k, v in tensors.items()}, 20)
    with pytest.raises(ForgeError) as caught:
        weights.header(tmp_path / "x.safetensors")
    assert caught.value.code == "invalid_weights"


def test_the_simulation_only_loads_tensors_of_the_expected_shape(tmp_path, forge, demo):
    source = forge.jobs.folder(demo["training_id"]) / "adapter"
    folder = tmp_path / "adapter"
    folder.mkdir()
    for path in source.iterdir():
        (folder / path.name).write_bytes(path.read_bytes())
    simulation.save_tensors(folder / "adapter_model.safetensors", {"lora_A": ([2, 3], [0.0] * 6), "lora_B": ([8, 2], [0.0] * 16)})
    with pytest.raises(ForgeError) as caught:
        simulation._with_adapter(forge.space.path("models", "simulation-base"), folder)
    assert caught.value.code == "invalid_weights"


# --- imports ------------------------------------------------------------------------------------------------


@pytest.mark.parametrize(
    ("name", "data"), [("a.jsonl", b"1\n" * 3_000_000), ("a.json", b"[" + b"1," * 3_000_000 + b"1]"), ("a.csv", b"a,b\n" + b"1\n" * 3_000_000)]
)
def test_millions_of_bad_rows_stop_early(name, data):
    began = time.monotonic()
    with pytest.raises(ForgeError) as caught:
        readers.read(data, name)
    assert caught.value.code == "too_many_rows" and time.monotonic() - began < 5


def test_thousands_of_sensitive_values_are_found_quickly():
    text = " ".join(f"user{i}@company.org" for i in range(20_000))
    began = time.monotonic()
    assert len(sensitive.scan(text)) == 20_000 and time.monotonic() - began < 3


def test_unusual_line_separators_inside_a_text_survive(tmp_path):
    odd = "one\u2028two\u2029three\x85four\x0bfive"
    fsio.write_jsonl(tmp_path / "x.jsonl", [{"text": odd}, {"text": "b"}])
    assert fsio.read_jsonl(tmp_path / "x.jsonl") == [{"text": odd}, {"text": "b"}]
    assert readers.read(json.dumps({"text": odd}, ensure_ascii=False).encode() + b"\n", "x.jsonl")["rows"] == [{"text": odd}]


def test_identifiers_are_always_unique():
    rows = [
        {"id": "row-000003", "q": "a", "a": "b"},
        {"id": "same", "q": "c", "a": "d"},
        {"id": "same", "q": "e", "a": "f"},
        {"id": "forge:general:sum", "q": "g", "a": "h"},
    ]
    made, _ = records.convert(rows, {**records.EMPTY, "prompt": "q", "completion": "a", "id": "id"})
    names = [r["id"] for r in made]
    assert len(set(names)) == 4 and not any(n.startswith("forge:") for n in names)


def test_a_sealed_dataset_forgets_the_raw_rows_even_after_a_crash(forge):
    dataset = forge.add_diagnostic()
    leftover = forge.space.path("datasets", dataset["id"], "rows.jsonl")
    leftover.write_text(SECRET, encoding="utf-8")
    assert forge.space.studio.verify(dataset["id"]) == []
    assert not leftover.exists()


# --- jobs ---------------------------------------------------------------------------------------------------------


def test_a_training_without_its_proofs_is_a_failure(forge, demo):
    job = forge.job(demo["training_id"])
    good = job["result"]["proofs"]
    assert forge._trained(job, job["result"]) == job["result"]
    for broken in (
        {"finite_loss": False},
        {"adapter_changed": False},
        {"base_unchanged": False},
        {"saved_equals_trained": False},
        {"gradients": {"finite": True, "largest": 0.0}},
    ):
        with pytest.raises(ForgeError) as caught:
            forge._trained(job, {**job["result"], "proofs": {**good, **broken}})
        assert caught.value.code == "proof_failed"


def test_agreement_only_covers_the_settings_that_were_shown(forge, demo, monkeypatch):
    """Another tab changes the recipe between the measure and the start."""
    project = forge.duplicate(demo["project_id"], "Race")["id"]
    recipe = forge.project(project)["config"]["recipe"]
    judge = forge._judge

    def slow(*args):
        forge.configure(project, {"recipe": {**recipe, "epochs": 2}})
        return judge(*args)

    monkeypatch.setattr(forge, "_judge", slow)
    job = forge.train(project)
    assert job["spec"]["recipe"]["epochs"] == recipe["epochs"]
    monkeypatch.undo()
    assert job["spec"]["inputs"] != forge.project(project)["inputs"]
    forge.jobs.wait(job["id"], 60)


@pytest.mark.parametrize("content", ["{}", "[]", '{"step": 1}', '{"step": "x", "files": []}', '{"step": 1, "files": []}'])
def test_a_nonsense_checkpoint_manifest_never_hides_an_older_one(tmp_path, content):
    for step in (1, 2):
        folder = tmp_path / f"step-{step}"
        folder.mkdir()
        (folder / "a").write_text("x", encoding="utf-8")
        checkpoints.seal(folder, step)
    (tmp_path / "step-2" / checkpoints.MANIFEST).write_text(content, encoding="utf-8")
    assert checkpoints.latest_valid(tmp_path).name == "step-1"


def test_a_checkpoint_of_other_data_is_refused_by_the_simulation(forge, demo):
    spec = forge.job(demo["training_id"])["spec"]
    point = checkpoints.latest_valid(forge.jobs.folder(demo["training_id"]) / "checkpoints")
    spec = {**spec, "resume": {"path": str(point)}, "dataset": {**spec["dataset"], "fingerprint": "0" * 64}}
    done = forge.jobs.wait(forge.jobs.submit("train", None, spec, inputs=forge._training_inputs(demo["dataset_id"]))["id"], 60)
    assert done["error"]["code"] == "dataset_changed"


def test_a_worker_that_starts_late_does_not_work_in_secret(tmp_path):
    """The application died between the launch and the lock; the next session gave the job up."""
    space = Workspace(tmp_path / "home")
    first = Supervisor(space)
    first.python_for = lambda job: "missing-python"  # nothing holds the lock, as if the worker had not reached it yet
    job = first.submit("drill", None, {"steps": 2})
    space.store.move_job(job["id"], "running", "worker started")
    second = Supervisor(space, late_seconds=60)
    second.tick()
    assert space.store.get_job(job["id"])["state"] == "running"  # it may still be starting
    second.late = 0  # the time is up, whatever the speed of this computer
    second.tick()
    assert space.store.get_job(job["id"])["state"] == "interrupted"
    import subprocess
    import sys

    from local_ai_forge.jobs.supervisor import BOOTSTRAP

    late = subprocess.run(
        [sys.executable, "-I", "-X", "utf8", str(BOOTSTRAP), "--job-dir", str(second.folder(job["id"]))],
        capture_output=True,
        text=True,
        timeout=30,
        check=False,
    )
    assert late.returncode != 0 and not (second.folder(job["id"]) / protocol.RESULT).exists()
    second.close()


def test_a_cancellation_written_just_before_a_crash_is_not_lost(tmp_path):
    space = Workspace(tmp_path / "home")
    boss = Supervisor(space, grace_seconds=5)
    job = boss.submit("drill", None, {"steps": 400, "step_seconds": 0.05})
    while not boss.events(job["id"]):
        boss.tick()
    fsio.write_json(boss.folder(job["id"]) / protocol.CANCEL, {"force": False})  # the database was never told
    assert boss.wait(job["id"], 30)["state"] == "cancelled"
    boss.close()


# --- server -----------------------------------------------------------------------------------------------------------------


@pytest.fixture(scope="module")
def server(forge):
    made = Server(forge, 0)
    threading.Thread(target=made.serve_forever, daemon=True).start()
    yield made
    made.shutdown()
    made.server_close()


def raw(server, data):
    import socket

    with socket.create_connection(("127.0.0.1", server.port), timeout=5) as connection:
        connection.sendall(data)
        connection.shutdown(socket.SHUT_WR)
        out = b""
        while block := connection.recv(65536):
            out += block
    return out


def head(server, line, *headers):
    return ("\r\n".join([line, f"Host: 127.0.0.1:{server.port}", f"X-Forge-Key: {server.key}", *headers]) + "\r\n\r\n").encode()


def test_a_body_is_never_read_as_the_next_request(server):
    hidden = head(server, "GET /api/v1/overview HTTP/1.1")
    for first in (
        head(server, "GET /api/v1/recipes HTTP/1.1", f"Content-Length: {len(hidden)}"),
        head(server, "GET /api/v1/recipes HTTP/1.1", "Transfer-Encoding: chunked"),
    ):
        assert raw(server, first + hidden).count(b"HTTP/1.1 ") == 1


def test_ambiguous_or_short_bodies_change_nothing(server):
    before = len(server.forge.store.list_projects())
    body = b'{"name": "ghost"}'
    line = "POST /api/v1/projects HTTP/1.1"
    kind = "Content-Type: application/json"
    raw(server, head(server, line, kind, f"Content-Length: {len(body) + 40}") + body)
    raw(server, head(server, line, kind, f"Content-Length: {len(body)}", "Content-Length: 3") + body)
    raw(server, head(server, line, kind, f"Content-Length: +{len(body)}") + body)
    assert len(server.forge.store.list_projects()) == before


def test_the_browser_receives_a_link_that_works_once(server):
    """Other accounts can read the command line of the browser: the link given to it must be worthless afterwards."""

    def claim(ticket):
        connection = http.client.HTTPConnection("127.0.0.1", server.port, timeout=5)
        connection.request("POST", "/api/v1/session", json.dumps({"ticket": ticket}), {"Content-Type": "application/json"})
        reply = connection.getresponse()
        return reply.status, json.loads(reply.read())

    link = server.single_use_address()
    assert server.key not in link
    ticket = link.split("#ticket=")[1]
    assert claim(ticket) == (200, {"key": server.key})
    assert claim(ticket)[0] == 401 and claim("x")[0] == 401


def test_training_libraries_can_never_fetch_code_from_the_hub(tmp_path, monkeypatch):
    """Found on the first run with CUDA: Transformers wanted a compiled kernel from the hub."""
    monkeypatch.setenv("USE_HUB_KERNELS", "YES")
    for kind in ("train", "evaluate", "verify", "fetch_model"):
        made = protocol.clean_environment(tmp_path, kind)
        assert made["USE_HUB_KERNELS"] == "NO" and made["HF_HUB_OFFLINE"] == "1"


def test_an_older_card_is_not_believed_to_have_bf16():
    """Found on a Tesla T4: PyTorch answers yes when it only emulates the format, then the training fails."""
    worker = Path(protocol.__file__).parents[1] / "worker"
    calls = re.findall(r"is_bf16_supported\(([^)]*)\)", "".join((worker / n).read_text(encoding="utf-8") for n in ("install.py", "transformers_backend.py")))
    assert calls == ["including_emulation=False"] * 2
