import hashlib
import json
import os
import sys
import threading
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path

import pytest

from helpers import tiny_model
from local_ai_forge.environments import Environments
from local_ai_forge.errors import ForgeError
from local_ai_forge.jobs.supervisor import Supervisor
from local_ai_forge.workspace import Workspace


@pytest.fixture
def space(tmp_path):
    return Workspace(tmp_path / "home")


@pytest.fixture
def jobs(space):
    forge = Supervisor(space, grace_seconds=3)
    yield forge
    forge.close()


# --- environments ----------------------------------------------------------------------


def test_nothing_is_ready_before_installation_and_sizes_are_announced(space):
    envs = Environments(space)
    for name in ("cpu", "cuda"):
        info = envs.describe(name)
        assert not info["ready"] and info["packages"] > 40
        assert info["download_bytes"] > 100_000_000
    assert envs.describe("cuda")["download_bytes"] > 2_000_000_000
    with pytest.raises(ForgeError) as caught:
        envs.python("cpu")
    assert caught.value.code == "environment_missing"
    with pytest.raises(ForgeError):
        envs.describe("../evil")


def fake_install(space, name, probe, lock=None):
    envs = Environments(space)
    folder = space.path("envs", name)
    python = envs.python_path(name)
    python.parent.mkdir(parents=True)
    python.write_text("", encoding="utf-8")
    marker = {"name": name, "lock_sha256": lock or envs.describe(name)["lock_sha256"], "probe": probe}
    (folder / "forge-env.json").write_text(json.dumps(marker), encoding="utf-8")
    return envs


PROBE = {"versions": {"torch": "2.16.0"}, "cuda": True, "bf16": True, "bitsandbytes": True}


def test_best_environment_prefers_a_working_graphics_card(space):
    fake_install(space, "cpu", {**PROBE, "cuda": False})
    assert Environments(space).best()["name"] == "cpu"
    envs = fake_install(space, "cuda", PROBE)
    best = envs.best()
    assert (best["name"], best["device"], best["bf16"]) == ("cuda", "cuda", True)


def test_a_cuda_environment_that_does_not_see_the_card_is_not_ready(space):
    envs = fake_install(space, "cuda", {**PROBE, "cuda": False})
    assert not envs.describe("cuda")["ready"]
    assert envs.describe("cuda")["problem"] == "card_not_seen"


def test_an_environment_from_another_lock_is_outdated(space):
    envs = fake_install(space, "cpu", PROBE, lock="0" * 64)
    info = envs.describe("cpu")
    assert not info["ready"] and info["problem"] == "outdated"


@pytest.mark.skipif(sys.platform == "darwin", reason="no training environment for macOS")
def test_installation_needs_the_exact_size_that_was_shown(space):
    envs = Environments(space)
    with pytest.raises(ForgeError) as caught:
        envs.install_spec("cpu", accept_bytes=1)
    assert caught.value.code == "consent_needed"
    assert caught.value.details["download_bytes"] == envs.describe("cpu")["download_bytes"]
    assert envs.install_spec("cpu", accept_bytes=envs.describe("cpu")["download_bytes"])["lock"].endswith(".txt")


def test_a_failed_installation_is_reported_and_leaves_nothing_ready(space, jobs, tmp_path):
    lock = tmp_path / "broken.txt"
    lock.write_text("no-such-package-forge==9.9.9 --hash=sha256:" + "0" * 64 + "\n", encoding="utf-8")
    spec = {"name": "cpu", "folder": str(space.path("envs", "cpu")), "lock": str(lock), "lock_sha256": "x", "index": None, "offline": True}
    done = jobs.wait(jobs.submit("create_env", None, spec)["id"], 60)
    assert done["state"] == "failed"
    assert done["error"]["code"] == "install_failed"
    assert not Environments(space).describe("cpu")["ready"]


# --- verified downloads ----------------------------------------------------------------------


# The files stay small: on the development computer something holds local HTTP bodies of 200 KB or more, see SECURITY.md.
class Hub:
    """A tiny file server that behaves like the model hub, with failures on demand."""

    def __init__(self, folder: Path):
        self.requests, self.cut_after, self.redirect = [], None, None
        hub = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                hub.requests.append((self.path, self.headers.get("Range")))
                if hub.redirect:
                    self.send_response(302)
                    self.send_header("Location", hub.redirect)
                    self.end_headers()
                    return
                data = (folder / self.path.rsplit("/", 1)[-1]).read_bytes()
                start = int(self.headers["Range"].split("=")[1].split("-")[0]) if self.headers.get("Range") else 0
                self.send_response(206 if start else 200)
                self.send_header("Content-Length", str(len(data) - start))
                self.end_headers()
                body = data[start:]
                if hub.cut_after and len(body) > hub.cut_after:
                    body = body[: hub.cut_after]
                    hub.cut_after = None
                self.wfile.write(body)

            def log_message(self, *_):
                pass

        self.server = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.url = f"http://127.0.0.1:{self.server.server_port}"
        threading.Thread(target=self.server.serve_forever, daemon=True).start()


@pytest.fixture
def hub(tmp_path):
    source = tiny_model(
        tmp_path / "source", tensors={"model.embed_tokens.weight": ("F32", (32, 8)), "model.norm.weight": ("F32", (8,)), "pad": ("F32", (15_000,))}
    )
    server = Hub(source)
    server.files = [{"path": p.name, "size": p.stat().st_size, "sha256": hashlib.sha256(p.read_bytes()).hexdigest()} for p in sorted(source.iterdir())]
    yield server
    server.server.shutdown()


def fetch(jobs, hub, files=None):
    spec = {"slug": "tiny", "repo": "org/tiny", "revision": "a" * 40, "hub": hub.url, "files": files or hub.files, "folder": "tiny-aaaaaaaa", "silence": 3}
    return jobs.wait(jobs.submit("fetch_model", None, spec)["id"], 60)


def test_download_is_verified_then_published(space, jobs, hub):
    done = fetch(jobs, hub)
    assert done["state"] == "succeeded", done["error"]
    folder = space.path("models", "tiny-aaaaaaaa")
    assert sorted(p.name for p in folder.iterdir()) == [f["path"] for f in hub.files]
    assert done["result"]["model"]["problems"] == []
    assert all("/org/tiny/resolve/" + "a" * 40 in path for path, _ in hub.requests)


def test_a_wrong_checksum_is_never_published(space, jobs, hub):
    files = [{**f, "sha256": "0" * 64} if f["path"] == "model.safetensors" else f for f in hub.files]
    done = fetch(jobs, hub, files)
    assert (done["state"], done["error"]["code"]) == ("failed", "checksum_mismatch")
    assert not space.path("models", "tiny-aaaaaaaa").exists()


def test_an_interrupted_download_continues_where_it_stopped(space, jobs, hub):
    hub.cut_after = 20_000
    done = fetch(jobs, hub)
    assert done["state"] == "succeeded", done["error"]
    assert any(asked and asked.startswith("bytes=") for _, asked in hub.requests)


def test_downloads_never_follow_a_redirect_to_an_unsafe_address(space, jobs, hub):
    hub.redirect = "http://example.com/model"
    done = fetch(jobs, hub)
    assert (done["state"], done["error"]["code"]) == ("failed", "unsafe_address")


def test_existing_model_is_not_downloaded_again(space, jobs, hub):
    fetch(jobs, hub)
    count = len(hub.requests)
    done = fetch(jobs, hub)
    assert done["state"] == "succeeded" and len(hub.requests) == count


@pytest.mark.skipif(os.name != "nt", reason="Windows only")
def test_the_store_placeholder_is_not_a_python(tmp_path):
    from local_ai_forge.environments import is_real_python

    assert not is_real_python(tmp_path / "python.exe")


def test_macos_is_refused_before_any_download(space, monkeypatch):
    monkeypatch.setattr("local_ai_forge.environments.sys.platform", "darwin")
    with pytest.raises(ForgeError) as caught:
        Environments(space).install_spec("cpu", accept_bytes=None)
    assert caught.value.code == "system_not_supported"
