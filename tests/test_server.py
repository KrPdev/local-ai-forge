"""The local server, attacked the way a web page or another program could."""

import gzip
import http.client
import json
import os
import secrets
import socket
import sys
import threading
import time

import pytest

from local_ai_forge.app import Forge
from local_ai_forge.server import Server

FILE = {"Content-Type": "application/octet-stream"}


@pytest.fixture(scope="module")
def server(tmp_path_factory):
    forge = Forge(tmp_path_factory.mktemp("server") / "home")
    forge.jobs.start()
    made = Server(forge, 0)
    threading.Thread(target=made.serve_forever, daemon=True).start()
    yield made
    made.shutdown()
    made.server_close()
    forge.close()


def ask(server, method, path, body=None, headers=None, raw=False, key=True):
    connection = http.client.HTTPConnection("127.0.0.1", server.port, timeout=20)
    sent = {"X-Forge-Key": server.key} if key else {}
    if body is not None and not isinstance(body, bytes):
        body, sent["Content-Type"] = json.dumps(body).encode(), "application/json"
    connection.request(method, path, body, {**sent, **(headers or {})})
    reply = connection.getresponse()
    data = reply.read()
    connection.close()
    return reply.status, data if raw else json.loads(data or b"{}"), dict(reply.getheaders())


def send(server, path, data):
    """A file, the way the page sends it."""
    name = secrets.token_hex(16)
    for offset in range(0, len(data), 2**17):
        status, body, _ = ask(server, "POST", f"/api/v1/uploads/{name}?offset={offset}", data[offset : offset + 2**17], FILE)
        assert status == 200, body
    return ask(server, "POST", f"{path}{'&' if '?' in path else '?'}upload={name}", {})


def receive(server, path):
    status, offer, _ = ask(server, "POST", path, {})
    assert status == 200, offer
    parts = [ask(server, "GET", f"/api/v1/downloads/{offer['download']}?offset={o}", raw=True)[1] for o in range(0, offer["size"], offer["piece"])]
    data = b"".join(parts)
    assert len(data) == offer["size"] and all(len(p) <= 2**17 for p in parts)
    return data


def until(server, job):
    for _ in range(400):
        _, found, _ = ask(server, "GET", f"/api/v1/jobs/{job}")
        if found["job"]["state"] in ("succeeded", "failed", "cancelled", "interrupted"):
            return found
        time.sleep(0.05)
    raise AssertionError("too long")


# --- who may talk to it -----------------------------------------------------------------------


def test_only_this_computer_can_reach_it(server):
    assert server.server_address[0] == "127.0.0.1"
    outside = next((a[4][0] for a in socket.getaddrinfo(socket.gethostname(), None, socket.AF_INET) if not a[4][0].startswith("127.")), None)
    if outside:
        with pytest.raises(OSError):
            socket.create_connection((outside, server.port), timeout=1).close()


@pytest.mark.parametrize(
    ("headers", "key", "status"),
    [
        ({}, False, 401),
        ({"X-Forge-Key": "wrong"}, False, 401),
        ({"Host": "evil.example"}, True, 403),
        ({"Host": "evil.example:80"}, True, 403),
        ({"Origin": "https://evil.example"}, True, 403),
        ({"Origin": "null"}, True, 403),
        ({"Sec-Fetch-Site": "cross-site"}, True, 403),
        ({}, True, 200),
    ],
)
def test_strangers_are_refused(server, headers, key, status):
    assert ask(server, "GET", "/api/v1/overview", headers=headers, key=key)[0] == status


def test_a_form_from_another_page_cannot_act(server):
    status, body, _ = ask(server, "POST", "/api/v1/projects", b"name=x", {"Content-Type": "application/x-www-form-urlencoded"})
    assert (status, body["error"]["code"]) == (415, "json_needed")


def test_the_page_never_contains_the_key(server):
    status, page, headers = ask(server, "GET", "/", raw=True, key=False)
    assert status == 200 and server.key.encode() not in page
    policy = headers["Content-Security-Policy"]
    assert "default-src 'none'" in policy and "unsafe" not in policy and "http" not in policy
    assert headers["X-Content-Type-Options"] == "nosniff" and "Access-Control-Allow-Origin" not in headers


@pytest.mark.parametrize(
    "path", ["/../app.py", "/..%2fapp.py", "/%2e%2e/server.py", "/web/../../pyproject.toml", "//etc/passwd", "/C:/Windows/win.ini", "/.gitignore"]
)
def test_static_files_come_from_a_fixed_list(server, path):
    assert ask(server, "GET", path, raw=True, key=False)[0] == 404


def test_every_static_file_is_small_and_uses_no_other_site(server):
    """Some antivirus filters hold large local replies, and nothing may be loaded from the network."""
    for path, file in server.files.items():
        status, data, headers = ask(server, "GET", path, raw=True, key=False)
        assert status == 200 and int(headers["Content-Length"]) == len(data)
        assert len(data) < 64_000, path
        if file.suffix in (".html", ".css", ".js"):
            text = data.decode("utf-8")
            assert not [u for u in ("http://", "https://", "//cdn") if u in text.replace("http://www.w3.org/2000/svg", "")], path


def test_requests_have_limits(server):
    assert ask(server, "POST", "/api/v1/projects", b"{" + b" " * 150_000 + b"}", {"Content-Type": "application/json"})[0] == 413
    assert ask(server, "POST", "/api/v1/projects", b"{not json", {"Content-Type": "application/json"})[0] == 400
    assert ask(server, "POST", "/api/v1/projects", b"[1]", {"Content-Type": "application/json"})[0] == 400
    assert ask(server, "GET", "/api/v1/nothing")[0] == 404
    assert ask(server, "DELETE", "/api/v1/projects")[0] in (405, 501)
    status, body, _ = ask(server, "GET", "/api/v1/projects/project-20261224-aaaaaaaaaa")
    assert (status, body["error"]["code"]) == (404, "not_found")


def test_a_file_arrives_in_pieces_that_can_be_repeated(server):
    name, cache = "ab" * 16, server.forge.space.home / "cache"
    piece = lambda offset, data, headers=FILE, name=name: ask(server, "POST", f"/api/v1/uploads/{name}?offset={offset}", data, headers)[0]  # noqa: E731
    assert (piece(0, b"hello "), piece(6, b"world"), piece(6, b"world"), piece(0, b"hello ")) == (200,) * 4
    assert (cache / f"upload-{name}").read_bytes() == b"hello world"
    assert piece(12, b"gap") == 400 and piece("x", b"a") == 400 and piece(-1, b"a") == 400
    assert piece(0, b"a" * (2**17 + 1)) == 413 and piece(2**30, b"a") == 413 and piece(0, b"") == 400
    assert piece(0, b"a", {"Content-Type": "application/json"}) == 415
    assert piece(0, b"a", name="../../evil") == 404 and piece(0, b"a", name="AB" * 16) == 404
    for wrong in ("", "?upload=..", f"?upload={'cd' * 16}"):
        assert ask(server, "POST", f"/api/v1/datasets/import{wrong}", {})[0] == 400
    (cache / "upload-left").write_bytes(b"private")
    Server(server.forge, 0).server_close()
    assert not list(cache.glob("upload-*"))


def test_a_download_is_offered_for_a_while_and_needs_the_key(server, tmp_path):
    def offer(text):
        (tmp_path / "file").write_bytes(text)
        return server.offer(tmp_path / "file")["download"]

    first = offer(b"one")
    assert ask(server, "GET", f"/api/v1/downloads/{first}?offset=1", raw=True)[1] == b"ne"
    assert ask(server, "GET", f"/api/v1/downloads/{first}?offset=0", key=False)[0] == 401
    second, *_ = [offer(b"two") for _ in range(4)]  # several tabs may download at the same time, within reason
    assert ask(server, "GET", f"/api/v1/downloads/{first}?offset=0")[0] == 404
    assert ask(server, "GET", f"/api/v1/downloads/{second}?offset=-1")[0] == 400
    server._withdraw()


def test_long_replies_are_compressed_when_the_browser_can(server, monkeypatch):
    monkeypatch.setattr(server.forge, "overview", lambda: {"text": "report " * 50_000})
    plain, packed = (ask(server, "GET", "/api/v1/overview", headers=h, raw=True) for h in ({}, {"Accept-Encoding": "gzip"}))
    assert "Content-Encoding" not in plain[2] and packed[2]["Content-Encoding"] == "gzip"
    assert gzip.decompress(packed[1]) == plain[1] and len(packed[1]) < 2**14


def test_a_defect_never_shows_its_internals(server, monkeypatch):
    monkeypatch.setattr(server.forge, "overview", lambda: 1 / 0)
    status, body, _ = ask(server, "GET", "/api/v1/overview")
    assert status == 500 and body["error"]["code"] == "internal_error" and "ZeroDivision" not in json.dumps(body)


# --- what it does ---------------------------------------------------------------------------------


def test_whole_path_over_http(server, tmp_path):
    api = "/api/v1"
    _, project, _ = ask(server, "POST", f"{api}/demo", {})
    assert project["next"] == "preflight"
    base = f"{api}/projects/{project['id']}"
    assert ask(server, "POST", f"{base}/preflight", {})[1]["verdict"] == "ready"
    _, job, _ = ask(server, "POST", f"{base}/train", {})
    done = until(server, job["id"])
    assert done["job"]["state"] == "succeeded"
    losses = [e for e in done["events"] if e["type"] == "metric" and "loss" in e]
    assert len(losses) == 144
    last = done["events"][-1]["seq"]
    assert ask(server, "GET", f"{api}/jobs/{job['id']}?after={last}")[1]["events"] == []
    _, evaluation, _ = ask(server, "POST", f"{api}/jobs/{job['id']}/evaluate", {})
    until(server, evaluation["id"])
    report = ask(server, "GET", f"{api}/jobs/{evaluation['id']}/report")[1]
    assert report["evidence"] == "simulation" and len(report["examples"]) == 116
    _, export, _ = ask(server, "POST", f"{api}/jobs/{job['id']}/export", {})
    until(server, export["job_id"])
    archive = receive(server, f"{api}/exports/{export['id']}/pack")
    assert archive[:2] == b"PK"
    status, again, _ = send(server, f"{api}/exports/import", archive)
    assert status == 200 and until(server, again["job_id"])["job"]["state"] == "succeeded"
    assert ask(server, "GET", base)[1]["next"] is None
    assert len(ask(server, "GET", f"{base}/history")[1]["jobs"]) == 3
    assert not list((server.forge.space.home / "cache").glob("*.zip")) + list((server.forge.space.home / "cache").glob("upload-*"))


def test_import_a_file_and_decide(server):
    topics = ["kettle", "bicycle", "harbour", "violin", "orchard", "glacier", "lantern", "compass", "quarry", "theatre"]
    rows = "\n".join(
        json.dumps(
            {"question": f"What makes the {topics[i % 10]} special in story {i} about {topics[(i * 3 + 1) % 10]}?", "answer": "glow", "family": topics[i % 10]}
        )
        for i in range(60)
    )
    query = "?name=My%20stories&filename=stories.jsonl"
    status, made, _ = send(server, f"/api/v1/datasets/import{query}", rows.encode())
    assert status == 200 and made["name"] == "My stories"
    base = f"/api/v1/datasets/{made['id']}"
    _, changed, _ = ask(server, "POST", f"{base}/decide", {"details": {"source": "me", "license": "CC0-1.0"}})
    assert changed["info"]["report"]["blocking"] == []
    assert ask(server, "GET", f"{base}/records?offset=0&limit=5")[1]["total"] == 60
    assert ask(server, "POST", f"{base}/seal", {})[1]["status"] == "sealed"
    assert ask(server, "POST", f"{base}/decide", {"redact": True})[0] == 409


def test_consent_is_needed_for_every_download(server):
    for path in ("/environments/cuda/install", "/models/download")[sys.platform == "darwin" :]:  # no environment to install on macOS
        status, body, _ = ask(server, "POST", f"/api/v1{path}", {"slug": "qwen2.5-0.5b-instruct"})
        assert (status, body["error"]["code"]) == (400, "consent_needed")
        assert body["error"]["details"]["download_bytes"] > 900_000_000


def test_several_requests_on_one_connection(server):
    connection = http.client.HTTPConnection("127.0.0.1", server.port, timeout=10)
    for _ in range(3):
        connection.request("GET", "/api/v1/recipes", headers={"X-Forge-Key": server.key})
        reply = connection.getresponse()
        assert reply.status == 200 and json.loads(reply.read())["limits"]["rank"]["max"] == 128
    connection.request("POST", "/api/v1/projects", b"x" * 100, {"Content-Type": "text/plain", "X-Forge-Key": server.key})
    assert connection.getresponse().read()  # a refused body must not be read as the next request
    connection.close()
    assert ask(server, "GET", "/api/v1/recipes")[0] == 200


def test_a_second_launch_finds_the_first_one(server):
    from local_ai_forge.server import running_address

    server.announce()
    address, once = running_address(server.forge.space.home)
    assert address == server.address and server.key in address
    assert server.key not in once and "#ticket=" in once


def test_an_upload_is_imported_once_and_cannot_change_meanwhile(server):
    rows = "\n".join(json.dumps({"question": f"What is number {i} in the list of things?", "answer": f"{i}"}) for i in range(5)).encode()
    name = "ef" * 16
    assert ask(server, "POST", f"/api/v1/uploads/{name}?offset=0", rows, FILE)[0] == 200
    path = f"/api/v1/datasets/import?name=Once&filename=once.jsonl&upload={name}"
    before = len(server.forge.datasets())
    codes = []
    threads = [threading.Thread(target=lambda: codes.append(ask(server, "POST", path, {})[0])) for _ in range(4)]
    [t.start() for t in threads]
    [t.join() for t in threads]
    assert sorted(codes) == [200, 400, 400, 400] and len(server.forge.datasets()) == before + 1


def test_forgotten_uploads_do_not_fill_the_disk(server, monkeypatch):
    cache = server.forge.space.home / "cache"
    old = cache / f"upload-{'12' * 16}"
    old.write_bytes(b"old")
    os.utime(old, (time.time() - 7200,) * 2)
    assert ask(server, "POST", f"/api/v1/uploads/{'34' * 16}?offset=0", b"new", FILE)[0] == 200
    assert not old.exists()
    monkeypatch.setattr("local_ai_forge.app.shutil.disk_usage", lambda _: type("D", (), {"free": 10**8})())
    status, body, _ = ask(server, "POST", f"/api/v1/uploads/{'34' * 16}?offset=3", b"more", FILE)
    assert (status, body["error"]["code"]) == (400, "disk_space")
    (cache / f"upload-{'34' * 16}").unlink()
