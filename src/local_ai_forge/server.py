"""The local server: one computer, one person, one page.

Any web page open in the same browser can send requests to 127.0.0.1, so being local is not
a protection. The server listens on 127.0.0.1 only, refuses unknown Host and Origin values
(DNS rebinding, cross-site requests), sends no CORS header, and answers API calls only with a
random key. The key travels in the fragment of the opening link, which browsers never send.
"""

from __future__ import annotations

import gzip
import http.client
import json
import logging
import os
import re
import secrets
import socket
import sys
import threading
import webbrowser
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, unquote, urlsplit

from . import fsio
from .app import Forge
from .errors import ForgeError
from .ids import check_id
from .preflight import recipes

WEB = Path(__file__).parent / "web"
PORT, DATA_LIMIT, ADAPTER_LIMIT = 8765, 64 * 2**20, 2**30
# No request is larger than this. Some antivirus filters hold larger ones for ever, even between two programs of one computer.
REQUEST_LIMIT = 2**17
TYPES = {
    ".html": "text/html; charset=utf-8",
    ".js": "text/javascript; charset=utf-8",
    ".css": "text/css; charset=utf-8",
    ".json": "application/json; charset=utf-8",
    ".svg": "image/svg+xml",
    ".woff2": "font/woff2",
    ".txt": "text/plain; charset=utf-8",
}
SECURITY = {
    "Content-Security-Policy": "default-src 'none'; script-src 'self'; style-src 'self'; font-src 'self'; img-src 'self' data: blob:; connect-src 'self'; "
    "base-uri 'none'; form-action 'none'; frame-ancestors 'none'",
    "X-Content-Type-Options": "nosniff",
    "Referrer-Policy": "no-referrer",
    "Cross-Origin-Opener-Policy": "same-origin",
    "Cross-Origin-Resource-Policy": "same-origin",
    "Permissions-Policy": "camera=(), microphone=(), geolocation=()",
}
log = logging.getLogger("local_ai_forge.server")


# --- the interface between HTTP and the application -----------------------------------------------
# One line per action: method, path, and a function of (application, identifier, query, body).


def _import_dataset(f: Forge, _i: str, q: dict, path: Path) -> Any:
    return f.space.studio.import_file(q.get("name", ""), q.get("filename", ""), path.read_bytes())


def _job(f: Forge, i: str, q: dict, _b: Any) -> Any:
    after = q.get("after", "0")
    if not after.isdigit():
        raise ForgeError("invalid_query", "after must be a number.")
    return {"job": f.job(i), "events": f.jobs.events(i, int(after))}


def _records(f: Forge, i: str, q: dict, _b: Any) -> Any:
    try:
        offset, limit = max(0, int(q.get("offset", 0))), min(100, max(1, int(q.get("limit", 20))))
    except ValueError:
        raise ForgeError("invalid_query", "offset and limit must be numbers.") from None
    return f.space.studio.preview(i, offset, limit, q.get("split") or None)


def _text(body: dict, key: str) -> str:
    value = body.get(key)
    if not isinstance(value, str) or not value.strip():
        raise ForgeError("missing_value", f"{key} is needed.")
    return value


JSON: dict[tuple[str, str], Any] = {
    ("POST", "ticket"): None,  # answered by the server itself
    ("GET", "overview"): lambda f, i, q, b: f.overview(),
    ("GET", "machine"): lambda f, i, q, b: f.machine(),
    ("GET", "usage"): lambda f, i, q, b: f.usage(),
    ("GET", "recipes"): lambda f, i, q, b: {"profiles": recipes.PROFILES, "limits": recipes.LIMITS, "simulation": recipes.SIMULATION},
    ("GET", "environments"): lambda f, i, q, b: {"environments": f.envs.listing()},
    ("POST", "environments/{}/install"): lambda f, i, q, b: f.jobs.submit("create_env", None, f.envs.install_spec(i, b.get("accept"))),
    ("POST", "demo"): lambda f, i, q, b: f.demo_project(),
    ("POST", "projects"): lambda f, i, q, b: f.create_project(b.get("name"), str(b.get("goal") or ""), b.get("config")),
    ("GET", "projects/{project}"): lambda f, i, q, b: f.project(i),
    ("POST", "projects/{project}/settings"): lambda f, i, q, b: f.configure(i, b.get("changes"), b.get("revision")),
    ("POST", "projects/{project}/rename"): lambda f, i, q, b: f.rename(i, b.get("name"), b.get("goal"), b.get("revision")),
    ("POST", "projects/{project}/duplicate"): lambda f, i, q, b: f.duplicate(i, b.get("name")),
    ("GET", "projects/{project}/history"): lambda f, i, q, b: {"jobs": f.history(i)},
    ("POST", "projects/{project}/preflight"): lambda f, i, q, b: f.preflight(i),
    ("POST", "projects/{project}/rehearse"): lambda f, i, q, b: f.brief(f.rehearse(i, b.get("accept"))),
    ("POST", "projects/{project}/train"): lambda f, i, q, b: f.brief(f.train(i, b.get("accept"))),
    ("GET", "datasets"): lambda f, i, q, b: {"datasets": f.datasets()},
    ("POST", "datasets/diagnostic"): lambda f, i, q, b: f.dataset_card(f.add_diagnostic()),
    ("GET", "datasets/{dataset}"): lambda f, i, q, b: f.store.get_dataset(i),
    ("GET", "datasets/{dataset}/records"): _records,
    ("POST", "datasets/{dataset}/decide"): lambda f, i, q, b: f.space.studio.decide(i, b),
    ("POST", "datasets/{dataset}/seal"): lambda f, i, q, b: f.space.studio.seal(i),
    ("POST", "datasets/{dataset}/verify"): lambda f, i, q, b: {"problems": f.space.studio.verify(i)},
    ("GET", "models"): lambda f, i, q, b: {"models": f.models.listing()},
    ("GET", "catalog"): lambda f, i, q, b: f.models.catalog(),
    ("POST", "models/simulation"): lambda f, i, q, b: f.models.view(f.models.simulation()),
    ("POST", "models/micro"): lambda f, i, q, b: f.brief(f.make_micro(check_id(b.get("dataset_id"), "dataset"))),
    ("POST", "models/look"): lambda f, i, q, b: f.models.look(_text(b, "path")),
    ("POST", "models/add"): lambda f, i, q, b: f.models.view(f.models.add_local(_text(b, "path"), b.get("name"))),
    ("POST", "models/download"): lambda f, i, q, b: f.brief(f.models.download(_text(b, "slug"), b.get("accept"))),
    ("GET", "jobs"): lambda f, i, q, b: {"jobs": [f.brief(j) for j in reversed(f.store.list_jobs())]},
    ("GET", "jobs/{job}"): _job,
    ("GET", "jobs/{job}/log"): lambda f, i, q, b: {"log": f.jobs.log_tail(i)},
    ("GET", "jobs/{job}/report"): lambda f, i, q, b: f.report(i),
    ("GET", "jobs/{job}/checkpoints"): lambda f, i, q, b: {"checkpoints": f.checkpoints(i)},
    ("POST", "jobs/{job}/cancel"): lambda f, i, q, b: f.brief(f.cancel(i, b.get("force") is True)),
    ("POST", "jobs/{job}/resume"): lambda f, i, q, b: f.brief(f.resume(i, b.get("accept"))),
    ("POST", "jobs/{job}/evaluate"): lambda f, i, q, b: f.brief(f.evaluate(i)),
    ("POST", "jobs/{job}/export"): lambda f, i, q, b: f.export(i, b.get("name")),
    **{
        ("POST", f"{kind}s/{{{kind}}}/delete"): lambda f, i, q, b, kind=kind: {"deleted": f.delete(kind, i, b.get("accept"))}
        for kind in ("project", "dataset", "model", "export")
    },
    ("GET", "exports"): lambda f, i, q, b: {"exports": f.exports()},
    ("GET", "exports/{export}"): lambda f, i, q, b: f.export_info(i),
    ("POST", "exports/{export}/verify"): lambda f, i, q, b: f.verify_export(i),
}
UPLOADS = {
    "datasets/import": (DATA_LIMIT, _import_dataset),
    "exports/import": (ADAPTER_LIMIT, lambda f, i, q, path: f.import_export(path)),
}
_ROUTES = [
    (method, re.compile(re.sub(r"\{\w*\}", r"([\\w-]{1,60})", path)), re.search(r"\{(\w*)\}", path), action)
    for (method, path), action in JSON.items()
    if action
]


def _route(method: str, path: str):
    known = False
    for wanted, pattern, slot, action in _ROUTES:
        if match := pattern.fullmatch(path):
            known = True
            if wanted == method:
                identifier = match[1] if slot else ""
                return action, check_id(identifier, slot[1]) if slot and slot[1] else identifier
    raise ForgeError("wrong_method" if known else "not_found", "This address does not exist.", status=405 if known else 404)


class Handler(BaseHTTPRequestHandler):
    protocol_version = "HTTP/1.1"
    server_version, sys_version = "LocalAIForge", ""
    timeout = 60
    server: Server
    _unread = 0

    # --- replies ------------------------------------------------------------------------------------

    def _send(self, status: int, data: bytes, kind: str, headers: dict[str, str] | None = None) -> None:
        self.send_response(status)
        for name, value in {**SECURITY, "Content-Type": kind, "Content-Length": str(len(data)), "Cache-Control": "no-store", **(headers or {})}.items():
            self.send_header(name, value)
        self.end_headers()
        if self.command != "HEAD":
            self.wfile.write(data)

    def _json(self, value: Any, status: int = 200) -> None:
        data, packed = json.dumps(value, ensure_ascii=False, separators=(",", ":")).encode("utf-8"), {}
        if len(data) > 2**14 and re.search(
            r"\bgzip\b(?!\s*;\s*q=0(\.0*)?\s*(,|$))", self.headers.get("Accept-Encoding", "")
        ):  # a long report stays below REQUEST_LIMIT
            data, packed = gzip.compress(data, 5, mtime=0), {"Content-Encoding": "gzip"}
        self._send(status, data, TYPES[".json"], packed)

    def _refuse(self, error: ForgeError) -> None:
        if self.command == "POST":
            self.close_connection = True  # an unread body must never be taken for the next request
            self._drain()
        self._json({"error": error.as_dict()}, error.status)

    def _drain(self, limit: int = 8 * 2**20) -> None:
        """Read what the browser is still sending, or it would show a broken connection instead of our explanation."""
        left = min(self._unread, limit)
        while left > 0 and (block := self.rfile.read(min(left, 2**16))):
            left -= len(block)
        self._unread = 0

    def send_error(self, code: int, message: str | None = None, explain: str | None = None) -> None:
        """Requests that the standard library refuses by itself: same format as ours."""
        self.close_connection = True
        error = ForgeError("bad_request", message or "This request cannot be understood.", status=code)
        self._send(code, json.dumps({"error": error.as_dict()}).encode(), TYPES[".json"], {"Connection": "close"})

    def log_message(self, *_: Any) -> None:
        """No access journal: addresses may contain file names."""

    # --- who is asking ----------------------------------------------------------------------------------

    def _check_origin(self) -> None:
        host = self.headers.get("Host", "")
        if host not in (f"127.0.0.1:{self.server.port}", f"localhost:{self.server.port}"):
            raise ForgeError("wrong_host", "This server only answers to its own address.", status=403)
        origin, site = self.headers.get("Origin"), self.headers.get("Sec-Fetch-Site")
        if (origin is not None and origin != f"http://{host}") or site not in (None, "same-origin", "none"):
            raise ForgeError("wrong_origin", "Another web page may not use this server.", status=403)

    def _check_key(self) -> None:
        if not secrets.compare_digest(self.headers.get("X-Forge-Key", "").encode(), self.server.key.encode()):
            raise ForgeError("key_needed", "This page has no valid key.", "Open Local AI Forge again from its launcher.", status=401)

    # --- requests -------------------------------------------------------------------------------------------

    def do_GET(self) -> None:
        self._answer()

    do_POST = do_HEAD = do_GET

    def _answer(self) -> None:
        parts = urlsplit(self.path)
        lengths = self.headers.get_all("Content-Length") or []
        self._unread = int(lengths[0]) if len(lengths) == 1 and lengths[0].isascii() and lengths[0].isdigit() else 0
        try:
            if len(lengths) > 1 or self.headers.get("Transfer-Encoding") or (lengths and self.command != "POST"):
                self.close_connection = True  # where this request ends is not certain: nothing after it can be trusted
                raise ForgeError("bad_request", "The length of this request is ambiguous.")
            self._check_origin()
            if parts.path == "/api/v1/session" and self.command == "POST":
                self._json({"key": self.server.redeem(self._body().get("ticket"))})
            elif parts.path.startswith("/api/v1/"):
                self._check_key()
                self._api(parts.path[8:], {k: v[0] for k, v in parse_qs(parts.query, max_num_fields=20).items()})
            else:
                self._static(unquote(parts.path))
        except ForgeError as error:
            self._refuse(error)
        except (ConnectionError, TimeoutError):
            self.close_connection = True
        except Exception:
            reference = secrets.token_hex(4)
            log.exception("defect %s on %s %s", reference, self.command, parts.path)
            self._refuse(
                ForgeError("internal_error", f"Something failed inside the application (reference {reference}).", "The console shows the details.", status=500)
            )

    def _static(self, path: str) -> None:
        file = self.server.files.get("/index.html" if path == "/" else path)
        if file is None or self.command == "POST":
            raise ForgeError("not_found", "This page does not exist.", status=404)
        self._send(200, file.read_bytes(), TYPES[file.suffix], {"Cache-Control": "no-cache"})

    def _length(self) -> int:
        text = self.headers.get("Content-Length", "")
        if not (text.isascii() and text.isdigit()):
            raise ForgeError("length_needed", "The size of the request is missing.", status=411)
        return int(text)

    @staticmethod
    def _offset(query: dict[str, str]) -> int:
        text = query.get("offset", "")
        if not (text.isascii() and text.isdigit() and len(text) < 16):
            raise ForgeError("invalid_query", "offset must be a number.")
        return int(text)

    def _piece(self) -> bytes:
        length = self._length()
        if self.headers.get_content_type() != "application/octet-stream":
            raise ForgeError("file_needed", "Send the file itself.", status=415)
        if not length:
            raise ForgeError("file_empty", "This file is empty.", "Choose another file.")
        if length > REQUEST_LIMIT:
            raise ForgeError("request_too_large", "This request is too large.", status=413)
        return self._read(length)

    def _read(self, length: int) -> bytes:
        data, self._unread = self.rfile.read(length), 0
        if len(data) != length:
            self.close_connection = True
            raise ForgeError("upload_interrupted", "The request was not received completely.", "Send it again.")
        return data

    def _body(self) -> dict[str, Any]:
        length = self._length()
        if self.headers.get_content_type() != "application/json":
            raise ForgeError("json_needed", "Send JSON.", status=415)
        if length > REQUEST_LIMIT:
            raise ForgeError("request_too_large", "This request is too large.", status=413)
        data = self._read(length)
        try:
            value = json.loads(data.decode("utf-8"))
        except (ValueError, RecursionError):
            raise ForgeError("invalid_json", "This request is not valid JSON.") from None
        if not isinstance(value, dict):
            raise ForgeError("invalid_json", "Send a JSON object.")
        return value

    def _api(self, path: str, query: dict[str, str]) -> None:
        forge = self.server.forge
        if self.command == "POST" and (match := re.fullmatch(r"uploads/([0-9a-f]{32})", path)):
            return self._json({"received": forge.receive(match[1], self._offset(query), self._piece(), ADAPTER_LIMIT)})
        if self.command == "POST" and path in UPLOADS:
            self._body()
            limit, action = UPLOADS[path]
            received = forge.claim(query.get("upload", ""))
            try:
                if received.stat().st_size > limit:
                    raise ForgeError("file_too_large", f"The limit is {limit // 2**20} MB.", status=413)
                return self._json(action(forge, "", query, received))
            finally:
                received.unlink(missing_ok=True)
        if self.command == "GET" and (match := re.fullmatch(r"downloads/([0-9a-f]{32})", path)):
            return self._send(200, self.server.piece(match[1], self._offset(query)), "application/octet-stream")
        if self.command == "POST" and (match := re.fullmatch(r"exports/([\w-]{1,60})/pack", path)):
            self._body()
            return self._json(self.server.offer(forge.export_file(check_id(match[1], "export"))))
        if (self.command, path) == ("POST", "ticket"):
            self._body()
            return self._json({"address": self.server.single_use_address()})
        action, identifier = _route(self.command, path)
        return self._json(action(forge, identifier, query, self._body() if self.command == "POST" else None))


class Server(ThreadingHTTPServer):
    daemon_threads = True
    allow_reuse_address = os.name != "nt"  # on Windows it would let another program take the same port

    def __init__(self, forge: Forge, port: int):
        self.forge, self.key = forge, secrets.token_urlsafe(24)
        self._tickets: set[str] = set()
        self._offers, self._ready = threading.Lock(), []
        self._seats = threading.BoundedSemaphore(64)  # more simultaneous connections than any browser opens
        self.files = {"/" + p.relative_to(WEB).as_posix(): p for p in WEB.rglob("*") if p.is_file() and p.suffix in TYPES}
        super().__init__(("127.0.0.1", port), Handler)
        self._withdraw()
        for left in forge.space.path("cache").glob("upload-*"):  # files that a closed page never finished sending
            left.unlink(missing_ok=True)

    def server_bind(self) -> None:
        if os.name == "nt":
            self.socket.setsockopt(socket.SOL_SOCKET, socket.SO_EXCLUSIVEADDRUSE, 1)
        super().server_bind()

    @property
    def port(self) -> int:
        return self.server_address[1]

    @property
    def address(self) -> str:
        return f"http://127.0.0.1:{self.port}/#key={self.key}"

    def single_use_address(self) -> str:
        """For the command line of a browser, which other accounts of the computer can read: worthless once it was opened."""
        ticket = secrets.token_urlsafe(24)
        self._tickets.add(ticket)
        return f"http://127.0.0.1:{self.port}/#ticket={ticket}"

    def offer(self, file: Path) -> dict[str, Any]:
        """Prepare one file for a page, which then asks for its pieces. The four most recent offers stay available."""
        name = secrets.token_hex(16)
        target = self.forge.space.path("cache", f"download-{name}")
        with self._offers:
            os.replace(file, target)
            self._ready.append(target)
            while len(self._ready) > 4:
                self._ready.pop(0).unlink(missing_ok=True)
            return {"download": name, "size": target.stat().st_size, "piece": REQUEST_LIMIT}

    def piece(self, name: str, offset: int) -> bytes:
        with self._offers:
            try:
                with open(self.forge.space.path("cache", f"download-{name}"), "rb") as file:
                    file.seek(offset)
                    return file.read(REQUEST_LIMIT)
            except FileNotFoundError:
                raise ForgeError("not_found", "This download is no longer available.", "Start it again.", status=404) from None

    def _withdraw(self) -> None:
        for left in self.forge.space.path("cache").glob("download-*"):
            left.unlink(missing_ok=True)

    def redeem(self, ticket: Any) -> str:
        if not isinstance(ticket, str) or ticket not in self._tickets:
            raise ForgeError("key_needed", "This link was already used, or is not valid.", "Open Local AI Forge again from its launcher.", status=401)
        self._tickets.discard(ticket)
        return self.key

    def process_request(self, request: Any, client_address: Any) -> None:
        if self._seats.acquire(blocking=False):
            super().process_request(request, client_address)
        else:
            self.shutdown_request(request)

    def process_request_thread(self, request: Any, client_address: Any) -> None:
        try:
            super().process_request_thread(request, client_address)
        finally:
            self._seats.release()

    def handle_error(self, request: Any, client_address: Any) -> None:
        if not isinstance(sys.exception(), (ConnectionError, TimeoutError)):
            log.exception("connection failed")

    def announce(self) -> None:
        """Let a second launch find this one. The file is as private as the workspace itself."""
        path = self.forge.space.home / "server.json"
        fsio.write_json(path, {"address": self.address})  # the folder itself is closed to other accounts


def running_address(home: Path) -> tuple[str, str] | None:
    """A session that is already open and really answers: its permanent address, and one for a browser."""
    try:
        address = fsio.read_json(home / "server.json")["address"]
        parts = urlsplit(address)
        connection = http.client.HTTPConnection("127.0.0.1", parts.port, timeout=3)
        headers = {"X-Forge-Key": parts.fragment.removeprefix("key="), "Content-Type": "application/json"}
        connection.request("POST", "/api/v1/ticket", b"{}", headers)
        reply = connection.getresponse()
        once = json.loads(reply.read()).get("address")
        connection.close()
        return (address, once) if reply.status == 200 else None
    except (ForgeError, KeyError, OSError, ValueError, http.client.HTTPException):
        return None


def _open(forge: Forge, port: int) -> Server:
    if not 0 <= port <= 65535:
        raise ForgeError("invalid_port", f"{port} is not a port.", "Choose a number between 1024 and 65535.")
    if port:
        candidates = [port]
    else:
        candidates = [*range(PORT, PORT + 20), 0]
    for candidate in candidates:
        try:
            return Server(forge, candidate)
        except OSError:
            continue
    raise ForgeError("port_busy", f"The port {port} is already used by another program.", "Choose another one with --port.")


def serve(forge: Forge, port: int = 0, browser: bool = True) -> None:
    try:
        forge.jobs.start()
    except ForgeError as error:
        found = running_address(forge.space.home) if error.code == "already_running" else None
        if found is None:
            raise
        print(f"Local AI Forge is already open: {found[0]}")
        if browser:
            webbrowser.open(found[1])
        return
    server = _open(forge, port)
    server.announce()
    print(f"Local AI Forge: {server.address}\nOnly this computer can open it. Press Ctrl+C to stop.", flush=True)
    if browser:
        webbrowser.open(server.single_use_address())
    try:
        server.serve_forever(0.3)
    except KeyboardInterrupt:
        pass
    finally:
        server.server_close()
        (forge.space.home / "server.json").unlink(missing_ok=True)
        if left := [j for j in forge.jobs.detach().values() if j.poll() is None]:
            print(f"{len(left)} job continues in the background. Open Local AI Forge again to follow it.")
