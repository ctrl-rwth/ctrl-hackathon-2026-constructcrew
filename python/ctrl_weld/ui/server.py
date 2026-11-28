"""Local web server for the worker workflow UI (stdlib only, no framework).

Routes (``docs/web_ui.md`` §7). JSON in and out; errors are
``{"error": "<i18n key>", "detail": "..."}`` with 400 (bad input) or 409
(command not allowed in this state).

    GET  /                      page;  /static/*  /i18n/<lang>.json
    GET  /api/status            state + robot status
    GET  /api/view              full compact view (state, report, crossings)
    GET  /api/events            server-sent events: "view" on every change
    GET  /api/geometry          bars + crossing points of the loaded cage (cage frame, m)
    POST /api/job/preview       IFC body (?filename=) or JSON {"cage": ...}; ?faces=top
    POST /api/job               same + ?scenario=A
    POST /api/localize | /api/start | /api/pause | /api/stop | /api/hand_over
    POST /api/crossings/<id>/tied
    POST /api/crossings/tied    all "tie by hand" crossings at once
    GET  /camera.mjpg           MJPEG stream of the wrist camera
    GET  /config.json           UI settings

Binds to 127.0.0.1 by default: the browser runs on the same PC (demo only).
"""

from __future__ import annotations

import json
import mimetypes
import re
import threading
import time
from http import HTTPStatus
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlparse

from ctrl_weld.ui.backend import Backend, BadRequest, CommandRejected

STATIC = Path(__file__).parent / "static"
I18N = Path(__file__).parent / "i18n"
MAX_UPLOAD = 50 * 1024 * 1024  # [bytes]


def _faces(q: dict[str, list[str]]) -> list[str]:
    raw = q.get("faces", [""])[0]
    return [f for f in raw.split(",") if f]


class UiServer(ThreadingHTTPServer):
    daemon_threads = True

    def __init__(
        self, backend: Backend, host: str, port: int, settings: dict[str, Any]
    ):
        self.backend = backend
        self.settings = settings
        self.stopping = threading.Event()
        super().__init__((host, port), Handler)

    def shutdown(self) -> None:
        self.stopping.set()
        super().shutdown()


class Handler(BaseHTTPRequestHandler):
    server: UiServer
    protocol_version = "HTTP/1.1"

    def log_message(self, fmt: str, *args: Any) -> None:  # quiet
        pass

    # ------------------------------------------------------------ helpers
    def _send(self, code: int, body: bytes, ctype: str, extra: dict[str, str] | None = None) -> None:  # fmt: skip
        self.send_response(code)
        self.send_header("Content-Type", ctype)
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Cache-Control", "no-store")
        for k, v in (extra or {}).items():
            self.send_header(k, v)
        self.end_headers()
        self.wfile.write(body)

    def _json(self, obj: Any, code: int = 200) -> None:
        self._send(code, json.dumps(obj).encode(), "application/json")

    def _error(self, code: int, key: str, detail: str = "") -> None:
        self._json({"error": key, "detail": detail}, code)

    def _body(self) -> bytes:
        n = int(self.headers.get("Content-Length") or 0)
        if n > MAX_UPLOAD:
            raise BadRequest("upload.too_large")
        return self.rfile.read(n) if n else b""

    def _file(self, path: Path) -> None:
        if not path.is_file():
            self._error(404, "not_found", self.path)
            return
        ctype = mimetypes.guess_type(path.name)[0] or "application/octet-stream"
        if path.suffix == ".js":
            ctype = "text/javascript"
        self._send(200, path.read_bytes(), f"{ctype}; charset=utf-8")

    # ------------------------------------------------------------ GET
    def do_GET(self) -> None:
        url = urlparse(self.path)
        p, b = url.path, self.server.backend
        if p in ("/", "/index.html"):
            self._file(STATIC / "index.html")
        elif p.startswith("/static/") and ".." not in p:
            self._file(STATIC / p[len("/static/") :])
        elif m := re.fullmatch(r"/i18n/([a-z]{2})\.json", p):
            self._file(I18N / f"{m[1]}.json")
        elif p == "/config.json":
            self._json(self.server.settings)
        elif p == "/api/status":
            self._json(b.status())
        elif p == "/api/view":
            self._json(b.view())
        elif p == "/api/geometry":
            self._json(b.geometry())
        elif p == "/api/events":
            self._events()
        elif p == "/camera.mjpg":
            self._mjpeg()
        else:
            self._error(404, "not_found", p)

    def _events(self) -> None:
        b = self.server.backend
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        version = -1
        min_dt = float(self.server.settings.get("events_min_interval", 0.2))
        try:
            while not self.server.stopping.is_set():
                new, view = b.wait_view(version, timeout=10.0)
                if new == version:
                    self.wfile.write(b": keepalive\n\n")
                else:
                    version = new
                    data = json.dumps({**view, "status": b.status()})
                    self.wfile.write(f"event: view\ndata: {data}\n\n".encode())
                self.wfile.flush()
                time.sleep(min_dt)  # coalesce bursts of changes
        except (BrokenPipeError, ConnectionResetError):
            pass

    def _mjpeg(self) -> None:
        b = self.server.backend
        fps = float(self.server.settings.get("camera_fps", 5.0))
        self.send_response(200)
        self.send_header("Content-Type", "multipart/x-mixed-replace; boundary=frame")
        self.send_header("Cache-Control", "no-store")
        self.send_header("Connection", "close")
        self.end_headers()
        self.close_connection = True
        try:
            while not self.server.stopping.is_set():
                jpg = b.camera_jpeg()
                if jpg:
                    self.wfile.write(
                        b"--frame\r\nContent-Type: image/jpeg\r\n"
                        + f"Content-Length: {len(jpg)}\r\n\r\n".encode()
                        + jpg
                        + b"\r\n"
                    )
                    self.wfile.flush()
                time.sleep(1.0 / max(fps, 0.5))
        except (BrokenPipeError, ConnectionResetError):
            pass

    # ------------------------------------------------------------ POST
    def do_POST(self) -> None:
        url = urlparse(self.path)
        q = parse_qs(url.query)
        p, b = url.path, self.server.backend
        try:
            body = self._body()
            if p in ("/api/job", "/api/job/preview"):
                src = self._job_source(body, q)
                if p == "/api/job/preview":
                    self._json(b.preview(**src, faces=_faces(q)))
                else:
                    scen = q.get("scenario", [None])[0]
                    self._json(b.load(**src, scenario=scen, faces=_faces(q)))
            elif p in ("/api/localize", "/api/pause", "/api/stop", "/api/hand_over"):
                b.command(p.rsplit("/", 1)[1])
                self._json({"ok": True})
            elif p == "/api/start":
                data = json.loads(body or b"{}")
                region = data.get("region") if isinstance(data, dict) else None
                b.command("start", region=region)
                self._json({"ok": True})
            elif p == "/api/crossings/tied":
                b.command("mark_all_tied")
                self._json({"ok": True})
            elif m := re.fullmatch(r"/api/crossings/(\d+)/tied", p):
                b.command("mark_tied", crossing_id=int(m[1]))
                self._json({"ok": True})
            else:
                self._error(404, "not_found", p)
        except CommandRejected as exc:
            self._error(HTTPStatus.CONFLICT, "command.rejected", str(exc))
        except BadRequest as exc:
            key, _, detail = str(exc).partition(": ")
            self._error(HTTPStatus.BAD_REQUEST, key, detail)
        except json.JSONDecodeError as exc:
            self._error(HTTPStatus.BAD_REQUEST, "request.bad_json", str(exc))

    def _job_source(self, body: bytes, q: dict[str, list[str]]) -> dict[str, Any]:
        if self.headers.get("Content-Type", "").startswith("application/json"):
            data = json.loads(body or b"{}")
            return {"cage": str(data.get("cage") or "")}
        return {"ifc": body, "filename": q.get("filename", ["cage.ifc"])[0]}


def serve(backend: Backend, *, host: str = "127.0.0.1", port: int = 8080, settings: dict[str, Any] | None = None) -> UiServer:  # fmt: skip
    """Start the server in a daemon thread and return it (``.shutdown()`` to stop)."""
    srv = UiServer(backend, host, port, settings or {})
    threading.Thread(target=srv.serve_forever, name="ui-http", daemon=True).start()
    return srv


__all__ = ["UiServer", "serve"]
