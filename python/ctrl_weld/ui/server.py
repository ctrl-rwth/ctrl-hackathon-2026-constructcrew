"""Tiny HTTP server for the operator UI (standard library only).

``GET /`` serves ``static/index.html``; ``GET /api/state`` returns
``get_state()`` as JSON and ``GET /api/<name>`` ``getters[name]()``;
``POST /api/<name>`` runs ``actions[name]()``; ``POST /api/upload/<name>?filename=f``
runs ``uploads[name](body, f)``. Every answer is JSON. Runs in a background
thread.
"""

from __future__ import annotations

import json
import math
import threading
from collections.abc import Callable, Mapping
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any
from urllib.parse import parse_qs, urlsplit

STATIC = Path(__file__).parent / "static"


class UiServer:
    def __init__(
        self,
        get_state: Callable[[], Mapping[str, Any]],
        actions: Mapping[str, Callable[[], Mapping[str, Any]]],
        host: str = "0.0.0.0",
        port: int = 8090,
        getters: Mapping[str, Callable[[], Any]] | None = None,
        uploads: Mapping[str, Callable[[bytes, str], Mapping[str, Any]]] | None = None,
    ) -> None:
        handler = _handler(get_state, actions, getters or {}, uploads or {})
        self.httpd = ThreadingHTTPServer((host, port), handler)
        self.port = self.httpd.server_address[1]
        self._thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def start(self) -> UiServer:
        self._thread.start()
        return self

    def stop(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


MAX_UPLOAD = 64 * 1024 * 1024  # bytes


def _finite(x: Any) -> Any:
    """inf / nan -> None: browsers reject ``Infinity`` in JSON (an assisted
    localization has margin inf)."""
    if isinstance(x, float) and not math.isfinite(x):
        return None
    if isinstance(x, dict):
        return {k: _finite(v) for k, v in x.items()}
    if isinstance(x, list | tuple):
        return [_finite(v) for v in x]
    return x


def _handler(get_state, actions, getters, uploads) -> type[BaseHTTPRequestHandler]:
    class Handler(BaseHTTPRequestHandler):
        def log_message(self, *_args: Any) -> None:  # quiet
            pass

        def _send(self, code: int, body: bytes, ctype: str) -> None:
            self.send_response(code)
            self.send_header("Content-Type", ctype)
            self.send_header("Cache-Control", "no-store")
            self.send_header("Content-Length", str(len(body)))
            self.end_headers()
            self.wfile.write(body)

        def _json(self, code: int, data: Any) -> None:
            body = json.dumps(_finite(data), allow_nan=False).encode()
            self._send(code, body, "application/json")

        def do_GET(self) -> None:
            path = self.path.split("?")[0]
            if path in ("/", "/index.html"):
                self._send(
                    200,
                    (STATIC / "index.html").read_bytes(),
                    "text/html; charset=utf-8",
                )
            elif path.startswith("/api/"):
                name = path.removeprefix("/api/")
                fn = get_state if name == "state" else getters.get(name)
                if fn is None:
                    self._json(404, {"error": "not found"})
                    return
                try:
                    self._json(200, fn())
                except Exception as exc:  # noqa: BLE001 - shown in the page
                    self._json(500, {"error": str(exc)})
            else:
                self._json(404, {"error": "not found"})

        def do_POST(self) -> None:
            url = urlsplit(self.path)
            if url.path.startswith("/api/upload/"):
                fn = uploads.get(url.path.removeprefix("/api/upload/"))
                n = int(self.headers.get("Content-Length") or 0)
                if fn is None or n <= 0 or n > MAX_UPLOAD:
                    self._json(400, {"ok": False, "message": "bad upload"})
                    return
                body = self.rfile.read(n)
                fname = parse_qs(url.query).get("filename", ["upload"])[0]
                try:
                    self._json(200, dict(fn(body, fname)))
                except Exception as exc:  # noqa: BLE001 - shown in the page
                    self._json(200, {"ok": False, "message": str(exc)})
                return
            name = url.path.removeprefix("/api/")
            fn = actions.get(name)
            if fn is None:
                self._json(404, {"error": f"no action {name!r}"})
                return
            try:
                self._json(200, dict(fn()))
            except Exception as exc:  # noqa: BLE001 - shown in the page
                self._json(500, {"ok": False, "message": str(exc)})

    return Handler


__all__ = ["UiServer"]
