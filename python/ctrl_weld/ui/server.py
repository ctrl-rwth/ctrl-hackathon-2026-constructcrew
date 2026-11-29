"""Tiny HTTP server for the operator UI (standard library only).

``GET /`` serves ``static/index.html``; ``GET /api/state`` returns
``get_state()`` as JSON; ``POST /api/<name>`` runs ``actions[name]()`` and
returns its dict as JSON. Runs in a background thread.
"""

from __future__ import annotations

import json
import threading
from collections.abc import Callable, Mapping
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from typing import Any

STATIC = Path(__file__).parent / "static"


class UiServer:
    def __init__(
        self,
        get_state: Callable[[], Mapping[str, Any]],
        actions: Mapping[str, Callable[[], Mapping[str, Any]]],
        host: str = "0.0.0.0",
        port: int = 8090,
    ) -> None:
        handler = _handler(get_state, actions)
        self.httpd = ThreadingHTTPServer((host, port), handler)
        self.port = self.httpd.server_address[1]
        self._thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def start(self) -> UiServer:
        self._thread.start()
        return self

    def stop(self) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


def _handler(get_state, actions) -> type[BaseHTTPRequestHandler]:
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
            self._send(code, json.dumps(data).encode(), "application/json")

        def do_GET(self) -> None:
            path = self.path.split("?")[0]
            if path in ("/", "/index.html"):
                self._send(
                    200,
                    (STATIC / "index.html").read_bytes(),
                    "text/html; charset=utf-8",
                )
            elif path == "/api/state":
                try:
                    self._json(200, get_state())
                except Exception as exc:  # noqa: BLE001 - shown in the page
                    self._json(500, {"error": str(exc)})
            else:
                self._json(404, {"error": "not found"})

        def do_POST(self) -> None:
            name = self.path.split("?")[0].removeprefix("/api/")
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
