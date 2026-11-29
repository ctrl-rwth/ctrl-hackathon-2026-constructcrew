"""Start a Rerun 0.22 recording with a sink and the twin's default blueprint.

Modes (``start(app_id, mode)``):

- ``web``: serve the web viewer from this process (``rr.serve_web``). With
  host networking open ``http://localhost:<web_port>/?url=ws://localhost:<ws_port>``
  in a browser on the host (defaults 9090 / 9877). The process must stay alive
  (see :func:`wait_forever`).
- ``spawn``: start the native ``rerun`` viewer (needs X11 in the container:
  ``DISPLAY`` set, ``/tmp/.X11-unix`` mounted, ``xhost +local:`` on the host).
- ``save:<path.rrd>``: write an ``.rrd`` file (open with a 0.22.1 viewer).
- ``connect`` / ``connect:<host:port>``: stream to a running viewer over TCP
  (default ``127.0.0.1:9876``, e.g. ``rerun`` started on the host).

Rerun 0.22 has one sink per recording stream, so ``web`` does not also write
an ``.rrd``; run a second ``save:`` session for that.
"""

from __future__ import annotations

import signal
import time
from pathlib import Path

import rerun as rr
import rerun.blueprint as rrb

from ctrl_weld.viz.scene import CAMERA_IMAGE, METRICS, PLAN_GHOST, WORLD

DEFAULT_WEB_PORT = 9090  # HTTP: web viewer
DEFAULT_WS_PORT = 9877  # WebSocket: log stream
DEFAULT_TCP_ADDR = "127.0.0.1:9876"  # native viewer


def default_blueprint(
    world: str = WORLD, camera_image: str = CAMERA_IMAGE, metrics: str = METRICS
) -> rrb.Blueprint:
    """3D twin view (left, 60 %), wrist camera colour above depth (right,
    40 %). No metrics plots (still logged under ``metrics``); timeline panel
    hidden (toggle it in the viewer's top-right corner)."""
    return rrb.Blueprint(
        rrb.Horizontal(
            # The planned-pose ghost robot is logged but left out of the view
            # (operator 2026-11-29); in the viewer: right-click
            # world/plan_ghost in the streams panel, "Add to view".
            rrb.Spatial3DView(
                origin=world,
                contents=["$origin/**", f"- {PLAN_GHOST}/**"],
                name="Digital twin",
            ),
            rrb.Vertical(
                rrb.Spatial2DView(
                    origin=camera_image,
                    contents=f"{camera_image}/rgb",
                    name="Wrist camera",
                ),
                rrb.Spatial2DView(
                    origin=camera_image,
                    contents=f"{camera_image}/depth",
                    name="Depth",
                ),
                row_shares=[1, 1],
            ),
            column_shares=[3, 2],
        ),
        rrb.BlueprintPanel(state="collapsed"),
        rrb.SelectionPanel(state="collapsed"),
        rrb.TimePanel(state="hidden"),
    )


def web_url(web_port: int = DEFAULT_WEB_PORT, ws_port: int = DEFAULT_WS_PORT) -> str:
    return f"http://localhost:{web_port}/?url=ws://localhost:{ws_port}"


def start(
    app_id: str = "ctrl_weld_twin",
    mode: str = "web",
    *,
    blueprint: rrb.Blueprint | None = None,
    web_port: int = DEFAULT_WEB_PORT,
    ws_port: int = DEFAULT_WS_PORT,
    server_memory_limit: str = "2GB",
    recording_id: str | None = None,
    make_default: bool = True,
) -> rr.RecordingStream:
    """Create a recording stream, attach the sink for ``mode`` and send a blueprint.

    Returns the stream; with ``make_default`` it is also the global default, so
    ``ctrl_weld.viz`` functions work without passing ``recording``.
    """
    bp = blueprint if blueprint is not None else default_blueprint()
    rec = rr.new_recording(app_id, recording_id=recording_id, make_default=make_default)
    if mode == "web":
        rr.serve_web(
            open_browser=False,
            web_port=web_port,
            ws_port=ws_port,
            default_blueprint=bp,
            recording=rec,
            server_memory_limit=server_memory_limit,
        )
        print(
            f"[ctrl_weld.viz] Rerun web viewer: {web_url(web_port, ws_port)}",
            flush=True,
        )
    elif mode == "spawn":
        rr.spawn(default_blueprint=bp, recording=rec)
    elif mode.startswith("save:"):
        path = Path(mode[len("save:") :])
        if not path.name:
            raise ValueError("save mode needs a path: save:<file.rrd>")
        path.parent.mkdir(parents=True, exist_ok=True)
        rr.save(path, default_blueprint=bp, recording=rec)
        print(f"[ctrl_weld.viz] recording to {path}", flush=True)
    elif mode == "connect" or mode.startswith("connect:"):
        addr = mode.partition(":")[2] or DEFAULT_TCP_ADDR
        rr.connect_tcp(addr, default_blueprint=bp, recording=rec)
    else:
        raise ValueError(
            f"unknown mode {mode!r}: use web, spawn, save:<path.rrd> or connect[:addr]"
        )
    return rec


def finish(rec: rr.RecordingStream, mode: str, *, block: bool = True) -> None:
    """Flush; finalise ``save:`` files; in ``web`` mode (``block``) serve until Ctrl-C."""
    rec.flush()
    if mode == "web":
        if block:
            wait_forever()
    elif mode.startswith("save:"):
        rr.disconnect(recording=rec)  # closes and finalises the file


def wait_forever() -> None:
    """Block until Ctrl-C or SIGTERM (the web viewer lives as long as this process)."""
    print("[ctrl_weld.viz] serving; Ctrl-C to stop", flush=True)

    def _stop(signum: int, frame: object) -> None:
        raise KeyboardInterrupt

    signal.signal(signal.SIGTERM, _stop)
    try:
        while True:
            time.sleep(1.0)
    except KeyboardInterrupt:
        pass
