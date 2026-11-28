"""Run the UI without ROS: ``python -m ctrl_weld.ui --fake`` (``make ui-fake``).

The FakeCell "localizes" to the cage's config placement, takes
``fake.move_time`` per crossing, treats crossings beyond ``fake.reach`` from
the robot base as out of reach and reports a contact every
``fake.contact_every`` crossings, so every UI state can be exercised.
"""

from __future__ import annotations

import argparse
import signal
import threading

import numpy as np

from ctrl_weld.cage.generator import generate_from_config
from ctrl_weld.config import load_config
from ctrl_weld.job.executor import ALLOWED, Executor, FakeCell
from ctrl_weld.job.params import JobParams
from ctrl_weld.ui.backend import Backend
from ctrl_weld.ui.server import serve


def settings(cfg: dict, params: JobParams, *, twin: bool, mode: str) -> dict:
    return {
        "allowed": {s.value: sorted(c) for s, c in ALLOWED.items()},
        "language": cfg.get("language", "en"),
        "camera_fps": cfg.get("camera_fps", 5.0),
        "events_min_interval": cfg.get("events_min_interval", 0.2),
        "twin_url": cfg.get("twin_url") if twin else None,
        "default_cage": cfg.get("default_cage", "st1000_ifc"),
        "default_scenario": params.scenario,
        "confirm_start": bool(cfg.get("confirm_start")) or mode == "REAL",
        "mode": mode,
    }


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument(
        "--fake", action="store_true", required=True, help="robot-free FakeCell"
    )
    ap.add_argument("--config", default="default", help="configs/ui/<name>.yaml")
    ap.add_argument("--params", default="default", help="configs/job/<name>.yaml")
    ap.add_argument("--port", type=int, default=None)
    ap.add_argument("--twin", action="store_true", help="show the 3D twin tab")
    args = ap.parse_args(argv)
    cfg = load_config("ui", args.config)
    params = JobParams.load(args.params)
    fake = cfg.get("fake", {})
    T = np.asarray(
        generate_from_config(cfg.get("default_cage", "st1000_ifc"), 0).T_world_cage
    )
    cell = FakeCell(
        T,
        reach=float(fake.get("reach", 1.25)),
        move_time=float(fake.get("move_time", 1.5)),
        localize_time=float(fake.get("localize_time", 2.0)),
        contact_every=int(fake.get("contact_every", 0)),
    )
    ex = Executor(cell)
    backend = Backend(
        ex,
        params=params,
        cage_template=cfg.get("default_cage", "st1000_ifc"),
        mode="FAKE",
    )
    ex.start_thread()
    port = args.port or int(cfg.get("port", 8080))
    srv = serve(
        backend,
        host=cfg.get("host", "127.0.0.1"),
        port=port,
        settings=settings(cfg, params, twin=args.twin, mode="FAKE"),
    )
    print(f"[ctrl_weld.ui] FAKE robot. Open http://localhost:{port}", flush=True)
    stop = threading.Event()
    signal.signal(signal.SIGTERM, lambda *_: stop.set())
    try:
        stop.wait()
    except KeyboardInterrupt:
        pass
    srv.shutdown()
    ex.shutdown()
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
