"""RealSense D405 bring-up tool (pyrealsense2, no ROS).

    python -m ctrl_weld.camera.realsense list
    python -m ctrl_weld.camera.realsense snap [--out data/camera] [--frames 30]
    python -m ctrl_weld.camera.realsense view [--web-port 9090 --ws-port 9877]

``list`` prints connected RealSense devices (name, serial, firmware, USB type).
``snap`` streams colour (rgb8) + depth (z16) at the camera config's resolution and
rate, aligns depth to colour, measures the frame rate, compares the factory
intrinsics with ``configs/camera/<camera>.yaml``, and writes ``color.png``,
``depth_mm.png`` (uint16 mm), ``depth_vis.png`` and ``meta.json``.
``view`` streams the same into the Rerun web viewer (RGB, depth, 3D cloud).

Needs the host udev rules (``make camera-udev``) and the USB passthrough in
docker-compose.yml. Units: mm (depth images), m, px.
"""

from __future__ import annotations

import argparse
import sys
import time
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path
from typing import Any

import numpy as np

from ctrl_weld.camera.images import (
    Intrinsics,
    compare_intrinsics,
    depth_stats,
    depth_to_mm,
    save_snapshot,
)


def _rs() -> Any:
    try:
        import pyrealsense2 as rs
    except ImportError as exc:  # pragma: no cover - environment problem
        raise SystemExit(
            "pyrealsense2 is not installed; rebuild the image (make setup)"
        ) from exc
    return rs


def list_devices() -> list[dict[str, str]]:
    rs = _rs()
    out = []
    for dev in rs.context().query_devices():
        info = {}
        for key in (
            "name",
            "serial_number",
            "firmware_version",
            "usb_type_descriptor",
            "product_id",
        ):
            field = getattr(rs.camera_info, key)
            info[key] = dev.get_info(field) if dev.supports(field) else ""
        out.append(info)
    return out


def _intrinsics(rs_intr: Any) -> Intrinsics:
    return Intrinsics(
        rs_intr.width,
        rs_intr.height,
        rs_intr.fx,
        rs_intr.fy,
        rs_intr.ppx,
        rs_intr.ppy,
        str(rs_intr.model).split(".")[-1],
        tuple(float(c) for c in rs_intr.coeffs),
    )


class Stream:
    """Aligned colour + depth from one RealSense device."""

    def __init__(self, width: int, height: int, fps: int, serial: str = "") -> None:
        rs = _rs()
        self.rs = rs
        cfg = rs.config()
        if serial:
            cfg.enable_device(serial)
        cfg.enable_stream(rs.stream.color, width, height, rs.format.rgb8, fps)
        cfg.enable_stream(rs.stream.depth, width, height, rs.format.z16, fps)
        self.pipe = rs.pipeline()
        try:
            self.profile = self.pipe.start(cfg)
        except RuntimeError as exc:
            raise SystemExit(
                f"could not start {width}x{height}@{fps} colour+depth: {exc}\n"
                "Is the camera connected (USB 3), are the udev rules installed "
                "(make camera-udev) and is no other process using it?"
            ) from exc
        dev = self.profile.get_device()
        self.device = dev.get_info(rs.camera_info.name)
        self.serial = dev.get_info(rs.camera_info.serial_number)
        self.usb = (
            dev.get_info(rs.camera_info.usb_type_descriptor)
            if dev.supports(rs.camera_info.usb_type_descriptor)
            else ""
        )
        self.depth_unit_m = float(dev.first_depth_sensor().get_depth_scale())
        self.align = rs.align(rs.stream.color)
        self.intrinsics: Intrinsics | None = None

    def read(self, timeout_ms: int = 5000) -> tuple[np.ndarray, np.ndarray, float]:
        """(rgb uint8 HxWx3, depth uint16 mm aligned to colour, timestamp s)."""
        frames = self.align.process(self.pipe.wait_for_frames(timeout_ms))
        color, depth = frames.get_color_frame(), frames.get_depth_frame()
        if self.intrinsics is None:
            self.intrinsics = _intrinsics(
                color.profile.as_video_stream_profile().get_intrinsics()
            )
        rgb = np.asanyarray(color.get_data()).copy()
        depth_mm = depth_to_mm(np.asanyarray(depth.get_data()), self.depth_unit_m)
        return rgb, depth_mm, frames.get_timestamp() / 1000.0

    def close(self) -> None:
        self.pipe.stop()


def _nominal(camera: str) -> tuple[Any, Intrinsics]:
    from ctrl_weld.hardware import load_camera_config

    cam = load_camera_config(camera)
    c = cam.color
    return cam, Intrinsics(c.width, c.height, c.fx, c.fy, c.cx, c.cy)


def snap(camera: str, out: Path, frames: int, serial: str) -> int:
    cam, nominal = _nominal(camera)
    s = Stream(cam.color.width, cam.color.height, int(cam.color.rate_hz), serial)
    try:
        stamps = []
        for _ in range(frames):  # warm-up: auto exposure settles
            rgb, depth_mm, t = s.read()
            stamps.append(t)
    finally:
        s.close()
    fps = (
        (len(stamps) - 1) / (stamps[-1] - stamps[0])
        if len(stamps) > 1
        else float("nan")
    )
    assert s.intrinsics is not None
    diff = compare_intrinsics(s.intrinsics, nominal)
    stats = depth_stats(depth_mm)
    out_dir = out / datetime.now().strftime("%Y%m%d_%H%M%S")
    meta = {
        "device": s.device,
        "serial": s.serial,
        "usb": s.usb,
        "depth_unit_m": s.depth_unit_m,
        "fps_measured": fps,
        "intrinsics": s.intrinsics,
        "intrinsics_vs_config": diff,
        "config": camera,
    }
    paths = save_snapshot(out_dir, rgb, depth_mm, meta)
    print(f"{s.device} serial {s.serial} USB {s.usb or '?'}")
    if s.usb and not s.usb.startswith("3"):
        print("WARNING: not on USB 3: resolution / frame rate are limited")
    i = s.intrinsics
    print(
        f"colour {i.width}x{i.height} fx={i.fx:.1f} fy={i.fy:.1f} cx={i.cx:.1f} cy={i.cy:.1f} "
        f"({i.model}); config fx off by {diff['fx_rel'] * 100:+.1f} %, "
        f"cx {diff['cx_px']:+.1f} px, cy {diff['cy_px']:+.1f} px"
    )
    print(
        f"rgb mean {rgb.mean(axis=(0, 1)).round(1).tolist()}; depth unit {s.depth_unit_m * 1000:g} mm; "
        f"valid {stats.valid_fraction * 100:.0f} %, median {stats.median_mm:.0f} mm "
        f"(p5 {stats.p05_mm:.0f}, p95 {stats.p95_mm:.0f}); {fps:.1f} fps"
    )
    print("wrote " + ", ".join(str(p) for p in paths))
    return 0


def view(camera: str, serial: str, web_port: int, ws_port: int, seconds: float) -> int:
    import rerun as rr
    import rerun.blueprint as rrb

    from ctrl_weld.viz.session import start

    cam, _ = _nominal(camera)
    s = Stream(cam.color.width, cam.color.height, int(cam.color.rate_hz), serial)
    bp = rrb.Blueprint(
        rrb.Horizontal(
            rrb.Vertical(
                rrb.Spatial2DView(origin="camera/image", contents="camera/image/rgb"),
                rrb.Spatial2DView(origin="camera/image", contents="camera/image/depth"),
            ),
            rrb.Spatial3DView(origin="/"),
        )
    )
    start(
        "ctrl_weld_realsense", "web", blueprint=bp, web_port=web_port, ws_port=ws_port
    )
    print(
        f"Rerun web viewer: http://localhost:{web_port}/?url=ws://localhost:{ws_port}"
    )
    rr.log("/", rr.ViewCoordinates.RIGHT_HAND_Z_UP, static=True)
    t0 = time.monotonic()
    n = 0
    try:
        while seconds <= 0 or time.monotonic() - t0 < seconds:
            rgb, depth_mm, t = s.read()
            if n == 0:
                assert s.intrinsics is not None
                i = s.intrinsics
                rr.log(
                    "camera/image",
                    rr.Pinhole(
                        image_from_camera=i.K,
                        width=i.width,
                        height=i.height,
                        camera_xyz=rr.ViewCoordinates.RDF,
                    ),
                    static=True,
                )
            rr.set_time_seconds("camera_time", t)
            rr.log("camera/image/rgb", rr.Image(rgb))
            rr.log("camera/image/depth", rr.DepthImage(depth_mm, meter=1000.0))
            n += 1
            if n % 30 == 0:
                st = depth_stats(depth_mm)
                print(
                    f"{n} frames, depth valid {st.valid_fraction * 100:.0f} %, median {st.median_mm:.0f} mm"
                )
    except KeyboardInterrupt:
        pass
    finally:
        s.close()
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m ctrl_weld.camera.realsense",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="cmd", required=True)
    sub.add_parser("list", help="list connected RealSense devices")
    for name in ("snap", "view"):
        p = sub.add_parser(name)
        p.add_argument(
            "--camera", default="d405", help="configs/camera name (resolution, rate, K)"
        )
        p.add_argument(
            "--serial", default="", help="device serial (default: first device)"
        )
        if name == "snap":
            p.add_argument("--out", type=Path, default=Path("data/camera"))
            p.add_argument(
                "--frames",
                type=int,
                default=30,
                help="frames to stream (last one is saved)",
            )
        else:
            p.add_argument("--web-port", type=int, default=9090)
            p.add_argument("--ws-port", type=int, default=9877)
            p.add_argument(
                "--seconds", type=float, default=0.0, help="0 = until Ctrl-C"
            )
    ns = parser.parse_args(argv)
    if ns.cmd == "list":
        devices = list_devices()
        if not devices:
            print(
                "no RealSense device found (USB connected? udev rules: make camera-udev)"
            )
            return 1
        for d in devices:
            print(
                f"{d['name']}  serial {d['serial_number']}  fw {d['firmware_version']}  "
                f"USB {d['usb_type_descriptor'] or '?'}  pid {d['product_id']}"
            )
        return 0
    if ns.cmd == "snap":
        return snap(ns.camera, ns.out, max(ns.frames, 1), ns.serial)
    return view(ns.camera, ns.serial, ns.web_port, ns.ws_port, ns.seconds)


if __name__ == "__main__":
    sys.exit(main())
