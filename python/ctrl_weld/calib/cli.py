"""Hand-eye calibration of the wrist D405: capture views, solve, apply.

    python -m ctrl_weld.calib.cli capture --session s1     # live preview + capture
    python -m ctrl_weld.calib.cli detect data/calib/s1/view_000_color.png
    python -m ctrl_weld.calib.cli solve data/calib/s1 [--apply]

capture: streams the D405, detects the checkerboard in every frame and shows it
in the Rerun web viewer (http://localhost:9090/?url=ws://localhost:9877). Jog the
robot to a pose with the whole board in view and press Enter. The robot pose
(tool0 in wobj0, plus joints) is read from the controller over RWS once the
robot stands still (configs/robot real.rws_ip). Without RWS (--no-rws or not
reachable) type it from the FlexPendant (tool0 / wobj0):

    p x y z q1 q2 q3 q4        (mm, quaternion w x y z)  and/or
    j j1 j2 j3 j4 j5 j6        (deg), e.g.  "p 600 0 450 0 0 1 0; j 0 20 30 0 40 0"

Each view saves the colour image, depth, corners, board pose and robot pose to
data/calib/<session>/view_NNN.json. Commands at the prompt: Enter = capture,
`u` = undo last view, `q` = quit.

solve: runs ctrl_weld.calib.handeye on all views, prints the quality numbers,
writes result.yaml next to the views; --apply writes the camera mount
(camera_link in tool0) into configs/camera/<camera>.yaml.
"""

from __future__ import annotations

import argparse
import json
import re
import sys
import threading
import time
from collections.abc import Sequence
from datetime import datetime
from pathlib import Path

import numpy as np
import yaml

from ctrl_weld.calib.board import Board, Detection, detect, load_board
from ctrl_weld.calib.poses import FlangeFK, FlangePose, parse_pose
from ctrl_weld.robot.rws import RwsError

CALIB_ROOT = Path("data/calib")


# --------------------------------------------------------------------------- views
def save_view(
    session: Path,
    index: int,
    rgb: np.ndarray,
    depth_mm: np.ndarray | None,
    det: Detection,
    pose: FlangePose,
    K: np.ndarray,
    dist: list[float],
    board: Board,
) -> Path:
    import cv2

    session.mkdir(parents=True, exist_ok=True)
    stem = f"view_{index:03d}"
    cv2.imwrite(
        str(session / f"{stem}_color.png"), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR)
    )
    if depth_mm is not None:
        cv2.imwrite(str(session / f"{stem}_depth_mm.png"), depth_mm.astype(np.uint16))
    data = {
        "index": index,
        "time": datetime.now().isoformat(timespec="seconds"),
        "K": K.tolist(),
        "dist": list(dist),
        "board": {"cols": board.cols, "rows": board.rows, "square": board.square},
        "corners": det.corners.tolist(),
        "T_cam_board": det.T_cam_board.tolist(),
        "pnp_rms_px": det.rms_px,
        "pose": pose.to_dict(),
    }
    path = session / f"{stem}.json"
    path.write_text(json.dumps(data, indent=1) + "\n")
    return path


def load_views(session: Path) -> list[dict]:
    views = [json.loads(p.read_text()) for p in sorted(session.glob("view_*.json"))]
    if not views:
        raise SystemExit(f"no view_*.json in {session}")
    return views


# --------------------------------------------------------------------------- capture
class _Live:
    """Background thread: latest frame + detection, logged to Rerun."""

    def __init__(self, stream, board: Board, K: np.ndarray, dist: np.ndarray) -> None:
        self.stream, self.board, self.K, self.dist = stream, board, K, dist
        self.lock = threading.Lock()
        self.latest: tuple[np.ndarray, np.ndarray, Detection | None] | None = None
        self.stop = threading.Event()
        self.thread = threading.Thread(target=self._run, daemon=True)

    def _run(self) -> None:
        import rerun as rr

        while not self.stop.is_set():
            rgb, depth_mm, t = self.stream.read()
            det = detect(rgb, self.board, self.K, self.dist)
            with self.lock:
                self.latest = (rgb, depth_mm, det)
            rr.set_time_seconds("camera_time", t)
            rr.log("camera/image/rgb", rr.Image(rgb))
            if det is None:
                rr.log("camera/image/corners", rr.Clear(recursive=False))
                rr.log("status", rr.TextLog("board NOT found", level="WARN"))
            else:
                rr.log(
                    "camera/image/corners",
                    rr.Points2D(det.corners, radii=3, colors=[0, 220, 0]),
                )
                rr.log(
                    "status",
                    rr.TextLog(
                        f"board at {det.distance_m * 1000:.0f} mm, PnP {det.rms_px:.2f} px"
                    ),
                )

    def grab(self) -> tuple[np.ndarray, np.ndarray, Detection | None] | None:
        with self.lock:
            return self.latest


def capture(args: argparse.Namespace) -> int:
    import rerun as rr
    import rerun.blueprint as rrb

    from ctrl_weld.camera.realsense import Stream
    from ctrl_weld.hardware import load_camera_config
    from ctrl_weld.viz.session import start

    board = load_board(args.board)
    cam = load_camera_config(args.camera)
    session = CALIB_ROOT / (args.session or datetime.now().strftime("%Y%m%d_%H%M%S"))
    stream = Stream(
        cam.color.width, cam.color.height, int(cam.color.rate_hz), args.serial
    )
    stream.read()  # fills intrinsics
    intr = stream.intrinsics
    assert intr is not None
    K = intr.K
    # D4xx colour streams report (inverse_)brown_conrady; OpenCV's model matches
    # brown_conrady. Others (usually all-zero coefficients) are ignored.
    dist = np.array(intr.coeffs) if intr.model == "brown_conrady" else np.zeros(5)
    if intr.model != "brown_conrady" and any(abs(c) > 1e-6 for c in intr.coeffs):
        print(f"WARNING: distortion model {intr.model} {intr.coeffs} is ignored")
    start(
        "ctrl_weld_calib",
        "web",
        blueprint=rrb.Blueprint(
            rrb.Horizontal(
                rrb.Spatial2DView(origin="camera/image"),
                rrb.TextLogView(origin="status"),
                column_shares=[3, 1],
            )
        ),
        web_port=args.web_port,
        ws_port=args.ws_port,
    )
    print(
        f"Rerun web viewer: http://localhost:{args.web_port}/?url=ws://localhost:{args.ws_port}"
    )
    print(
        f"board {board.cols}x{board.rows} inner corners, {board.square * 1000:g} mm; K fx={K[0, 0]:.1f}"
    )
    print(f"saving to {session}/")
    fk = None
    rws = None
    if args.rws:
        from ctrl_weld.robot.rws import RwsClient

        rws = RwsClient.from_robot_config(args.robot)
        try:
            st = rws.state()
            print(f"RWS connected ({rws.base}): robot poses are read automatically")
            print(f"  joints {[round(j, 2) for j in st.joints_deg]} deg")
        except RwsError as exc:
            print(f"RWS not available ({exc}); type poses by hand")
            rws = None
    live = _Live(stream, board, K, dist)
    live.thread.start()
    index = len(list(session.glob("view_*.json"))) if session.exists() else 0
    try:
        while True:
            cmd = (
                input(f"[{index} views] Enter = capture, u = undo, q = quit > ")
                .strip()
                .lower()
            )
            if cmd == "q":
                break
            if cmd == "u":
                if index == 0:
                    continue
                index -= 1
                for p in session.glob(f"view_{index:03d}*"):
                    p.unlink()
                print(f"removed view {index}")
                continue
            auto = None
            if rws is not None:
                # Wait until the robot stands still, then read its pose, then take
                # a frame that is guaranteed to be newer than the pose read.
                try:
                    st = rws.stationary_state()
                    auto = st.pose_line()
                    time.sleep(0.15)  # a few camera frames after the robot stopped
                except RwsError as exc:
                    print(f"  RWS: {exc}; type the pose instead")
            got = live.grab()
            if got is None or got[2] is None:
                print("board not detected in the current frame; not captured")
                continue
            rgb, depth_mm, det = got
            while True:
                if auto is not None:
                    fk = fk or FlangeFK(args.robot)
                    pose = parse_pose(auto, fk)
                    t = pose.robtarget
                    print(
                        f"  RWS pose: x {t[0]:.2f} y {t[1]:.2f} z {t[2]:.2f} mm, q {t[3:]}"
                    )
                    break
                line = input(
                    "  robot pose (p x y z q1 q2 q3 q4 [mm, wxyz]; j j1..j6 [deg]): "
                )
                try:
                    if line.lower().lstrip().startswith("j") or "; j" in line.lower():
                        fk = fk or FlangeFK(args.robot)
                    pose = parse_pose(line, fk)
                    break
                except ValueError as exc:
                    print(f"  {exc}; try again")
            if pose.fk_mismatch_mm is not None:
                print(
                    f"  FK vs robtarget: {pose.fk_mismatch_mm:.1f} mm, {pose.fk_mismatch_deg:.2f} deg"
                    + (
                        "  <-- much larger than the ~4 mm model error; check!"
                        if pose.fk_mismatch_mm > 10
                        else ""
                    )
                )
            path = save_view(
                session, index, rgb, depth_mm, det, pose, K, list(dist), board
            )
            print(
                f"  saved {path.name}: board {det.distance_m * 1000:.0f} mm, PnP {det.rms_px:.2f} px"
            )
            index += 1
            rr.log("status", rr.TextLog(f"captured view {index - 1}"))
    except (KeyboardInterrupt, EOFError):
        print()
    finally:
        live.stop.set()
        live.thread.join(timeout=2)
        stream.close()
    print(f"{index} views in {session}. Next: make calib-solve SESSION={session.name}")
    return 0


# --------------------------------------------------------------------------- detect
def detect_cmd(args: argparse.Namespace) -> int:
    import cv2

    from ctrl_weld.hardware import load_camera_config

    board = load_board(args.board)
    img = cv2.imread(str(args.image))
    if img is None:
        raise SystemExit(f"cannot read {args.image}")
    rgb = cv2.cvtColor(img, cv2.COLOR_BGR2RGB)
    K = load_camera_config(args.camera).K
    if args.K:
        K = np.array(json.loads(Path(args.K).read_text())["K"])
    det = detect(rgb, board, K)
    if det is None:
        print(f"board {board.cols}x{board.rows} NOT found in {args.image}")
        return 1
    print(
        f"found {len(det.corners)} corners; board at {det.distance_m * 1000:.0f} mm, "
        f"PnP RMS {det.rms_px:.3f} px"
    )
    out = args.image.with_name(args.image.stem + "_corners.png")
    vis = cv2.drawChessboardCorners(
        img.copy(), board.pattern_size, det.corners.astype(np.float32), True
    )
    cv2.imwrite(str(out), vis)
    print(f"wrote {out}")
    return 0


# --------------------------------------------------------------------------- solve
def update_mount(
    camera_yaml: Path, xyz: Sequence[float], rpy: Sequence[float], note: str
) -> None:
    """Rewrite the ``mount: xyz / rpy`` lines of a camera YAML, keeping comments.

    The ``mount:`` line gets ``# <note>`` (replacing an earlier note).
    """
    text = camera_yaml.read_text()
    block = re.search(r"^mount:[^\n]*\n(?:[ \t].*\n)+", text, flags=re.MULTILINE)
    if block is None:
        raise ValueError(f"no mount: block in {camera_yaml}")
    b = block.group(0)

    def fmt(v: Sequence[float]) -> str:
        return "[" + ", ".join(f"{x:.6f}" for x in v) + "]"

    b2 = re.sub(
        r"^(\s+xyz:\s*)\[[^\]]*\]",
        lambda m: m.group(1) + fmt(xyz),
        b,
        flags=re.MULTILINE,
    )
    b2 = re.sub(
        r"^(\s+rpy:\s*)\[[^\]]*\]",
        lambda m: m.group(1) + fmt(rpy),
        b2,
        flags=re.MULTILINE,
    )
    if b2 == b:
        raise ValueError("mount xyz/rpy lines not found")
    _first, rest = b2.split("\n", 1)
    b2 = f"mount:  # {note}\n{rest}"
    camera_yaml.write_text(text.replace(b, b2))


def solve_cmd(args: argparse.Namespace) -> int:
    from ctrl_weld.calib.handeye import solve
    from ctrl_weld.config import config_path
    from ctrl_weld.hardware import camera_link_pose_from_optical, load_camera_config

    views = load_views(args.session)
    b = views[0]["board"]
    board = Board(int(b["cols"]), int(b["rows"]), float(b["square"]))
    K = np.array(views[0]["K"])
    res = solve(
        [np.array(v["pose"]["T_base_tool0"]) for v in views],
        [np.array(v["T_cam_board"]) for v in views],
        [np.array(v["corners"]) for v in views],
        board,
        K,
    )
    print(res.summary())
    for v, e in zip(views, res.per_view_rms_px, strict=True):
        flag = (
            "  <-- outlier? check its robot pose"
            if e > 3 * max(res.rms_px, 0.3)
            else ""
        )
        print(f"  view {v['index']:3d}: {e:.3f} px{flag}")
    cam = load_camera_config(args.camera)
    mount = camera_link_pose_from_optical(res.T_tool0_cam, cam.color_offset)
    result = {
        "date": datetime.now().isoformat(timespec="seconds"),
        "session": str(args.session),
        "n_views": res.n_views,
        "T_tool0_camera_color_optical_frame": res.T_tool0_cam.tolist(),
        "T_base_board": res.T_base_board.tolist(),
        "rms_px": res.rms_px,
        "board_spread_mm": res.board_spread_mm,
        "board_spread_deg": res.board_spread_deg,
        "method_spread_mm": res.method_spread_mm,
        "method_spread_deg": res.method_spread_deg,
        "camera_mount": {
            "parent": "tool0",
            "xyz": list(mount.xyz),
            "rpy": list(mount.rpy),
        },
    }
    out = args.session / "result.yaml"
    out.write_text(yaml.safe_dump(result, sort_keys=False))
    print(
        f"camera mount (camera_link in tool0): xyz {np.round(mount.xyz, 5).tolist()} m, "
        f"rpy {np.round(mount.rpy, 5).tolist()} rad"
    )
    print(f"wrote {out}")
    if args.apply:
        if res.n_views < 8 or res.board_spread_mm > 5.0:
            print("NOT applied: need >= 8 views and board spread <= 5 mm (use --force)")
            if not args.force:
                return 1
        path = config_path("camera", args.camera)
        update_mount(
            path,
            mount.xyz,
            mount.rpy,
            f"hand-eye {args.session.name}, {res.rms_px:.2f} px",
        )
        print(f"updated mount in {path}")
    return 0


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        prog="python -m ctrl_weld.calib.cli",
        description=__doc__,
        formatter_class=argparse.RawDescriptionHelpFormatter,
    )
    sub = parser.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("capture")
    p.add_argument(
        "--session", default="", help="data/calib/<session> (default: timestamp)"
    )
    p.add_argument("--board", default="checkerboard", help="configs/calib/<name>.yaml")
    p.add_argument("--camera", default="d405")
    p.add_argument(
        "--robot", default="gofa_crb15000_12_127", help="for j ... poses (FK)"
    )
    p.add_argument("--serial", default="")
    p.add_argument(
        "--no-rws",
        dest="rws",
        action="store_false",
        help="type robot poses instead of reading them from the controller (RWS)",
    )
    p.add_argument("--web-port", type=int, default=9090)
    p.add_argument("--ws-port", type=int, default=9877)
    p = sub.add_parser("detect")
    p.add_argument("image", type=Path)
    p.add_argument("--board", default="checkerboard")
    p.add_argument("--camera", default="d405")
    p.add_argument("--K", default="", help="view_NNN.json to take K from")
    p = sub.add_parser("solve")
    p.add_argument("session", type=Path)
    p.add_argument("--camera", default="d405")
    p.add_argument(
        "--apply", action="store_true", help="write the mount into the camera YAML"
    )
    p.add_argument(
        "--force", action="store_true", help="apply even if the quality gate fails"
    )
    args = parser.parse_args(argv)
    if args.cmd == "capture":
        return capture(args)
    if args.cmd == "detect":
        return detect_cmd(args)
    if not args.session.is_dir():
        args.session = CALIB_ROOT / args.session
    return solve_cmd(args)


if __name__ == "__main__":
    sys.exit(main())
