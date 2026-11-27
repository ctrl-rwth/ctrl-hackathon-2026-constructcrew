"""Offline digital-twin demo: animated ABB GoFa, cage, welds, wrist camera.

    python -m ctrl_weld.viz.demo --mode save:data/twin_demo.rrd
    python -m ctrl_weld.viz.demo --mode web      # then open the printed URL

Everything here is synthetic: a smooth joint sweep (no IK or planning), a
hand-built two-layer grid cage (swap in ``ctrl_weld.cage.generator`` later),
crossings switching open -> welded near the moving torch, and a fake wrist
camera whose depth/RGB images and point cloud are rendered by projecting
points sampled on the bar surfaces.
"""

from __future__ import annotations

import argparse
import time as walltime
from collections.abc import Sequence
from pathlib import Path

import numpy as np
from numpy.typing import NDArray
from scipy.spatial import cKDTree

from ctrl_weld.cage.generator import generate_from_config
from ctrl_weld.cage.model import Bar, Cage, Crossing, CrossingState, TieWire
from ctrl_weld.urdf import UrdfModel, find_package_share, run_xacro
from ctrl_weld.viz import scene, session
from ctrl_weld.viz.robot import RobotLogger

ABB_PACKAGE = "abb_crb15000_support"
ABB_XACRO = "urdf/crb15000_12_127.xacro"

# Stand-in weld head + D405-sized camera on tool0, built from URDF primitives
# (the real one comes from ctrl_weld_description). tool0 z points out of the
# flange; the camera optical frame looks along tool0 z (x right, y down).
DEMO_TOOL_URDF = """
  <link name="weld_head">
    <visual><origin xyz="0 0 0.06"/><geometry><cylinder radius="0.025" length="0.12"/></geometry>
      <material name="head_black"><color rgba="0.12 0.12 0.13 1"/></material></visual>
    <visual><origin xyz="0 0 0.14"/><geometry><cylinder radius="0.007" length="0.04"/></geometry>
      <material name="nozzle_copper"><color rgba="0.85 0.5 0.2 1"/></material></visual>
  </link>
  <joint name="tool0-weld_head" type="fixed"><parent link="tool0"/><child link="weld_head"/></joint>
  <link name="weld_tcp">
    <visual><geometry><sphere radius="0.004"/></geometry>
      <material name="tcp_red"><color rgba="1 0.2 0.1 1"/></material></visual>
  </link>
  <joint name="weld_head-weld_tcp" type="fixed"><origin xyz="0 0 0.16"/>
    <parent link="weld_head"/><child link="weld_tcp"/></joint>
  <link name="camera_link">
    <visual><geometry><box size="0.042 0.042 0.023"/></geometry>
      <material name="cam_grey"><color rgba="0.3 0.32 0.35 1"/></material></visual>
  </link>
  <joint name="tool0-camera_link" type="fixed"><origin xyz="0.07 0 0.03"/>
    <parent link="tool0"/><child link="camera_link"/></joint>
  <link name="camera_optical_frame"/>
  <joint name="camera_link-optical" type="fixed"><origin xyz="0 0 0.012"/>
    <parent link="camera_link"/><child link="camera_optical_frame"/></joint>
"""

# Half-resolution D405-like intrinsics (~90 deg HFOV) [px].
CAM_W, CAM_H = 424, 240
CAM_K = np.array([[213.0, 0.0, 212.0], [0.0, 213.0, 120.0], [0.0, 0.0, 1.0]])
CAM_NEAR, CAM_FAR = 0.07, 0.6  # depth range [m]


# --------------------------------------------------------------------- robot


def load_demo_robot(description: str | Path | None = None) -> UrdfModel:
    """ABB GoFa via xacro + the demo tool, or a given URDF/xacro file as is."""
    if description is not None:
        path = Path(description)
        if path.suffix == ".urdf":
            return UrdfModel.from_file(path)
        return UrdfModel.from_xacro(path)
    share = find_package_share(ABB_PACKAGE)
    if share is None:
        raise FileNotFoundError(f"{ABB_PACKAGE} not found: run inside the container")
    xml = run_xacro(share / ABB_XACRO)
    xml = xml.replace("</robot>", DEMO_TOOL_URDF + "</robot>")
    return UrdfModel.from_string(xml, base_dir=share / "urdf")


def joint_sweep(t: float, duration: float) -> dict[str, float]:
    """Smooth periodic sweep over the cage with the tool pointing down [rad]."""
    s = 2.0 * np.pi * t / duration
    q2 = 0.28 + 0.12 * np.sin(2.0 * s)
    q3 = 0.30 - 0.08 * np.sin(2.0 * s)
    return {
        "joint_1": 0.35 * np.sin(s),
        "joint_2": q2,
        "joint_3": q3,
        "joint_4": 0.0,
        "joint_5": np.pi / 2 - q2 - q3,  # keeps tool0 z vertical (down)
        "joint_6": 0.3 * np.sin(s),
    }


# ---------------------------------------------------------------------- cage


def build_demo_cage(
    seed: int = 0,
    n: int = 4,
    spacing: float = 0.15,  # bar spacing [m]
    layer_gap: float = 0.12,  # bottom -> top layer centreline distance [m]
    radius: float = 0.006,  # 12 mm bars [m]
    tied_share: float = 0.25,
    welded_share: float = 0.15,
    origin: Sequence[float] = (0.6, 0.0, 0.0),  # cage centre in world [m]
) -> Cage:
    """Two-layer grid mat: per layer ``n`` x-bars below ``n`` y-bars.

    Cage frame: centred in x/y, z up, bottom bars resting on z = 0.
    """
    rng = np.random.default_rng(seed)
    half = spacing * (n - 1) / 2
    overhang = 0.05
    coords = np.linspace(-half, half, n)
    bars: list[Bar] = []
    crossings: list[Crossing] = []
    tie_wires: list[TieWire] = []
    palette = [CrossingState.OPEN, CrossingState.TIED, CrossingState.WELDED]
    shares = [1 - tied_share - welded_share, tied_share, welded_share]
    states = [palette[i] for i in rng.choice(3, size=2 * n * n, p=shares)]
    for layer, z0 in enumerate([radius, radius + layer_gap]):
        x_ids, y_ids = [], []
        for c in coords:  # bars along x (lower) at y = c
            bars.append(
                Bar(
                    len(bars),
                    [[-half - overhang, c, z0], [half + overhang, c, z0]],
                    radius,
                    f"layer{layer}_x",
                )
            )
            x_ids.append(bars[-1].id)
        for c in coords:  # bars along y (upper) at x = c
            bars.append(
                Bar(
                    len(bars),
                    [
                        [c, -half - overhang, z0 + 2 * radius],
                        [c, half + overhang, z0 + 2 * radius],
                    ],
                    radius,
                    f"layer{layer}_y",
                )
            )
            y_ids.append(bars[-1].id)
        normal = [0.0, 0.0, 1.0] if layer == 1 else [0.0, 0.0, -1.0]
        for i, yc in enumerate(coords):
            for j, xc in enumerate(coords):
                cid = len(crossings)
                p = np.array([xc, yc, z0 + radius])
                crossings.append(
                    Crossing(
                        cid,
                        (x_ids[i], y_ids[j]),
                        p,
                        [1.0, 0.0, 0.0],
                        [0.0, 1.0, 0.0],
                        normal,
                        states[cid],
                    )
                )
                if states[cid] == CrossingState.TIED:
                    tie_wires.append(TieWire(cid, tie_wire_loop(p, radius)))
    for sx in (-1, 1):  # four spacer "chairs" between the layers
        for sy in (-1, 1):
            x, y = sx * (half + 0.03), sy * (half - spacing / 2)
            bars.append(
                Bar(
                    len(bars),
                    [[x, y, 0.0], [x, y, layer_gap + 3 * radius]],
                    0.004,
                    "spacer",
                )
            )
    T = np.eye(4)
    T[:3, 3] = origin
    return Cage(
        bars, crossings, tie_wires, T, meta={"generator": "viz.demo", "seed": seed}
    )


def tie_wire_loop(p: NDArray[np.float64], r: float, n: int = 20) -> NDArray[np.float64]:
    """Closed wire loop around a crossing, in the diagonal-vertical plane."""
    diag = np.array([1.0, 1.0, 0.0]) / np.sqrt(2.0)
    t = np.linspace(0.0, 2.0 * np.pi, n)
    return (
        p + np.outer(np.cos(t), diag * 1.9 * r) + np.outer(np.sin(t), [0, 0, 2.3 * r])
    )


def sample_bar_surfaces(
    cage: Cage, n_points: int, rng: np.random.Generator
) -> NDArray[np.float64]:
    """Points sampled uniformly on all bar surfaces, world frame [m]."""
    segs = [(b, a, e) for b in cage.bars for a, e in zip(b.points[:-1], b.points[1:])]
    area = np.array([np.linalg.norm(e - a) * b.radius for b, a, e in segs])
    counts = rng.multinomial(n_points, area / area.sum())
    out = []
    for (bar, a, e), k in zip(segs, counts, strict=True):
        d = e - a
        u = d / np.linalg.norm(d)
        e1 = np.cross(u, [0.0, 0.0, 1.0] if abs(u[2]) < 0.9 else [1.0, 0.0, 0.0])
        e1 /= np.linalg.norm(e1)
        e2 = np.cross(u, e1)
        t = rng.random(k)[:, None]
        phi = rng.random(k) * 2 * np.pi
        ring = np.outer(np.cos(phi), e1) + np.outer(np.sin(phi), e2)
        out.append(a + t * d + bar.radius * ring)
    pts = np.concatenate(out)
    return pts @ cage.T_world_cage[:3, :3].T + cage.T_world_cage[:3, 3]


# -------------------------------------------------------------------- camera


def render_camera(
    points_world: NDArray[np.float64],
    T_world_cam: NDArray[np.float64],
    rng: np.random.Generator,
    noise_sigma: float = 0.0008,  # axial depth noise [m]
    *,
    K: NDArray[np.float64] = CAM_K,  # 3x3 intrinsics [px]
    width: int = CAM_W,  # px
    height: int = CAM_H,  # px
    near: float = CAM_NEAR,  # m
    far: float = CAM_FAR,  # m
) -> tuple[NDArray[np.uint16], NDArray[np.uint8], NDArray[np.float64]]:
    """Z-buffer splat of surface points: depth [mm], RGB, visible world points.

    Pixels without a surface point are 0 (invalid, as on a RealSense).
    """
    T_cam_world = np.linalg.inv(T_world_cam)
    pc = points_world @ T_cam_world[:3, :3].T + T_cam_world[:3, 3]
    z = pc[:, 2]
    keep = (z > near) & (z < far)
    pc, z = pc[keep], z[keep]
    u = np.round(K[0, 0] * pc[:, 0] / z + K[0, 2]).astype(int)
    v = np.round(K[1, 1] * pc[:, 1] / z + K[1, 2]).astype(int)
    inside = (u >= 0) & (u < width) & (v >= 0) & (v < height)
    pc, z, u, v = pc[inside], z[inside], u[inside], v[inside]
    depth = np.full((height, width), np.inf)
    np.minimum.at(depth, (v, u), z)
    visible = z <= depth[v, u] + 0.004  # front surface (+ tolerance) per pixel
    z_noisy = depth + rng.normal(0.0, noise_sigma, depth.shape)
    depth_mm = np.where(np.isfinite(depth), np.round(z_noisy * 1000.0), 0).astype(
        np.uint16
    )
    # Shade by distance on a neutral background (stand-in for a colour image).
    rgb = np.full((height, width, 3), (55, 60, 70), np.uint8)
    hit = np.isfinite(depth)
    shade = np.clip(1.2 - (depth[hit] - near) / (far - near), 0.3, 1.0)
    rgb[hit] = (np.array(scene.COLOR_BAR)[None, :] * shade[:, None]).astype(np.uint8)
    pts = pc[visible]
    pts = pts + rng.normal(0.0, noise_sigma, pts.shape) * np.array([0.3, 0.3, 1.0])
    world = pts @ T_world_cam[:3, :3].T + T_world_cam[:3, 3]
    return depth_mm, rgb, world


# ---------------------------------------------------------------------- main


def run(
    mode: str = "save:data/twin_demo.rrd",
    duration: float = 10.0,
    fps: float = 30.0,
    camera_fps: float = 5.0,
    seed: int = 0,
    description: str | Path | None = None,
    cage_source: str = "mat",
    camera_frame: str = "camera_optical_frame",
    tcp_frame: str = "weld_tcp",
    web_port: int = session.DEFAULT_WEB_PORT,
    ws_port: int = session.DEFAULT_WS_PORT,
    max_cloud_points: int = 6000,
) -> None:
    t_start = walltime.monotonic()
    rng = np.random.default_rng(seed)
    model = load_demo_robot(description)
    links = set(model.links)
    camera_frame = camera_frame if camera_frame in links else "tool0"
    tcp_frame = tcp_frame if tcp_frame in links else "tool0"
    cage = load_demo_cage(cage_source, seed)
    surface = sample_bar_surfaces(cage, 150_000, rng)
    surface_tree = cKDTree(surface)
    crossing_world = (
        np.array([c.point for c in cage.crossings]) @ cage.T_world_cage[:3, :3].T
        + cage.T_world_cage[:3, 3]
    )

    rec = session.start("ctrl_weld_twin_demo", mode, web_port=web_port, ws_port=ws_port)
    scene.log_world(rec)
    robot = RobotLogger(model, scene.ROBOT, axes_links=[tcp_frame], recording=rec)
    ghost = RobotLogger(
        model,
        scene.PLAN_GHOST,
        color=np.array(scene.COLOR_GHOST) / 255.0,
        alpha=0.35,
        recording=rec,
    )
    robot.log_static()
    ghost.log_static()
    scene.style_crossing_counts(rec)
    scene.set_metric_style("found", (40, 200, 70), "welded by robot", recording=rec)
    scene.set_metric_style("total", (230, 40, 40), "open at start", recording=rec)
    scene.set_metric_style(
        "s_per_crossing", (40, 140, 255), "s / crossing", recording=rec
    )
    scene.set_metric_style(
        "clearance_m", (255, 120, 0), "TCP clearance [m]", recording=rec
    )

    scene.set_time(0.0, recording=rec)
    scene.log_cage(cage, recording=rec)
    scene.log_crossing_counts(cage, recording=rec)
    to_weld = [c.id for c in cage.crossings if c.state == CrossingState.OPEN]
    total = len(to_weld)
    weld_times = list(np.linspace(1.0, duration - 0.5, total)) if total else []
    found = 0

    n_frames = round(duration * fps) + 1
    cam_every = max(1, round(fps / camera_fps))
    lookahead = 1.0  # plan preview [s]
    for k in range(n_frames):
        t = k / fps
        scene.set_time(t, recording=rec)
        q = joint_sweep(t, duration)
        robot.log_joint_state(q)
        fk = model.fk_all(q)
        tcp = fk[tcp_frame][:3, 3]
        _, nearest = surface_tree.query(tcp)
        scene.log_clearance(tcp, surface[nearest], recording=rec)

        while weld_times and t >= weld_times[0]:
            weld_times.pop(0)
            open_ids = [c.id for c in cage.crossings if c.state == CrossingState.OPEN]
            if open_ids:
                d = np.linalg.norm(crossing_world[open_ids] - tcp, axis=1)
                cage.crossings[open_ids[int(np.argmin(d))]].state = CrossingState.WELDED
                found += 1
                scene.log_crossing_states(cage, recording=rec)
                scene.log_crossing_counts(cage, recording=rec)
        scene.log_metrics(
            {
                "found": found,
                "total": total,
                "s_per_crossing": t / found if found else 0.0,
            },
            recording=rec,
        )

        if k % cam_every == 0:
            T_world_cam = fk[camera_frame]
            depth, rgb, cloud = render_camera(surface, T_world_cam, rng)
            if len(cloud) > max_cloud_points:
                cloud = cloud[rng.choice(len(cloud), max_cloud_points, replace=False)]
            scene.log_camera(
                scene.CAMERA,
                CAM_K,
                CAM_W,
                CAM_H,
                T_world_cam,
                rgb=rgb,
                depth=depth,
                recording=rec,
            )
            scene.log_point_cloud(cloud, recording=rec)
            future = [
                model.fk_all(joint_sweep(t + dt, duration))[tcp_frame][:3, 3]
                for dt in np.linspace(0.0, lookahead, 11)
            ]
            scene.log_path(np.array(future), recording=rec)
            ghost.log_joint_state(joint_sweep(t + lookahead, duration))

    session.finish(rec, mode, block=False)
    print(
        f"[ctrl_weld.viz.demo] {n_frames} frames, {found}/{total} welded, "
        f"{walltime.monotonic() - t_start:.1f} s wall",
        flush=True,
    )
    if mode == "web":
        session.wait_forever()


def load_demo_cage(source: str, seed: int) -> Cage:
    """``demo`` = small hand-built grid; a cage JSON file; else a generator config."""
    if source == "demo":
        return build_demo_cage(seed)
    if source.endswith(".json"):
        return Cage.load(source)
    return generate_from_config(source, seed)


def main(argv: Sequence[str] | None = None) -> None:
    p = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    p.add_argument(
        "--mode",
        default="save:data/twin_demo.rrd",
        help="web | spawn | save:<file.rrd> | connect[:host:port]",
    )
    p.add_argument("--duration", type=float, default=10.0, help="timeline length [s]")
    p.add_argument("--fps", type=float, default=30.0, help="robot update rate [Hz]")
    p.add_argument(
        "--camera-fps", type=float, default=5.0, help="camera frame rate [Hz]"
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument(
        "--description",
        default=None,
        help="URDF or xacro file (default: ABB GoFa + demo tool)",
    )
    p.add_argument(
        "--cage",
        default="mat",
        help="generator config (beam | mat | <yaml>), a cage .json, or 'demo'",
    )
    p.add_argument("--web-port", type=int, default=session.DEFAULT_WEB_PORT)
    p.add_argument("--ws-port", type=int, default=session.DEFAULT_WS_PORT)
    a = p.parse_args(argv)
    run(
        a.mode,
        a.duration,
        a.fps,
        a.camera_fps,
        a.seed,
        a.description,
        cage_source=a.cage,
        web_port=a.web_port,
        ws_port=a.ws_port,
    )


if __name__ == "__main__":
    main()
