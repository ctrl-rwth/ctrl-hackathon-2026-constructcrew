"""Localize node (``localize_node``): survey -> cage pose -> measured crossings -> hover.

Thin wrapper (AGENTS.md rule 2); the logic is in ``ctrl_weld.localization``.
Names come from ``configs/topics.yaml``:

- trigger: ``pipeline.localize`` (std_srvs/Trigger; blocks until done, the
  response message is the JSON report) or ``auto_start:=true``;
- the **prior** is the model cage (``cage``, a configs/cage name) placed by
  the cell (``cell``, ``cage_support``): what the operator knows, never the
  sim ground truth (rule 3);
- survey: views from :func:`ctrl_weld.localization.survey.survey_views`;
  each camera pose becomes a TCP goal through the fixed camera->TCP transform
  (TF), MoveIt solves a collision-aware IK and plans + executes the move (the
  prior cage envelope is a collision box during the survey); unreachable
  views are skipped. Per stop, after ``settle`` s: the first aligned depth
  frame stamped after the stop and TF ``world -> optical frame`` at its stamp;
- :func:`ctrl_weld.localization.pipeline.localize` (global pose + refinement
  of the ``crossings`` set: ``weld`` = top-layer weld checkerboard, ``top``,
  ``all``);
- publishes (reliable, transient local) ``pipeline.cage_pose``
  (PoseStamped), TF ``world -> cage``, ``pipeline.crossings`` (CrossingArray
  with quality / gap / shift), ``pipeline.scan_cloud`` and
  ``pipeline.localize_report`` (JSON);
- then (``visit:=true``) replaces the envelope by the model bars at the
  measured pose (inflated by ``bar_margin``) and hovers the TCP top-down
  ``hover_clearance`` above each OK crossing: travel at ``transit`` above it,
  then straight down (Cartesian lines, ``line_speed``) through the pre-pose
  (``approach`` above) to the hover
  pose, dwell ``dwell`` s, and back up the same way; the TCP pose from TF is
  recorded at each dwell.

Moves only through MoveIt at the robot YAML speed scaling (rule 4).
"""

from __future__ import annotations

import dataclasses
import itertools
import json
import threading
import time
from pathlib import Path
from typing import Any

import numpy as np
import rclpy
from ctrl_weld.cage.generator import generate_from_config
from ctrl_weld.cage.grid import grid_indices
from ctrl_weld.cell import place_cage
from ctrl_weld.geometry import transform_points
from ctrl_weld.hardware import load_camera_config, load_cell_config, load_robot_config
from ctrl_weld.localization.model_prior import ModelPrior
from ctrl_weld.localization.params import LocalizationParams
from ctrl_weld.localization.pipeline import localize
from ctrl_weld.localization.refine import OK
from ctrl_weld.localization.survey import survey_views
from ctrl_weld.localization.visit import hover_targets, visit_order
from ctrl_weld.perception.fusion import FusionParams, fuse_frames
from ctrl_weld.perception.synthetic import CameraModel
from ctrl_weld.viz.ros_convert import camera_info_to_K
from geometry_msgs.msg import PoseStamped, TransformStamped
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup, ReentrantCallbackGroup
from rclpy.duration import Duration
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import (
    DurabilityPolicy,
    HistoryPolicy,
    QoSProfile,
    ReliabilityPolicy,
    qos_profile_sensor_data,
)
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image, JointState
from std_msgs.msg import Header, String
from std_srvs.srv import Trigger
from tf2_ros import Buffer, StaticTransformBroadcaster, TransformListener

from ctrl_weld_localization import convert
from ctrl_weld_localization.moveit_client import (
    MoveItClient,
    MoveItError,
    box,
    cylinder,
)

LATCHED = QoSProfile(
    depth=1,
    history=HistoryPolicy.KEEP_LAST,
    reliability=ReliabilityPolicy.RELIABLE,
    durability=DurabilityPolicy.TRANSIENT_LOCAL,
)

PARAMS: dict[str, Any] = {
    "robot": "gofa_crb15000_12_127",  # configs/robot/<name> or path
    "camera": "d405",  # configs/camera/<name> or path
    "cell": "test_stand_short",  # configs/cell/<name>: cage_support = the prior pose
    "cage": "st1000",  # configs/cage/<name>: the model (prior)
    "localization": "default",  # configs/localization/<name>
    "crossings": "weld",  # weld | top | all
    "topics_file": "",  # default configs/topics.yaml
    "world_frame": "world",
    "tcp_frame": "weld_tcp",
    "cage_frame": "cage",
    "group": "manipulator",
    "auto_start": False,  # run once after start-up
    "auto_start_delay": 5.0,  # s (wall)
    "settle": 0.5,  # s (node time) after a stop before taking a frame
    "frame_timeout": 5.0,  # s (wall)
    "fusion_voxel": 0.002,  # m
    "visit": True,  # hover over the OK crossings after localizing
    "max_visits": 0,  # 0 = all OK crossings
    "hover_clearance": 0.010,  # m, TCP above the top of the upper bar
    "approach": 0.05,  # m, pre / retreat pose above the hover pose
    "line_speed": 0.02,  # m/s, TCP speed of the straight moves near the bars
    "transit": 0.12,  # m, travel height above the hover poses between crossings (moves near the bars are vertical only)
    "dwell": 1.0,  # s (node time) at each hover pose
    "bar_margin": 0.005,  # m, collision inflation of the measured bars
    "unmeasured_bar_margin": 0.015,  # m, ... of bars with no measured crossing (model position, up to ~13 mm off)
    "return_start": True,  # move back to the start joints at the end
    "ik_attempts": 4,  # extra random IK seeds per pose (pick_ik is randomised)
    "ik_timeout": 1.0,  # s per IK call
    "save_dir": "",  # if set: each run writes <save_dir>/run_<UTC time>/ (meta.json, view_NN.npz, report.json)
    "survey_standoff": 0.0,  # m, camera height above the prior top face; 0 = localization config
    "envelope_clearance": 0.005,  # m, survey collision box top above the prior top face (raise it on the real robot)
}


class LocalizeError(RuntimeError):
    pass


class LocalizeNode(Node):
    def __init__(self, **overrides: Any) -> None:
        super().__init__("localize")
        for name, default in PARAMS.items():
            self.declare_parameter(name, overrides.get(name, default))
        p = {name: self.get_parameter(name).value for name in PARAMS}
        self.p = p
        from ctrl_weld_sim.convert import load_topics

        topics = load_topics(p["topics_file"] or None)
        self.robot = load_robot_config(p["robot"])
        self.camera_cfg = load_camera_config(p["camera"])
        self.cell = load_cell_config(p["cell"])
        self.params = LocalizationParams.load(p["localization"])
        if float(p["survey_standoff"]) > 0:
            self.params = dataclasses.replace(
                self.params,
                survey=dataclasses.replace(
                    self.params.survey, standoff=float(p["survey_standoff"])
                ),
            )
        model = generate_from_config(str(p["cage"]), 0)
        self.model = place_cage(model, self.cell)  # prior pose = the cell's support
        self.prior = ModelPrior.from_cage(self.model, self.params.model.sample_step)
        self.layer = grid_indices(self.model)

        self._lock = threading.Lock()
        self._run_lock = threading.Lock()
        self._joints: dict[str, float] = {}
        self._depth: list[Image] = []
        self._info: CameraInfo | None = None
        self._q_start: np.ndarray | None = None
        self._run_dir = Path(".")
        sensors = ReentrantCallbackGroup()
        cam = topics["camera"]
        self.create_subscription(
            JointState,
            topics["robot"]["joint_states"],
            self._on_joints,
            20,
            callback_group=sensors,
        )
        self.create_subscription(
            Image,
            cam["depth_image"],
            self._on_depth,
            qos_profile_sensor_data,
            callback_group=sensors,
        )
        self.create_subscription(
            CameraInfo,
            cam["depth_info"],
            self._on_info,
            qos_profile_sensor_data,
            callback_group=sensors,
        )
        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self, spin_thread=False)
        self.tf_static = StaticTransformBroadcaster(self)
        self.moveit = MoveItClient(
            self,
            p["group"],
            p["tcp_frame"],
            self.robot.joint_names,
            self.robot.velocity_scaling,
            self.robot.acceleration_scaling,
            p["world_frame"],
        )
        pipe = topics["pipeline"]
        self.pub_pose = self.create_publisher(PoseStamped, pipe["cage_pose"], LATCHED)
        self.pub_crossings = self.create_publisher(
            convert.CrossingArray, pipe["crossings"], LATCHED
        )
        self.pub_cloud = self.create_publisher(
            convert.PointCloud2, pipe["scan_cloud"], LATCHED
        )
        self.pub_report = self.create_publisher(
            String, pipe["localize_report"], LATCHED
        )
        self.create_service(
            Trigger,
            pipe["localize"],
            self._on_trigger,
            callback_group=MutuallyExclusiveCallbackGroup(),
        )
        if p["auto_start"]:
            threading.Thread(target=self._auto, daemon=True).start()
        self.get_logger().info(
            f"localize node ready: cage {p['cage']!r} on cell {p['cell']!r}, "
            f"trigger {pipe['localize']}"
        )

    # ------------------------------------------------------------ callbacks
    def _on_joints(self, msg: JointState) -> None:
        with self._lock:
            self._joints.update(zip(msg.name, msg.position, strict=False))

    def _on_depth(self, msg: Image) -> None:
        with self._lock:
            self._depth = [*self._depth[-3:], msg]

    def _on_info(self, msg: CameraInfo) -> None:
        with self._lock:
            self._info = msg

    def _on_trigger(self, _req: Trigger.Request, res: Trigger.Response):
        try:
            report = self.run()
        except Exception as exc:  # noqa: BLE001 - report every failure to the caller
            self.get_logger().error(f"localize failed: {exc}")
            res.success, res.message = False, str(exc)
            return res
        res.success = report["global"]["status"] == "OK"
        res.message = json.dumps(report)
        return res

    def _auto(self) -> None:
        time.sleep(float(self.p["auto_start_delay"]))
        try:
            self.run()
        except Exception as exc:  # noqa: BLE001
            self.get_logger().error(f"auto localize failed: {exc}")

    # -------------------------------------------------------------- helpers
    def _now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _wait_node_time(self, seconds: float) -> None:
        end = self._now() + seconds
        wall_end = time.monotonic() + max(10.0, 20.0 * seconds)
        while self._now() < end and time.monotonic() < wall_end and rclpy.ok():
            time.sleep(0.005)

    def _q(self) -> np.ndarray:
        deadline = time.monotonic() + float(self.p["frame_timeout"])
        while time.monotonic() < deadline:
            with self._lock:
                if all(j in self._joints for j in self.robot.joint_names):
                    return np.array([self._joints[j] for j in self.robot.joint_names])
            time.sleep(0.02)
        raise LocalizeError("no joint_states for all robot joints")

    def _tf(self, target: str, source: str, stamp: Any = None) -> np.ndarray:
        t = Time() if stamp is None else Time.from_msg(stamp)
        msg = self.tf_buffer.lookup_transform(
            target, source, t, timeout=Duration(seconds=float(self.p["frame_timeout"]))
        )
        return convert.transform_matrix(msg)

    def _camera_model(self) -> tuple[CameraModel, str]:
        deadline = time.monotonic() + float(self.p["frame_timeout"])
        while time.monotonic() < deadline:
            with self._lock:
                info, depth = self._info, (self._depth[-1] if self._depth else None)
            if info is not None and depth is not None:
                K, w, h = camera_info_to_K(info)
                c = self.camera_cfg
                cam = CameraModel(K, w, h, float(c.min_range), float(c.max_range))
                return cam, depth.header.frame_id
            time.sleep(0.02)
        raise LocalizeError("no camera_info / depth frames (is the camera publishing?)")

    def _grab(self, after: float) -> tuple[Image, CameraInfo]:
        deadline = time.monotonic() + float(self.p["frame_timeout"])
        while time.monotonic() < deadline:
            with self._lock:
                fresh = [
                    d
                    for d in self._depth
                    if convert.stamp_to_sec(d.header.stamp) >= after - 1e-6
                ]
                info = self._info
            if fresh and info is not None:
                return fresh[0], info
            time.sleep(0.01)
        raise LocalizeError("no fresh depth frame")

    def _save_meta(self, cam: CameraModel) -> None:
        out = self._run_dir
        out.mkdir(parents=True, exist_ok=True)
        meta = {
            "cage": self.p["cage"],
            "cell": self.p["cell"],
            "localization": self.p["localization"],
            "crossings": self.p["crossings"],
            "T_prior": self.model.T_world_cage.tolist(),
            "camera": {
                "K": cam.K.tolist(),
                "width": cam.width,
                "height": cam.height,
                "min_depth": cam.min_depth,
                "max_depth": cam.max_depth,
            },
            "stamp": time.time(),
        }
        (out / "meta.json").write_text(json.dumps(meta, indent=1))

    def _save(self, k: int, frame: Any, T_planned: np.ndarray) -> None:
        out = self._run_dir
        out.mkdir(parents=True, exist_ok=True)
        np.savez_compressed(
            out / f"view_{k:02d}.npz",
            depth=frame.depth,
            K=frame.K,
            T_world_cam=frame.T_world_cam,
            T_planned=T_planned,
            joints=self._q(),
            joint_names=np.array(self.robot.joint_names),
        )

    def _ik(self, T_world_tcp: np.ndarray, seed: np.ndarray) -> np.ndarray | None:
        """Collision-aware IK, retried from several seeds (pick_ik is randomised):
        the given seed, the start pose, then seeded random perturbations. The
        solution closest to ``seed`` in joint space wins."""
        seeds = [np.asarray(seed, float)]
        if self._q_start is not None:
            seeds.append(self._q_start)
        rng = np.random.default_rng(0)
        for _ in range(int(self.p["ik_attempts"])):
            seeds.append(seeds[0] + rng.normal(0.0, 0.4, len(seeds[0])))
        best = None
        for sd in seeds:
            q = self.moveit.solve_ik(
                T_world_tcp, sd, timeout=float(self.p["ik_timeout"])
            )
            if q is None:
                continue
            d = float(np.abs(q - seeds[0]).max())
            if best is None or d < best[0]:
                best = (d, q)
            if d < 0.5:  # near the current arm configuration: good enough
                break
        return None if best is None else best[1]

    def _straight(self, T_world_tcp: np.ndarray, label: str) -> bool:
        """Straight TCP line to ``T_world_tcp`` (Cartesian path, collision-checked
        every 2.5 mm, ``line_speed``). False if the whole line cannot be planned
        (the robot has not moved). Execution failures (e.g. a contact abort)
        propagate."""
        try:
            self.moveit.move_cartesian(
                [T_world_tcp], label, speed=float(self.p["line_speed"])
            )
        except MoveItError as exc:
            if not exc.planning_failed:
                raise
            return False
        return True

    def _move_to(
        self, T_world_tcp: np.ndarray, seed: np.ndarray, label: str = ""
    ) -> np.ndarray | None:
        q = self._ik(T_world_tcp, seed)
        if q is None:
            return None
        self.moveit.move_joints(q, label)
        return q

    # ------------------------------------------------------------------ run
    def run(self) -> dict[str, Any]:
        if not self._run_lock.acquire(blocking=False):
            raise LocalizeError("a localization is already running")
        try:
            return self._run()
        finally:
            self._run_lock.release()

    def _envelope(self) -> list:
        fp = self.prior.footprint()
        lo, hi = fp[:, :2].min(axis=0), fp[:, :2].max(axis=0)
        m = self.params.survey.margin
        size = [hi[0] - lo[0] + 2 * m, hi[1] - lo[1] + 2 * m]
        z0 = self.prior.bottom_z
        z1 = self.prior.top_z + float(self.p["envelope_clearance"])
        T = self.model.T_world_cage.copy()
        T[:3, 3] = transform_points(
            self.model.T_world_cage,
            [0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), 0.5 * (z0 + z1)],
        )
        return [box([*size, z1 - z0], T)]

    def _bars(self, loc: Any) -> list:
        """As-built bars (measured placement, world) as inflated cylinders."""
        shapes = []
        bars = loc.as_built_bars(self.model)
        for b in bars:
            P = b.points
            margin = float(
                self.p["bar_margin"]
                if b.id in loc.measured_bar_ids
                else self.p["unmeasured_bar_margin"]
            )
            for a, c in itertools.pairwise(P):
                if np.linalg.norm(c - a) > 1e-4:
                    shapes.append(cylinder(a, c, b.radius + margin))
        return shapes

    def _crossing_ids(self) -> list[int]:
        from ctrl_weld.cage.grid import weld_split

        which = str(self.p["crossings"])
        if which == "weld":
            return weld_split(self.model, layer="top").weld
        if which == "top":
            return [i for i, g in self.layer.items() if g.layer == "top"]
        return [c.id for c in self.model.crossings]

    def _run(self) -> dict[str, Any]:
        p = self.p
        log = self.get_logger()
        t_start = time.monotonic()
        self.moveit.wait_ready()
        cam, optical = self._camera_model()
        T_cam_tcp = self._tf(optical, p["tcp_frame"])
        q_start = self._q()
        self._q_start = q_start
        T_prior = self.model.T_world_cage
        views = survey_views(self.prior, T_prior, self.params.survey)
        if str(p["save_dir"]):
            stamp = time.strftime("%Y%m%d_%H%M%S", time.gmtime())
            self._run_dir = Path(str(p["save_dir"])) / f"run_{stamp}"
            self._save_meta(cam)
        self.moveit.set_objects("cage_envelope", self._envelope())

        frames, used, skipped = [], [], []
        q = q_start
        t0 = time.monotonic()
        for k, T_view in enumerate(views):
            q_new = self._move_to(T_view @ T_cam_tcp, q, f"survey {k}")
            if q_new is None:
                skipped.append(k)
                log.warning(f"survey view {k}: no collision-free IK, skipped")
                continue
            q = q_new
            self._wait_node_time(float(p["settle"]))
            depth, info = self._grab(self._now())
            T_wc = self._tf(
                p["world_frame"], depth.header.frame_id or optical, depth.header.stamp
            )
            frames.append(convert.frame_from_msgs(depth, info, T_wc))
            used.append(T_wc)
            if str(p["save_dir"]):
                self._save(len(frames) - 1, frames[-1], T_view)
            log.info(f"survey view {k + 1}/{len(views)} captured")
        t_survey = time.monotonic() - t0
        if not frames:
            raise LocalizeError("no survey view reachable")

        t0 = time.monotonic()
        cloud = fuse_frames(
            frames, FusionParams(voxel=float(p["fusion_voxel"]), outlier_std=0.0)
        )
        ids = self._crossing_ids()
        loc = localize(
            cloud, self.model, T_prior, used, cam, self.params, ids, prior=self.prior
        )
        t_compute = time.monotonic() - t0
        g = loc.global_pose
        log.info(
            f"global pose {g.status} (score {g.score:.2f}, margin {g.margin:.2f}) "
            f"{g.reason}; crossings {loc.counts()}"
        )
        header = Header(frame_id=p["world_frame"])
        header.stamp = self.get_clock().now().to_msg()
        self._publish(loc, cloud, header)

        # Back to the start pose with the padded envelope still in the scene,
        # then the as-built bars replace it for the visits.
        self.moveit.move_joints(q_start, "back to start")
        self.moveit.remove("cage_envelope")
        visits: list[dict[str, Any]] = []
        t_visit = 0.0
        if g.ok:
            self.moveit.set_objects("cage", self._bars(loc))
            if bool(p["visit"]):
                t0 = time.monotonic()
                visits = self._visit(loc, q_start)
                t_visit = time.monotonic() - t0
                if bool(p["return_start"]):
                    self.moveit.move_joints(q_start, "back to start")

        report = self._report(loc, views, skipped, visits)
        report["timings_s"] = {
            "survey": t_survey,
            "compute": t_compute,
            "visit": t_visit,
            "total": time.monotonic() - t_start,
            **{f"compute_{k}": v for k, v in loc.timings.items()},
        }
        self.pub_report.publish(String(data=json.dumps(report)))
        if str(p["save_dir"]):
            (self._run_dir / "report.json").write_text(json.dumps(report, indent=1))
            log.info(f"saved survey + report to {self._run_dir}")
        return report

    def _visit(self, loc: Any, q: np.ndarray) -> list[dict[str, Any]]:
        p = self.p
        log = self.get_logger()
        radius = {b.id: b.radius for b in self.model.bars}
        T_tcp = self._tf(p["world_frame"], p["tcp_frame"])
        targets = hover_targets(
            loc.crossings,
            radius,
            float(p["hover_clearance"]),
            float(p["approach"]),
            x_hint=T_tcp[:3, 0],
        )
        targets = visit_order(targets, T_tcp[:3, 3])
        if int(p["max_visits"]) > 0:
            targets = targets[: int(p["max_visits"])]
        out = []
        up = np.eye(4)
        for k, t in enumerate(targets):
            rec: dict[str, Any] = {
                "id": t.model_id,
                "target": t.T_world_tcp[:3, 3].tolist(),
            }
            n = -t.T_world_tcp[:3, 2]
            up[:3, 3] = n * float(p["transit"])
            T_high = t.T_world_tcp.copy()
            T_high[:3, 3] = t.T_world_tcp[:3, 3] + up[:3, 3]
            # Travel at the transit height (joint-space, collision-checked),
            # then straight down (Cartesian lines) through the pre-pose to the hover
            # pose, keeping the arm configuration; back up the same lines.
            q_high = self._ik(T_high, q)
            q_hov = None
            if q_high is not None:
                q_hov = self.moveit.solve_ik(
                    t.T_world_tcp, q_high, timeout=float(self.p["ik_timeout"])
                )
                if q_hov is not None and np.abs(q_hov - q_high).max() > 0.5:
                    q_hov = None  # would change the arm configuration on the way down
            if q_high is None or q_hov is None:
                rec["result"] = (
                    "unreachable (" + ("high" if q_high is None else "hover") + ")"
                )
                log.warning(
                    f"visit {k + 1}/{len(targets)}: crossing {t.model_id} {rec['result']}"
                )
                out.append(rec)
                continue
            self.moveit.move_joints(q_high, f"high {t.model_id}")
            q = q_high
            down = self._straight(
                t.T_world_pre, f"pre {t.model_id}"
            ) and self._straight(t.T_world_tcp, f"hover {t.model_id}")
            if down:
                self._wait_node_time(float(p["dwell"]))
                T_now = self._tf(p["world_frame"], p["tcp_frame"])
                rec["tcp"] = T_now[:3, 3].tolist()
                rec["tcp_z"] = T_now[:3, 2].tolist()
                rec["result"] = "hovered"
            else:
                rec["result"] = "unreachable (straight descent)"
                log.warning(
                    f"visit {k + 1}/{len(targets)}: crossing {t.model_id} {rec['result']}"
                )
            # Back up the same line; from the pre-pose or above, a joint move
            # to the travel pose is clear of the bars.
            at_hover = "tcp" in rec
            if at_hover and not self._straight(
                t.T_world_pre, f"retreat pre {t.model_id}"
            ):
                raise LocalizeError(f"cannot retreat from crossing {t.model_id}")
            if not self._straight(T_high, f"retreat high {t.model_id}"):
                self.moveit.move_joints(q_high, f"retreat high {t.model_id} (joint)")
            q = self._q()
            out.append(rec)
            log.info(f"visit {k + 1}/{len(targets)}: crossing {t.model_id} hovered")
        return out

    def _publish(self, loc: Any, cloud: Any, header: Header) -> None:
        g = loc.global_pose
        self.pub_pose.publish(convert.pose_stamped(g.T_world_cage, header))
        tf = TransformStamped(header=header, child_frame_id=self.p["cage_frame"])
        pm = convert.pose_msg(g.T_world_cage)
        tf.transform.translation.x = pm.position.x
        tf.transform.translation.y = pm.position.y
        tf.transform.translation.z = pm.position.z
        tf.transform.rotation = pm.orientation
        self.tf_static.sendTransform(tf)
        normals = {
            c.id: transform_points(g.T_world_cage, c.normal) - g.T_world_cage[:3, 3]
            for c in self.model.crossings
        }
        self.pub_crossings.publish(
            convert.crossing_array_msg(loc.crossings, normals, header)
        )
        self.pub_cloud.publish(convert.cloud_msg(cloud.points, header))

    def _report(
        self, loc: Any, views: list, skipped: list, visits: list
    ) -> dict[str, Any]:
        g = loc.global_pose
        return {
            "global": {
                "status": g.status,
                "reason": g.reason,
                "score": g.score,
                "margin": g.margin,
                "T_world_cage": g.T_world_cage.tolist(),
            },
            "survey": {"views": len(views), "skipped": skipped},
            "counts": loc.counts(),
            "crossings": [
                {
                    "id": r.model_id,
                    "label": self.layer[r.model_id].label
                    if r.model_id in self.layer
                    else "",
                    "status": r.status,
                    "reason": r.reason,
                    "point": None if r.point is None else r.point.tolist(),
                    "normal": None if r.normal is None else r.normal.tolist(),
                    "gap": None if np.isnan(r.gap) else r.gap,
                    "shift": None if np.isnan(r.shift) else r.shift,
                }
                for r in loc.crossings
            ],
            "visits": visits,
            "ok_ids": [r.model_id for r in loc.crossings if r.status == OK],
        }


def main() -> None:
    rclpy.init()
    node = LocalizeNode()
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()


if __name__ == "__main__":
    main()
