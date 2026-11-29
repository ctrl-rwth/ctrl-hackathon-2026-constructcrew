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
from ctrl_weld.description import build_cell_urdf
from ctrl_weld.geometry import transform_points, transform_vectors
from ctrl_weld.hardware import load_camera_config, load_cell_config, load_robot_config
from ctrl_weld.localization.assist import assist_corner, prior_from_click
from ctrl_weld.localization.global_pose import GlobalPose
from ctrl_weld.localization.model_prior import ModelPrior
from ctrl_weld.localization.params import LocalizationParams
from ctrl_weld.localization.pipeline import Localization, localize
from ctrl_weld.localization.refine import (
    OK,
    REVIEW,
    SKIP,
    RefinedCrossing,
    refine_crossings,
)
from ctrl_weld.localization.survey import survey_views
from ctrl_weld.localization.visit import (
    grid_order,
    hover_target,
    visit_order,
    weld_targets,
)
from ctrl_weld.perception.fusion import FusionParams, fuse_frames
from ctrl_weld.perception.synthetic import CameraModel, look_at
from ctrl_weld.urdf import UrdfModel
from ctrl_weld.viz.ros_convert import camera_info_to_K
from geometry_msgs.msg import PointStamped, PoseStamped, TransformStamped
from moveit_msgs.msg import DisplayTrajectory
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
from visualization_msgs.msg import Marker, MarkerArray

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
    "settle": 0.2,  # s (node time) after a stop before taking a frame
    "frame_timeout": 5.0,  # s (wall)
    "fusion_voxel": 0.002,  # m
    "visit": True,  # hover over the OK crossings after localizing
    "max_visits": 0,  # 0 = all OK crossings
    "order": "column",  # column | row (serpentine over the cage grid) | nearest (shortest path)
    "hover_clearance": 0.010,  # m, TCP above the top of the upper bar
    "approach": 0.05,  # m, pre / retreat pose above the hover pose
    "line_speed": 0.35,  # m/s, all straight moves (lift, approach into the hover / weld pose, retreats); capped by the joint limits
    "approach_speed": 0.0,  # m/s, the last straight move (pre-pose -> hover / weld pose, ends touching at weld_standoff 0); 0 = line_speed
    "lin_acc_scaling": 0.3,  # Pilz LIN acceleration scaling (of max_trans_acc 1 m/s^2): 0.07 plans under 20 deg/s^2 joint caps, 0.3 under 60 deg/s^2
    "lin_max_trans_vel": 0.5,  # m/s, pilz_cartesian_limits max_trans_vel (LIN speed = line_speed / this as scaling), TCP speed of the straight moves near the bars
    "transit": 0.18,  # m, start pose this far back from the hover / weld pose along the tool axis; joint moves between crossings, straight moves near the bars (0.12 left the start pose 55 mm above the cage: refused, 2026-11-29)
    "dwell": 0.5,  # s (node time) at each hover / weld pose
    "pose": "weld",  # hover: top-down, hover_clearance above the bar | weld: tilted weld pose (weld_tilt_deg, weld_standoff)
    "weld_tilt_deg": 35.0,  # deg, torch axis from -normal, leaning out over a quadrant
    "weld_prefer": "back",  # back: tool tip points back toward the robot base (torch over the far quadrants) | forward
    "weld_quadrant": 4,  # fixed quadrant, top view with the robot on the left (world +x right = away from the robot, +y up): 1 = (+x,+y), 2 = (-x,+y), 3 = (-x,-y), 4 = (+x,-y); the torch stands over it, 1 and 4 = tool pointing back. 0 = choose (weld_prefer, weld_quadrants)
    "weld_rolls": "90,0",  # deg, tool rolls about the wire axis to try, in this order (90 deg steps; real welds 2026-11-29 used 90, once 0)
    "weld_quadrants": 2,  # use only the first N quadrants in weld_prefer order (2 = far side only; 4 = all)
    "weld_standoff": 0.0,  # m, wire tip -> inside corner of the crossing, along the torch axis (0 = touching)
    "touch_links": "torch_nozzle",  # comma list: links allowed to touch the two bars of the crossing being welded (MoveIt ACM); all other bars and links stay checked with their margins
    "closeup": True,  # before each visit: one camera frame right above the crossing, refine it again (OK and REVIEW crossings are tried)
    "closeup_transit": 0.08,  # m, close-up taken this far back from the hover / weld pose along the tool axis (LIN forward from the travel pose; camera ~0.37 m from the crossing); 0 = from the travel pose
    "closeup_offset": 0.03,  # m, look pose shifted along the camera image x axis: the crossing appears left of the image centre, clear of the torch nozzle's depth shadow (right of centre)
    "closeup_lateral": 0.05,  # m, close-up refine: max bar offset from the scan estimate (sideways and in height)
    "closeup_tube": 0.02,
    "closeup_gap_limit": 0.0,  # m, close-up: SKIP above this gap between the bars; 0 = OFF (the gap from two noisy bar fits measured -6..+4 mm on the same real crossing, 2026-11-29)
    "closeup_rms_review": 0.0045,  # m, close-up: bar fit RMS up to this is still REVIEW (welded)  # m, close-up refine: bar points kept within this of the re-centred axis
    "closeup_fallback": True,  # close-up without enough data (not seen, few points): use the scan estimate instead of skipping
    "closeup_standoff": 0.45,  # m, camera above the crossing point for the close-up (TCP ~0.17 m above it)
    "bar_margin": 0.005,  # m, collision inflation of the measured bars
    "unmeasured_bar_margin": 0.015,  # m, ... of bars with no measured crossing (model position, up to ~13 mm off)
    "end_pose": "scan",  # at the end (also after loc-abort during the visits): scan = middle scan pose | start = start joints | none
    "ik_attempts": 4,  # extra random IK seeds per pose (pick_ik is randomised)
    "ik_timeout": 0.3,  # s per IK call (a failing call runs the full timeout)
    "reach_timeout": 0.3,  # s, quick weld-pose IK without collisions before the full search (fails fast when out of reach)
    "save_dir": "",  # if set: each run writes <save_dir>/run_<UTC time>/ (meta.json, view_NN.npz, report.json)
    "job_file": "",  # JSON progress across runs (e.g. short edge, then long edge): done crossings are not visited again; "" = off
    # Operator-assisted prior: after the survey, click the shown corner crossing
    # in the scan cloud with RViz "Publish Point"; the prior moves under the
    # click and the shift search shrinks to assist_shift (no one-bar-pitch
    # mix-up). `make loc-go` or the timeout = the normal search.
    "assist": False,
    "assist_timeout": 60.0,  # s, wait for the click
    "assist_shift": 0.04,  # m, shift search around the click (< half the 0.10 m bar pitch)
    "clicked_point_topic": "/clicked_point",  # RViz Publish Point tool (geometry_msgs/PointStamped)
    "confirm_moves": False,  # plan each move, show it (RViz + log), wait for `make loc-go` / `make loc-abort`
    "capture": True,  # False = dry run: survey motions without the camera, then visits at the PRIOR crossing positions
    "max_tool_speed": 0.2,  # m/s, peak speed of weld_tcp and tool0 along any move; faster trajectories are slowed down (time-stretched) to this. The robot safety controller stopped on a tool speed violation (2026-11-29; Manual mode allows 250 mm/s); 0 = off
    "min_survey_clearance": 0.08,
    "start_lift": 0.15,  # m, first lift the TCP straight up to this above the expected cage top  # m, refuse a survey / travel move whose TCP goes lower above the expected cage top
    "corner_views": -1,  # oblique corner views; < 0: localization config
    "weld_head": "dummy_torch",  # configs/weld_head/<name> (for the TCP path preview)
    "survey_standoff": 0.0,  # m, camera height above the prior top face; 0 = localization config
    "envelope_clearance": 0.005,  # m, survey collision box top above the prior top face (raise it on the real robot)
}


class LocalizeError(RuntimeError):
    pass


QUADRANT_XY = {1: (1.0, 1.0), 2: (-1.0, 1.0), 3: (-1.0, -1.0), 4: (1.0, -1.0)}


def _rolled(t: Any, angle: float) -> Any:
    """Hover target ``t`` with the tool rolled by ``angle`` about its z axis."""
    R = np.eye(4)
    c, si = np.cos(angle), np.sin(angle)
    R[:2, :2] = [[c, -si], [si, c]]
    return dataclasses.replace(
        t, T_world_tcp=t.T_world_tcp @ R, T_world_pre=t.T_world_pre @ R
    )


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
        sv = self.params.survey
        if float(p["survey_standoff"]) > 0:
            sv = dataclasses.replace(sv, standoff=float(p["survey_standoff"]))
        if int(p["corner_views"]) >= 0:
            sv = dataclasses.replace(sv, corner_views=int(p["corner_views"]))
        self.params = dataclasses.replace(self.params, survey=sv)
        self.urdf = UrdfModel.from_string(
            build_cell_urdf(self.robot, self.camera_cfg, p["weld_head"], self.cell)
        )
        self._load_model(str(p["cage"]))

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
        self.moveit.window = dict(self.robot.joint_window)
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
        run_group = MutuallyExclusiveCallbackGroup()
        self.create_service(
            Trigger, pipe["localize"], self._on_trigger, callback_group=run_group
        )
        # Operator UI: scan + cage pose only, then the weld visits on their own.
        self.create_service(
            Trigger, pipe["localize_scan"], self._on_scan, callback_group=run_group
        )
        self.create_service(
            Trigger, pipe["weld"], self._on_weld, callback_group=run_group
        )
        self._scan: dict[str, Any] | None = None  # last scan-only result for `weld`
        self._go = threading.Event()
        self._abort = threading.Event()
        self._in_visit = (
            False  # loc-abort during a visit: finish it (retreat), then stop
        )
        ctl = ReentrantCallbackGroup()
        self.create_service(
            Trigger, pipe["localize_go"], self._on_go, callback_group=ctl
        )
        self.create_service(
            Trigger, pipe["localize_abort"], self._on_abort, callback_group=ctl
        )
        self.pub_markers = self.create_publisher(
            MarkerArray, pipe["localize_markers"], LATCHED
        )
        self._click: PointStamped | None = None
        self._clicked = threading.Event()
        self.create_subscription(
            PointStamped,
            p["clicked_point_topic"],
            self._on_click,
            10,
            callback_group=ctl,
        )
        self.pub_display = self.create_publisher(
            DisplayTrajectory, topics["pipeline"]["planned_path"], 10
        )
        self.moveit.before_execute = self._before_execute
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

    def _on_click(self, msg: PointStamped) -> None:
        self._click = msg
        self._clicked.set()

    def _assist(self, cloud: Any, T_prior: np.ndarray) -> tuple[np.ndarray, Any]:
        """Wait for the operator's click on the corner crossing (``assist``).

        Returns the prior moved under the click and the click (world) as the
        yaw pivot, or the unchanged prior and None (no click: loc-go, timeout).
        """
        p, log = self.p, self.get_logger()
        header = Header(frame_id=p["world_frame"])
        header.stamp = self.get_clock().now().to_msg()
        self.pub_cloud.publish(convert.cloud_msg(cloud.points, header))
        cid, pc = assist_corner(self.model, T_prior)
        aid = self._job().get("reference_id")
        if aid is not None:  # reference crossing chosen in the operator UI
            cmap = {c.id: c for c in self.model.crossings}
            if int(aid) in cmap:
                cid, pc = int(aid), np.asarray(cmap[int(aid)].point, float)
        guess = transform_points(T_prior, pc[None])[0]
        label = self.layer[cid].label if cid in self.layer else str(cid)
        ball = Marker(header=header, ns="assist", id=0, type=Marker.SPHERE)
        ball.pose.position = convert._point(guess)
        ball.pose.orientation.w = 1.0
        ball.scale.x = ball.scale.y = ball.scale.z = 0.05
        ball.color.r, ball.color.g, ball.color.b, ball.color.a = 1.0, 0.0, 1.0, 0.8
        text = Marker(header=header, ns="assist", id=1, type=Marker.TEXT_VIEW_FACING)
        text.pose.position = convert._point(guess + [0.0, 0.0, 0.08])
        text.pose.orientation.w = 1.0
        text.scale.z = 0.05
        text.color.r = text.color.g = text.color.b = text.color.a = 1.0
        text.text = (
            f"click reference crossing {label} (chosen in the UI)"
            if aid is not None and cid == int(aid)
            else f"click corner crossing {label} (top layer, nearest the robot)"
        )
        self.pub_markers.publish(MarkerArray(markers=[ball, text]))
        self._clicked.clear()
        self._go.clear()
        log.warning(
            f"assist: click crossing {label} (id {cid}; magenta ball = the "
            "preset's guess) in the scan cloud with RViz 'Publish Point'; "
            f"`make loc-go` = no click (waiting {p['assist_timeout']:.0f} s)"
        )
        deadline = time.monotonic() + float(p["assist_timeout"])
        while not self._clicked.wait(0.2):
            if self._abort.is_set():
                raise LocalizeError("aborted")
            if self._go.is_set() or time.monotonic() > deadline or not rclpy.ok():
                log.warning("assist: no click, normal search")
                return T_prior, None
        msg = self._click
        P = np.array([msg.point.x, msg.point.y, msg.point.z])
        frame = msg.header.frame_id or p["world_frame"]
        if frame != p["world_frame"]:
            P = transform_points(self._tf(p["world_frame"], frame), P[None])[0]
        d = (P[:2] - guess[:2]) * 1e3
        log.info(
            f"assist: click at {np.round(P, 3).tolist()} m, "
            f"{np.hypot(*d):.0f} mm from the preset ({d.round(0).tolist()} mm)"
        )
        ball.action = Marker.DELETE
        text.action = Marker.DELETE
        self.pub_markers.publish(MarkerArray(markers=[ball, text]))
        return prior_from_click(T_prior, pc, P), P

    def _on_go(self, _req: Trigger.Request, res: Trigger.Response):
        self._go.set()
        res.success, res.message = True, "go"
        return res

    def _on_abort(self, _req: Trigger.Request, res: Trigger.Response):
        self._abort.set()
        self._go.set()
        res.success, res.message = True, "abort requested"
        return res

    # ------------------------------------------------------------ preview
    def _tcp_path(self, traj: Any) -> np.ndarray:
        jt = traj.joint_trajectory
        out = []
        for pt in jt.points:
            q = dict(zip(jt.joint_names, pt.positions, strict=False))
            out.append(self.urdf.fk_all(q)[self.p["tcp_frame"]][:3, 3])
        return np.asarray(out).reshape(-1, 3)

    def _limit_tool_speed(self, traj: Any) -> tuple[float, float]:
        """Peak speed [m/s] of weld_tcp / tool0 along ``traj``; if above
        ``max_tool_speed``, stretch the trajectory in time (same path) so it
        is not. Returns (peak speed after, stretch factor)."""
        jt = traj.joint_trajectory
        pts = jt.points
        if len(pts) < 2:
            return 0.0, 1.0
        links = (self.p["tcp_frame"], "tool0")
        t = np.array([convert.stamp_to_sec(pt.time_from_start) for pt in pts])
        P = []
        for pt in pts:
            fk = self.urdf.fk_all(dict(zip(jt.joint_names, pt.positions, strict=False)))
            P.append([fk[name][:3, 3] for name in links])
        P = np.asarray(P)  # (n, links, 3)
        dt = np.diff(t)
        ok = dt > 1e-6
        if not ok.any():
            return 0.0, 1.0
        v = np.linalg.norm(np.diff(P, axis=0), axis=2)[ok] / dt[ok, None]
        v_peak = float(v.max())
        limit = float(self.p["max_tool_speed"])
        if limit <= 0 or v_peak <= limit:
            return v_peak, 1.0
        k = 1.05 * v_peak / limit
        for pt in pts:
            s = convert.stamp_to_sec(pt.time_from_start) * k
            pt.time_from_start.sec = int(s)
            pt.time_from_start.nanosec = min(round((s - int(s)) * 1e9), 999_999_999)
            pt.velocities = [x / k for x in pt.velocities]
            pt.accelerations = [x / (k * k) for x in pt.accelerations]
        return v_peak / k, k

    def _before_execute(self, traj: Any, label: str) -> None:
        """Preview (markers, DisplayTrajectory, log with the lowest TCP height),
        the survey clearance check and, with confirm_moves, the go/abort wait."""
        log = self.get_logger()
        if self._abort.is_set() and not self._in_visit:
            raise LocalizeError("aborted")
        P = self._tcp_path(traj)
        low = float(P[:, 2].min() - self.top_z) if len(P) else float("nan")
        v_peak, slowed = self._limit_tool_speed(traj)
        pts = traj.joint_trajectory.points
        dur = convert.stamp_to_sec(pts[-1].time_from_start) if pts else 0.0
        near_bars = label.split(" ")[0] in ("pre", "hover", "retreat", "lift", "look")
        bad = not near_bars and low < float(self.p["min_survey_clearance"])
        self._show_path(P, label, low, bad)
        disp = DisplayTrajectory(trajectory=[traj])
        self.pub_display.publish(disp)
        msg = (
            f"planned {label!r}: {dur:.1f} s, TCP lowest {low * 1e3:.0f} mm "
            f"above the expected cage top, tool speed {v_peak:.2f} m/s"
            + (f" (slowed x{slowed:.2f})" if slowed > 1.0 else "")
        )
        if bad:
            raise LocalizeError(
                msg
                + f" < min_survey_clearance {self.p['min_survey_clearance']} m: refused"
            )
        if not bool(self.p["confirm_moves"]):
            log.info(msg)
            return
        self._go.clear()
        log.warning(msg + " -> `make loc-go` to run it, `make loc-abort` to stop")
        while not self._go.wait(0.2):
            if not rclpy.ok():
                raise LocalizeError("shutdown")
        if self._abort.is_set():
            raise LocalizeError("aborted by the operator")

    def _show_path(self, P: np.ndarray, label: str, low: float, bad: bool) -> None:
        header = Header(frame_id=self.p["world_frame"])
        header.stamp = self.get_clock().now().to_msg()
        line = Marker(header=header, ns="planned_tcp", id=0, type=Marker.LINE_STRIP)
        line.scale.x = 0.004
        line.color.r, line.color.g, line.color.b, line.color.a = (
            (1.0, 0.1, 0.1, 1.0) if bad else (0.1, 0.9, 0.2, 1.0)
        )
        line.points = [convert._point(p) for p in P]
        line.pose.orientation.w = 1.0
        text = Marker(
            header=header, ns="planned_tcp", id=1, type=Marker.TEXT_VIEW_FACING
        )
        text.scale.z = 0.04
        text.color.r = text.color.g = text.color.b = text.color.a = 1.0
        text.text = f"{label}: TCP lowest {low * 1e3:.0f} mm above cage top"
        text.pose.position = (
            convert._point(P[-1] + [0.0, 0.0, 0.08]) if len(P) else text.pose.position
        )
        text.pose.orientation.w = 1.0
        # Expected cage top face (prior), translucent.
        fp = self.prior.footprint()
        lo, hi = fp[:, :2].min(axis=0), fp[:, :2].max(axis=0)
        top = Marker(header=header, ns="prior_cage", id=0, type=Marker.CUBE)
        T = self.model.T_world_cage.copy()
        T[:3, 3] = transform_points(
            self.model.T_world_cage,
            [0.5 * (lo[0] + hi[0]), 0.5 * (lo[1] + hi[1]), self.prior.top_z],
        )
        top.pose = convert.pose_msg(T)
        top.scale.x, top.scale.y, top.scale.z = (
            float(hi[0] - lo[0]),
            float(hi[1] - lo[1]),
            0.004,
        )
        top.color.r, top.color.g, top.color.b, top.color.a = 1.0, 0.6, 0.0, 0.35
        self.pub_markers.publish(MarkerArray(markers=[line, text, top]))

    def _on_trigger(self, _req: Trigger.Request, res: Trigger.Response):
        return self._answer(res, self.run)

    def _on_scan(self, _req: Trigger.Request, res: Trigger.Response):
        def scan() -> dict[str, Any]:
            # Operator UI: the geometry comes from the uploaded IFC only.
            if not self._job_cage():
                raise LocalizeError(
                    "no cage model in the job file: upload the IFC first"
                )
            return self.run(visit=False)

        return self._answer(res, scan)

    def _on_weld(self, _req: Trigger.Request, res: Trigger.Response):
        return self._answer(res, self.weld)

    def _answer(self, res: Trigger.Response, fn: Any) -> Trigger.Response:
        try:
            report = fn()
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
            "cage": self.cage_name,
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

    def _straight(
        self, T_world_tcp: np.ndarray, label: str, speed: float | None = None
    ) -> bool:
        """Straight TCP line to ``T_world_tcp`` at ``line_speed``: Pilz LIN,
        else the MoveIt Cartesian path (collision-checked every 2.5 mm). False
        if neither can be planned (the robot has not moved). Execution
        failures (e.g. a contact abort) propagate."""
        p = self.p
        v = float(p["line_speed"]) if speed is None else float(speed)
        scale = min(1.0, v / float(p["lin_max_trans_vel"]))
        try:
            self.moveit.move_lin(
                T_world_tcp,
                label,
                velocity_scaling=scale,
                acceleration_scaling=float(p["lin_acc_scaling"]),
            )
            return True
        except MoveItError as exc:
            if not exc.planning_failed:
                raise
            self.get_logger().warning(f"{exc}; trying the Cartesian path")
        try:
            self.moveit.move_cartesian([T_world_tcp], label, speed=v)
        except MoveItError as exc:
            if not exc.planning_failed:
                raise
            return False
        return True

    def _ik_near(
        self, T_world_tcp: np.ndarray, q_ref: np.ndarray, max_jump: float
    ) -> np.ndarray | None:
        """IK within ``max_jump`` rad of ``q_ref`` on every joint (pick_ik is
        randomised: retried from small perturbations of ``q_ref``)."""
        rng = np.random.default_rng(1)
        seeds = [q_ref] + [
            q_ref + rng.normal(0.0, 0.05, len(q_ref))
            for _ in range(int(self.p["ik_attempts"]) + 2)
        ]
        for sd in seeds:
            q = self.moveit.solve_ik(
                T_world_tcp, sd, timeout=float(self.p["ik_timeout"])
            )
            if q is not None and np.abs(q - q_ref).max() <= max_jump:
                return q
        return None

    def _move_to(
        self, T_world_tcp: np.ndarray, seed: np.ndarray, label: str = ""
    ) -> np.ndarray | None:
        q = self._ik(T_world_tcp, seed)
        if q is None:
            return None
        self.moveit.move_joints(q, label)
        return q

    # ------------------------------------------------------------------ run
    def run(self, visit: bool | None = None) -> dict[str, Any]:
        """One round; ``visit`` overrides the ``visit`` parameter (False = scan only)."""
        if not self._run_lock.acquire(blocking=False):
            raise LocalizeError("a localization is already running")
        try:
            return self._run(visit)
        finally:
            self._run_lock.release()

    def weld(self) -> dict[str, Any]:
        """Weld visits from the last scan-only localization (operator UI)."""
        if not self._run_lock.acquire(blocking=False):
            raise LocalizeError("a localization is already running")
        try:
            s = self._scan
            if s is None or not s["loc"].global_pose.ok:
                raise LocalizeError("no OK localization: localize first")
            if s["cage"] != self.cage_name or s["job_cage"] != self._job_cage():
                raise LocalizeError(
                    "the cage model changed since the scan: localize again"
                )
            if s["plan"] != self._job().get("plan"):
                raise LocalizeError("the plan changed since the scan: localize again")
            self._abort.clear()
            self._in_visit = False
            loc, t0 = s["loc"], time.monotonic()
            self.moveit.set_objects("cage", self._bars(loc))
            visits = self._visit(loc, self._q())
            if s["q_end"] is not None:
                stopped = self._abort.is_set()
                self._abort.clear()
                self.moveit.move_joints(s["q_end"], s["end_label"])
                if stopped:
                    self._abort.set()
            report = self._report(loc, s["views"], [], visits)
            report["mode"] = "weld"
            report["timings_s"] = {"visit": time.monotonic() - t0}
            self.pub_report.publish(String(data=json.dumps(report)))
            return report
        finally:
            self._run_lock.release()

    def _job_cage(self) -> str | None:
        path = str(self.p["job_file"])
        if not path or not Path(path).exists():
            return None
        return json.loads(Path(path).read_text()).get("cage")

    def _job(self) -> dict[str, Any]:
        path = str(self.p["job_file"])
        if not path or not Path(path).exists():
            return {}
        return json.loads(Path(path).read_text())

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

    def _bars(self, loc: Any, only: Any = None, skip: Any = ()) -> list:
        """As-built bars (measured placement, world) as inflated cylinders."""
        shapes = []
        bars = [
            b
            for b in loc.as_built_bars(self.model)
            if (only is None or b.id in only) and b.id not in skip
        ]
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

    def _load_model(self, cage: str) -> None:
        """Cage model (config name or ``.ifc`` path) at the cell's prior pose."""
        model = generate_from_config(cage, 0)
        self.cage_name = cage
        self.model = place_cage(model, self.cell)  # prior pose = the cell's support
        self.prior = ModelPrior.from_cage(self.model, self.params.model.sample_step)
        self.layer = grid_indices(self.model)
        # Expected cage top (world z) from the prior: the reference for clearances.
        self.top_z = float(
            transform_points(self.model.T_world_cage, self.prior.footprint())[
                :, 2
            ].max()
        )

    def _job_model(self) -> None:
        """Use the cage of the job file (e.g. an IFC uploaded in the UI)."""
        path = str(self.p["job_file"])
        if not path or not Path(path).exists():
            return
        cage = json.loads(Path(path).read_text()).get("cage")
        if cage and cage != self.cage_name:
            self.get_logger().info(f"job file {path}: cage model {cage}")
            self._load_model(str(cage))

    def _crossing_ids(self) -> list[int]:
        from ctrl_weld.cage.grid import weld_split

        plan = self._job().get("plan")
        if plan:  # chosen in the operator UI
            known = {c.id for c in self.model.crossings}
            return [int(i) for i in plan if int(i) in known]
        which = str(self.p["crossings"])
        if which == "weld":
            return weld_split(self.model, layer="top").weld
        if which == "top":
            return [i for i, g in self.layer.items() if g.layer == "top"]
        return [c.id for c in self.model.crossings]

    def _run(self, visit: bool | None = None) -> dict[str, Any]:
        p = self.p
        log = self.get_logger()
        t_start = time.monotonic()
        self.moveit.wait_ready()
        self._job_model()
        self._abort.clear()
        self._in_visit = False
        capture = bool(p["capture"])
        if capture:
            cam, optical = self._camera_model()
        else:
            cam, optical = CameraModel.d405(0.5), "camera_color_optical_frame"
            log.warning(
                "DRY RUN (capture:=false): no camera; visits use the PRIOR positions"
            )
        T_cam_tcp = self._tf(optical, p["tcp_frame"])
        self._T_cam_tcp, self._optical, self._capture = T_cam_tcp, optical, capture
        q_start = self._q()
        self._q_start = q_start
        T_prior = self.model.T_world_cage
        views = survey_views(self.prior, T_prior, self.params.survey)
        if str(p["save_dir"]):
            stamp = time.strftime("%Y%m%d_%H%M%S", time.gmtime())
            self._run_dir = Path(str(p["save_dir"])) / f"run_{stamp}"
            self._save_meta(cam)
        # Start pose may be close above the cage (the home pose is right above
        # it on the test stand): first a straight lift to start_lift above the
        # expected top, before the envelope goes into the scene.
        T_now = self._tf(p["world_frame"], p["tcp_frame"])
        want = self.top_z + float(p["start_lift"])
        if T_now[2, 3] < want:
            T_up = T_now.copy()
            T_up[2, 3] = want
            if not self._straight(T_up, "lift"):
                raise LocalizeError(
                    f"cannot lift the TCP straight up to {want:.3f} m (world z): "
                    "jog it higher and retry"
                )
            q_start = self._q()
            self._q_start = q_start
        self.moveit.set_objects("cage_envelope", self._envelope())

        frames, used, skipped = [], [], []
        q = q_start
        t0 = time.monotonic()
        swivel = float(self.params.survey.swivel_deg)
        q_center = None
        if swivel > 0 and views:
            # One view by IK, the others: the same joints with joint_1 turned.
            q_center = self._ik(views[0] @ T_cam_tcp, q)
            if q_center is None:
                raise LocalizeError("survey view: no collision-free IK")
            views = [views[0]] * 3
        for k, T_view0 in enumerate(views):
            if q_center is not None:
                q_k = q_center.copy()
                q_k[0] += np.radians((k - 1) * swivel)
                self.moveit.move_joints(q_k, f"survey {k}")
                q_new = self._q()
                T_view = self._tf(p["world_frame"], optical)
            else:
                # Same view, camera rolled about its optical axis if IK fails
                # (the image orientation does not matter for the scan).
                q_new, T_view = None, T_view0
                for ang in (0.0, np.pi, np.pi / 2, -np.pi / 2):
                    R = np.eye(4)
                    R[:2, :2] = [
                        [np.cos(ang), -np.sin(ang)],
                        [np.sin(ang), np.cos(ang)],
                    ]
                    T_view = T_view0 @ R
                    q_new = self._move_to(T_view @ T_cam_tcp, q, f"survey {k}")
                    if q_new is not None:
                        break
            if q_new is None:
                skipped.append(k)
                log.warning(f"survey view {k}: no collision-free IK, skipped")
                continue
            q = q_new
            if not capture:
                used.append(T_view)
                continue
            self._wait_node_time(float(p["settle"]))
            depth, info = self._grab(self._now())
            T_wc = self._tf(
                p["world_frame"], depth.header.frame_id or optical, depth.header.stamp
            )
            frame = convert.frame_from_msgs(depth, info, T_wc)
            # Same range as the visibility prediction (camera max_range): the
            # D405 returns depth far beyond it, too noisy for the fit (real
            # scan 2026-11-29: score 0.09 -> 0.40 with the cut).
            frame.depth[frame.depth > cam.max_depth] = 0.0
            frames.append(frame)
            used.append(T_wc)
            if str(p["save_dir"]):
                self._save(len(frames) - 1, frames[-1], T_view)
            log.info(f"survey view {k + 1}/{len(views)} captured")
        t_survey = time.monotonic() - t0
        if not used:
            raise LocalizeError("no survey view reachable")

        t0 = time.monotonic()
        ids = self._crossing_ids()
        if capture:
            cloud = fuse_frames(
                frames, FusionParams(voxel=float(p["fusion_voxel"]), outlier_std=0.0)
            )
            T_use, pivot, params = T_prior, None, self.params
            if bool(p["assist"]):
                T_use, pivot = self._assist(cloud, T_prior)
                if pivot is not None:
                    params = dataclasses.replace(
                        params,
                        global_=dataclasses.replace(
                            params.global_, shift_search=float(p["assist_shift"])
                        ),
                    )
            t0 = time.monotonic()  # compute time without the wait
            loc = localize(
                cloud,
                self.model,
                T_use,
                used,
                cam,
                params,
                ids,
                prior=self.prior,
                pivot_world=pivot,
            )
        else:
            cloud, loc = None, self._prior_localization(ids)
        t_compute = time.monotonic() - t0
        g = loc.global_pose
        log.info(
            f"global pose {g.status} (score {g.score:.2f}, margin {g.margin:.2f}) "
            f"{g.reason}; crossings {loc.counts()}"
        )
        header = Header(frame_id=p["world_frame"])
        header.stamp = self.get_clock().now().to_msg()
        if cloud is not None:
            self._publish(loc, cloud, header)

        # Visits: straight on from the last survey pose (high above the
        # cage); the as-built bars replace the padded envelope. Otherwise
        # back to the start pose with the envelope still in the scene.
        visiting = g.ok and (bool(p["visit"]) if visit is None else visit)
        end = str(p["end_pose"])
        q_end = q_center if end == "scan" and q_center is not None else q_start
        end_label = (
            "to the middle scan pose" if q_end is not q_start else "back to start"
        )
        if not visiting and end != "none":
            self.moveit.move_joints(q_end, end_label)
        self.moveit.remove("cage_envelope")
        visits: list[dict[str, Any]] = []
        t_visit = 0.0
        if g.ok:
            self.moveit.set_objects("cage", self._bars(loc))
            if visiting:
                t0 = time.monotonic()
                visits = self._visit(loc, self._q())
                t_visit = time.monotonic() - t0
                if end != "none":
                    # loc-abort during the visits stopped after a full visit
                    # (retreated); this last move still runs.
                    stopped = self._abort.is_set()
                    self._abort.clear()
                    self.moveit.move_joints(q_end, end_label)
                    if stopped:
                        self._abort.set()

        self._scan = {
            "loc": loc,
            "views": views,
            "q_end": q_end if end != "none" else None,
            "end_label": end_label,
            "cage": self.cage_name,
            "job_cage": self._job_cage(),
            "plan": self._job().get("plan"),
        }
        report = self._report(loc, views, skipped, visits)
        report["mode"] = "full" if visiting else "scan"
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

    def _load_job(self) -> dict[str, Any]:
        path = str(self.p["job_file"])
        if path and Path(path).exists():
            job = json.loads(Path(path).read_text())
            if job.get("cage") != self.cage_name:
                raise LocalizeError(
                    f"job file {path} is for cage {job.get('cage')!r}, not {self.cage_name!r}"
                )
            job.setdefault("done", [])
            job.setdefault("visits", [])
            return job
        return {"cage": self.cage_name, "done": [], "visits": []}

    def _save_job(self, job: dict[str, Any]) -> None:
        path = str(self.p["job_file"])
        if not path:
            return
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        tmp = Path(path + ".tmp")
        tmp.write_text(json.dumps(job, indent=1))
        tmp.replace(path)

    def _prior_localization(self, ids: list[int]) -> Any:
        """Dry run: the model crossings at the prior pose, all marked OK."""
        T = self.model.T_world_cage
        g = GlobalPose("OK", T.copy(), 1.0, float("inf"), "dry run (prior)")
        out = []
        cmap = {c.id: c for c in self.model.crossings}
        for i in ids:
            c = cmap[i]
            out.append(
                RefinedCrossing(
                    c.id,
                    c.bar_ids,
                    OK,
                    ["dry run"],
                    prior_point=transform_points(T, c.point),
                    point=transform_points(T, c.point),
                    dir_a=transform_vectors(T, c.dir_a),
                    dir_b=transform_vectors(T, c.dir_b),
                    normal=transform_vectors(T, c.normal),
                    gap=0.0,
                    shift=0.0,
                )
            )
        return Localization(g, out)

    def _visit(self, loc: Any, q: np.ndarray) -> list[dict[str, Any]]:
        p = self.p
        log = self.get_logger()
        radius = {b.id: b.radius for b in self.model.bars}
        T_tcp = self._tf(p["world_frame"], p["tcp_frame"])
        closeup = bool(p["closeup"])
        ok = (OK, REVIEW) if closeup else (OK,)
        meas = {
            r.model_id: r
            for r in loc.crossings
            if r.status in ok and r.point is not None
        }
        if closeup:
            # The scan (0.65 m, ~1 cm depth noise) only fixes the cage pose and
            # the crossing IDs: every other crossing gets its close-up from the
            # global pose (model position); the close-up decides.
            T = loc.global_pose.T_world_cage
            cmap = {c.id: c for c in self.model.crossings}
            for r in loc.crossings:
                if r.model_id in meas:
                    continue
                c = cmap[r.model_id]
                meas[r.model_id] = dataclasses.replace(
                    r,
                    point=transform_points(T, c.point),
                    normal=transform_vectors(T, c.normal),
                )

        def target(r: RefinedCrossing):
            return hover_target(
                r,
                radius[r.bar_ids[1]],
                float(p["hover_clearance"]),
                float(p["approach"]),
                x_hint=T_tcp[:3, 0],
            )

        targets = [target(r) for r in meas.values()]
        job = self._load_job()
        done = set(job["done"])
        if done:
            log.info(
                f"job {p['job_file']}: {len(done)} crossings already done, skipped"
            )
        targets = [t for t in targets if t.model_id not in done]
        if str(p["order"]) in ("column", "row"):
            grid = {k: (g.i, g.j) for k, g in self.layer.items()}
            targets = grid_order(targets, grid, T_tcp[:3, 3], by=str(p["order"]))
        else:
            targets = visit_order(targets, T_tcp[:3, 3])
        if int(p["max_visits"]) > 0:
            targets = targets[: int(p["max_visits"])]
        out = []
        weld = str(p["pose"]) == "weld"
        last_roll = None  # first crossing: weld_rolls order
        touch_links = [x.strip() for x in str(p["touch_links"]).split(",") if x.strip()]
        touch = weld and bool(touch_links)
        if touch:
            self.moveit.allow_collisions(touch_links, "target_bars", True)
        for k, t in enumerate(targets):
            if self._abort.is_set():
                log.warning(
                    f"stopped by loc-abort after {k}/{len(targets)} visits "
                    "(done crossings saved in the job file)"
                )
                break
            self._in_visit = True
            rec: dict[str, Any] = {
                "id": t.model_id,
                "target": t.T_world_tcp[:3, 3].tolist(),
            }
            # Travel pose `transit` back along the tool axis (top-down: straight
            # above), joint move there (collision-checked), then straight lines
            # along the tool axis through the pre-pose to the hover / weld pose
            # (same arm configuration); back out the same lines.
            r_use = meas[t.model_id]
            if touch:
                # The two bars of this crossing: own object that the nozzle may
                # touch; every other bar stays in "cage".
                ab = set(r_use.bar_ids)
                self.moveit.set_objects("cage", self._bars(loc, skip=ab))
                self.moveit.set_objects("target_bars", self._bars(loc, only=ab))

            def candidates(r: RefinedCrossing) -> list:
                if not weld:
                    return [target(r)]
                return weld_targets(
                    r,
                    radius[r.bar_ids[0]],
                    radius[r.bar_ids[1]],
                    float(p["weld_tilt_deg"]),
                    float(p["weld_standoff"]),
                    float(p["approach"]),
                    prefer=str(p["weld_prefer"]),
                    quadrant_xy=QUADRANT_XY.get(int(p["weld_quadrant"])),
                )[: max(1, int(p["weld_quadrants"]))]

            cands = candidates(r_use)
            # Candidate (quadrant) x tool roll about its axis: the first for
            # which the travel pose has IK and the straight approach plans
            # from it (plan only).
            allowed = [
                round(float(x) / 90.0) % 4
                for x in str(p["weld_rolls"]).split(",")
                if x.strip()
            ] or [0]
            q_high = None
            roll = 0.0
            # Quick check first: weld pose without collisions from the current
            # and the start joints; none -> out of reach, skip the full search.
            seeds = [q] + ([self._q_start] if self._q_start is not None else [])
            reach = any(
                self.moveit.solve_ik(
                    _rolled(c, r * np.pi / 2).T_world_tcp,
                    sd,
                    timeout=float(p["reach_timeout"]),
                    avoid_collisions=False,
                )
                is not None
                for c in cands
                for r in allowed
                for sd in seeds
            )
            # last roll that worked first (fixed quadrant: usually the same)
            rolls = [last_roll] if last_roll in allowed else []
            rolls += [r for r in allowed if r not in rolls]
            for cand in cands if reach else []:
                for k_roll in rolls:
                    roll = k_roll * np.pi / 2
                    tr = _rolled(cand, roll)
                    Th = tr.T_world_tcp.copy()
                    Th[:3, 3] -= tr.T_world_tcp[:3, 2] * float(p["transit"])
                    qh = self._ik(Th, q)
                    if qh is not None and self.moveit.cartesian_ok(
                        [tr.T_world_pre, tr.T_world_tcp], qh
                    ):
                        t, T_high, q_high = tr, Th, qh
                        rec["roll_deg"] = 90 * k_roll
                        last_roll = k_roll
                        break
                if q_high is not None:
                    break
            rec["target"] = t.T_world_tcp[:3, 3].tolist()
            if q_high is None:
                rec["result"] = (
                    "unreachable (no straight descent)"
                    if reach
                    else "unreachable (out of reach)"
                )
                log.warning(
                    f"visit {k + 1}/{len(targets)}: crossing {t.model_id} {rec['result']}"
                )
                out.append(rec)
                continue
            self.moveit.move_joints(q_high, f"high {t.model_id}")
            q = q_high
            if closeup:
                # Close-up from the travel pose itself (already in the weld /
                # hover orientation, camera ~0.45 m from the crossing), then
                # the same quadrant and roll at the refined crossing.
                ct = float(p["closeup_transit"])
                if 0.0 < ct < float(p["transit"]):
                    T_look = t.T_world_tcp.copy()
                    T_look[:3, 3] -= t.T_world_tcp[:3, 2] * ct
                    # camera image x axis in world (camera = TCP @ inv(T_cam_tcp))
                    x_cam = (T_look @ np.linalg.inv(self._T_cam_tcp))[:3, 0]
                    T_look[:3, 3] += x_cam * float(p["closeup_offset"])
                    self._straight(T_look, f"look {t.model_id}")
                r2, why, _ = self._closeup(loc, r_use, q, move=False)
                rec["closeup"] = why
                if (
                    r2 is None
                    and bool(p["closeup_fallback"])
                    and ("not seen" in why or "few points" in why)
                ):
                    r2 = r_use
                    rec["closeup"] = why + " -> scan estimate"
                    log.warning(f"crossing {t.model_id}: {rec['closeup']}")
                if r2 is None:
                    # back up to the travel pose before the next move
                    if not self._straight(T_high, f"retreat high {t.model_id}"):
                        self.moveit.move_joints(
                            q_high, f"retreat high {t.model_id} (joint)"
                        )
                    rec["result"] = f"not welded ({why})"
                    log.warning(
                        f"visit {k + 1}/{len(targets)}: crossing {t.model_id} {rec['result']}"
                    )
                    out.append(rec)
                    continue
                z0 = t.T_world_tcp[:3, 2]
                t = _rolled(
                    max(candidates(r2), key=lambda c: float(c.T_world_tcp[:3, 2] @ z0)),
                    roll,
                )
                rec["target"] = t.T_world_tcp[:3, 3].tolist()
            # One straight move into the hover / weld pose (from the look pose
            # or the travel pose; no stop at the pre-pose); with an
            # approach_speed, through the pre-pose with the slow last part.
            if float(p["approach_speed"]) > 0:
                down = self._straight(
                    t.T_world_pre, f"pre {t.model_id}"
                ) and self._straight(
                    t.T_world_tcp, f"hover {t.model_id}", float(p["approach_speed"])
                )
            else:
                down = self._straight(t.T_world_tcp, f"hover {t.model_id}")
            if down:
                self._wait_node_time(float(p["dwell"]))
                T_now = self._tf(p["world_frame"], p["tcp_frame"])
                rec["tcp"] = T_now[:3, 3].tolist()
                rec["tcp_z"] = T_now[:3, 2].tolist()
                rec["q"] = self._q().tolist()
                rec["result"] = "welded (mock)" if weld else "hovered"
                job["done"].append(int(t.model_id))
                job["visits"].append({**rec, "cell": p["cell"], "time": time.time()})
                self._save_job(job)
            else:
                rec["result"] = "unreachable (straight descent)"
                log.warning(
                    f"visit {k + 1}/{len(targets)}: crossing {t.model_id} {rec['result']}"
                )
            # Back up the same line; from the pre-pose or above, a joint move
            # to the travel pose is clear of the bars.
            at_hover = "tcp" in rec
            if not self._straight(T_high, f"retreat high {t.model_id}"):
                if at_hover and not self._straight(
                    t.T_world_pre, f"retreat pre {t.model_id}"
                ):
                    raise LocalizeError(f"cannot retreat from crossing {t.model_id}")
                if not self._straight(T_high, f"retreat high {t.model_id}"):
                    self.moveit.move_joints(
                        q_high, f"retreat high {t.model_id} (joint)"
                    )
            q = self._q()
            out.append(rec)
            log.info(
                f"visit {k + 1}/{len(targets)}: crossing {t.model_id} {rec['result']}"
            )
            self._in_visit = False
        self._in_visit = False
        if touch:
            self.moveit.remove("target_bars")
            self.moveit.set_objects("cage", self._bars(loc))
        return out

    def _closeup(
        self, loc: Any, r: RefinedCrossing, q: np.ndarray, move: bool = True
    ) -> tuple[RefinedCrossing | None, str, np.ndarray]:
        """One frame of crossing ``r`` (``move``: first put the camera
        ``closeup_standoff`` right above it; else from where the robot is),
        refine this crossing again (global pose kept). Returns the new
        measurement (None if SKIP), a note and the joints."""
        p = self.p
        point, n = r.point, r.normal
        q_new = q
        if move:
            eye = point + n * float(p["closeup_standoff"])
            T_cam = look_at(eye, point, (1.0, 0.0, 0.0))
            q_new = self._move_to(T_cam @ self._T_cam_tcp, q, f"look {r.model_id}")
            if q_new is None:
                return None, "close-up pose unreachable", q
        if not self._capture:
            return r, "dry run", q_new
        self._wait_node_time(float(p["settle"]))
        depth, info = self._grab(self._now())
        T_wc = self._tf(
            p["world_frame"], depth.header.frame_id or self._optical, depth.header.stamp
        )
        frame = convert.frame_from_msgs(depth, info, T_wc)
        if str(p["save_dir"]):
            self._run_dir.mkdir(parents=True, exist_ok=True)
            np.savez_compressed(
                self._run_dir / f"closeup_{r.model_id}.npz",
                depth=frame.depth,
                K=frame.K,
                T_world_cam=frame.T_world_cam,
                point=point,
                normal=n,
                T_world_cage=loc.global_pose.T_world_cage,
                joints=self._q(),
            )
        cloud = fuse_frames(
            [frame],
            FusionParams(voxel=float(p["fusion_voxel"]), outlier_std=0.0),
        )
        # Wider search than the scan refine: the scan estimate was 1-3 cm off
        # at the weld pose (real close-ups 2026-11-29, mostly in height).
        rp = dataclasses.replace(
            self.params.refine,
            lateral=float(p["closeup_lateral"]),
            normal_window=float(p["closeup_lateral"]),
            tube=float(p["closeup_tube"]),
            gap_limit=float(p["closeup_gap_limit"]),
            rms_review=float(p["closeup_rms_review"]),
        )
        res = refine_crossings(
            cloud, self.model, loc.global_pose.T_world_cage, rp, [r.model_id]
        )
        # OK or REVIEW (measured, e.g. fit RMS just over the OK gate at this
        # range) is visited; SKIP (gap, missing or wrong bar, not seen) is not.
        if not res or res[0].status == SKIP or res[0].point is None:
            why = res[0].reason if res else "no result"
            return None, f"close-up {res[0].status if res else 'SKIP'}: {why}", q_new
        moved = float(np.linalg.norm(res[0].point - point))
        note = f"close-up {res[0].status} (moved {1e3 * moved:.1f} mm)"
        if res[0].status != OK:
            note += f": {res[0].reason}"
        return res[0], note, q_new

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
