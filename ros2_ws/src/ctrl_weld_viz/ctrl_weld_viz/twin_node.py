"""Live Rerun digital twin: ROS 2 topics -> ``ctrl_weld.viz`` logging.

    ros2 run ctrl_weld_viz twin_node --ros-args -p mode:=web
    ros2 launch ctrl_weld_viz twin.launch.py mode:=save:data/twin.rrd

Thin node (AGENTS.md rule 2): messages are converted by
``ctrl_weld.viz.ros_convert`` and logged by ``ctrl_weld.viz.scene``. Every
entity is logged on the Rerun ``time`` timeline at the message header stamp
[s], so sim time (``use_sim_time``) and wall time both work. Topic names come
from ``configs/topics.yaml``; see ``docs/twin.md`` for parameters and layout.

Heavy streams are throttled by message time (``joint_state_hz``,
``camera_hz``, ...), the depth cloud is decimated, and every callback type is
timed (CPU and wall); the summary is logged at debug level every
``stats_period`` s and at info level on shutdown.
"""

from __future__ import annotations

import signal
import threading
from typing import Any

import numpy as np
import rclpy
from ctrl_weld.cage.model import Cage, CrossingState
from ctrl_weld.urdf import UrdfModel
from ctrl_weld.viz import live, ros_convert, scene, session
from ctrl_weld.viz.robot import RobotLogger
from rclpy.callback_groups import MutuallyExclusiveCallbackGroup
from rclpy.clock import Clock, ClockType
from rclpy.executors import ExternalShutdownException, MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import (
    DurabilityPolicy,
    HistoryPolicy,
    QoSProfile,
    ReliabilityPolicy,
)
from rclpy.time import Time
from sensor_msgs.msg import CameraInfo, Image, JointState, PointCloud2
from std_msgs.msg import String
from tf2_ros import Buffer, TransformException, TransformListener

try:  # perception messages (this workspace)
    from ctrl_weld_interfaces.msg import CageModel, CrossingArray
except ImportError:  # pragma: no cover - interfaces not built
    CageModel = CrossingArray = None  # type: ignore[assignment,misc]
try:  # MoveIt planned paths (optional)
    from moveit_msgs.msg import DisplayTrajectory
except ImportError:  # pragma: no cover - MoveIt not installed
    DisplayTrajectory = None  # type: ignore[assignment,misc]

TRANSIENT_LOCAL = QoSProfile(
    history=HistoryPolicy.KEEP_LAST,
    depth=1,
    reliability=ReliabilityPolicy.RELIABLE,
    durability=DurabilityPolicy.TRANSIENT_LOCAL,
)
SENSOR = QoSProfile(
    history=HistoryPolicy.KEEP_LAST,
    depth=2,
    reliability=ReliabilityPolicy.BEST_EFFORT,
    durability=DurabilityPolicy.VOLATILE,
)
RELIABLE = QoSProfile(depth=10)
MAX_PATH_WAYPOINTS = 300  # FK samples for the planned TCP path


class TwinNode(Node):
    """Subscribes to robot, camera, sim ground truth, perception and plans."""

    def __init__(self, **kwargs: Any) -> None:
        super().__init__("twin", **kwargs)
        p = self._declare_params()
        self.p = p
        self.stats = live.CallbackStats()
        self.topics = live.load_topics()
        self._steady = Clock(clock_type=ClockType.STEADY_TIME)
        self._robot_lock = threading.Lock()
        self.model: UrdfModel | None = None
        self.robot: RobotLogger | None = None
        self.ghost: RobotLogger | None = None
        self._last_detected: tuple | None = None  # (cage, unknown, t) for re-sends
        self.urdf_source_used = ""
        self._q: dict[str, float] = {}
        self._rgb: tuple[float, np.ndarray] | None = None
        self._color_info: tuple[np.ndarray | None, int, int] | None = None
        self._depth_info: tuple[np.ndarray | None, int, int] | None = None
        self._gt_cage: Cage | None = None
        self._gt_logged = False
        self._detected_bars: list = []
        self._pose_source: dict[str, int] = {"tf": 0, "tf_latest": 0, "fk": 0}
        self._rng = np.random.default_rng(0)
        self.limit = {
            "joint_states": live.RateLimiter(p["joint_state_hz"]),
            "color": live.RateLimiter(p["camera_hz"]),
            "depth": live.RateLimiter(p["camera_hz"]),
            "cloud": live.RateLimiter(p["cloud_hz"]),
            "scan_cloud": live.RateLimiter(p["scan_cloud_hz"]),
            "contacts": live.RateLimiter(p["contacts_hz"]),
        }

        self.rec = session.start(
            "ctrl_weld_twin",
            p["mode"],
            web_port=p["web_port"],
            ws_port=p["ws_port"],
            server_memory_limit=p["server_memory_limit"],
        )
        scene.log_world(self.rec)
        scene.style_crossing_counts(self.rec)
        scene.set_metric_style(
            "crossings/unknown", scene.COLOR_UNKNOWN, "unknown", recording=self.rec
        )
        scene.set_metric_style(
            "contacts", scene.COLOR_CONTACT, "sim contacts", recording=self.rec
        )
        if p["mode"] == "web":
            self.get_logger().info(
                f"Rerun web viewer: {session.web_url(p['web_port'], p['ws_port'])}"
            )

        self.tf_buffer = Buffer()
        self.tf_listener = TransformListener(self.tf_buffer, self)
        self._subscribe()
        self._setup_robot_source()
        self.create_timer(
            max(p["stats_period"], 0.5), self._log_stats, clock=self._steady
        )
        if p["mode"] == "web" and float(p["static_refresh_period"]) > 0:
            self.create_timer(
                float(p["static_refresh_period"]),
                self._refresh_static,
                clock=self._steady,
            )
        self.add_on_set_parameters_callback(self._on_set_parameters)

    # ------------------------------------------------------------ parameters

    def _declare_params(self) -> dict[str, Any]:
        defaults: dict[str, Any] = {
            # Rerun sink: web | save:<file.rrd> | connect[:host:port] | spawn
            "mode": "web",
            "web_port": session.DEFAULT_WEB_PORT,  # HTTP web viewer
            "ws_port": session.DEFAULT_WS_PORT,  # WebSocket data
            # Web mode buffer for late viewers. When full, the server drops the
            # oldest data, static data included (robot meshes, blueprint): a
            # page opened later showed the welcome page / "waiting for data".
            # Kept small (a late page loads it quickly) and the one-time data
            # is re-sent every static_refresh_period.
            "server_memory_limit": "300MB",
            "static_refresh_period": 10.0,  # s (steady), re-send blueprint, robot, cage; <= 0 = off
            # Robot model: auto (topic, then config after a timeout) | topic | config
            "urdf_source": "auto",
            "robot_description_timeout": 3.0,  # s (steady), auto mode only
            "robot": "gofa_crb15000_12_127",  # configs/robot/<name>
            "camera": "d405",  # configs/camera/<name>
            "weld_head": "dummy_torch",  # configs/weld_head/<name>
            "cell": "default",  # configs/cell/<name>
            # Frames
            "world_frame": "world",  # Rerun "world" (= URDF root)
            "camera_frame": "camera_color_optical_frame",  # if header.frame_id empty
            "tcp_frame": "weld_tcp",  # planned-path point and axes triad
            # Layers
            "show_ground_truth": True,  # world/gt/* (can be set at runtime)
            "show_depth_cloud": True,  # world/cloud from the depth image
            # Rate limits [Hz of message time]; <= 0 = no limit
            "joint_state_hz": 30.0,
            "camera_hz": 5.0,
            "cloud_hz": 5.0,
            "scan_cloud_hz": 1.0,
            "contacts_hz": 10.0,
            # Depth cloud
            "depth_stride": 4,  # px, use every n-th pixel in u and v
            "depth_min": 0.05,  # m
            "depth_max": 1.5,  # m
            "cloud_max_points": 20000,
            "scan_cloud_max_points": 200000,
            "jpeg_quality": 80,  # RGB stream compression, 0 = raw
            # Wrist-camera display turn, quarter turns CCW (images, K and the
            # frustum turn together; perception data is unchanged). 0 = as the
            # camera sees it (operator, 2026-11-29)
            "camera_rot90": 0,
            "stats_period": 10.0,  # s, debug log of callback costs
        }
        for name, value in defaults.items():
            self.declare_parameter(name, value)
        return {n: self.get_parameter(n).value for n in defaults}

    def _on_set_parameters(self, params: list) -> Any:
        from rcl_interfaces.msg import SetParametersResult

        for prm in params:
            if prm.name == "show_ground_truth":
                self.p["show_ground_truth"] = bool(prm.value)
                self._apply_gt_visibility()
            elif prm.name in (
                "show_depth_cloud",
                "jpeg_quality",
                "depth_stride",
                "camera_rot90",
            ):
                self.p[prm.name] = prm.value
        return SetParametersResult(successful=True)

    # ------------------------------------------------------------- wiring

    def _sub(
        self,
        msg_type: Any,
        key: str,
        default: str,
        qos: QoSProfile,
        name: str,
        cb: Any,
        group: MutuallyExclusiveCallbackGroup,
    ) -> str:
        topic = live.topic(self.topics, key, default)
        self.create_subscription(
            msg_type, topic, self.stats.wrap(name, cb), qos, callback_group=group
        )
        return topic

    def _subscribe(self) -> None:
        g_robot = MutuallyExclusiveCallbackGroup()
        g_camera = MutuallyExclusiveCallbackGroup()
        g_depth = MutuallyExclusiveCallbackGroup()
        g_other = MutuallyExclusiveCallbackGroup()
        subs = [
            (
                JointState,
                "robot.joint_states",
                "/joint_states",
                SENSOR,
                "joint_states",
                self._on_joint_state,
                g_robot,
            ),
            (
                CameraInfo,
                "camera.color_info",
                "/camera/color/camera_info",
                SENSOR,
                "color_info",
                self._on_color_info,
                g_camera,
            ),
            (
                CameraInfo,
                "camera.depth_info",
                "/camera/aligned_depth_to_color/camera_info",
                SENSOR,
                "depth_info",
                self._on_depth_info,
                g_depth,
            ),
            (
                Image,
                "camera.color_image",
                "/camera/color/image_raw",
                SENSOR,
                "color",
                self._on_color,
                g_camera,
            ),
            (
                Image,
                "camera.depth_image",
                "/camera/aligned_depth_to_color/image_raw",
                SENSOR,
                "depth",
                self._on_depth,
                g_depth,
            ),
            (
                String,
                "sim_gt.cage",
                "/sim/gt/cage",
                TRANSIENT_LOCAL,
                "gt_cage",
                self._on_gt_cage,
                g_other,
            ),
            (
                String,
                "sim_gt.contacts",
                "/sim/gt/contacts",
                RELIABLE,
                "gt_contacts",
                self._on_gt_contacts,
                g_other,
            ),
            (
                PointCloud2,
                "pipeline.scan_cloud",
                "/ctrl_weld/scan_cloud",
                SENSOR,
                "scan_cloud",
                self._on_scan_cloud,
                g_other,
            ),
        ]
        if CageModel is not None:
            subs += [
                (
                    CageModel,
                    "pipeline.cage_model",
                    "/ctrl_weld/cage_model",
                    TRANSIENT_LOCAL,
                    "cage_model",
                    self._on_cage_model,
                    g_other,
                ),
                (
                    CrossingArray,
                    "pipeline.crossings",
                    "/ctrl_weld/crossings",
                    RELIABLE,
                    "crossings",
                    self._on_crossings,
                    g_other,
                ),
            ]
        if DisplayTrajectory is not None:
            subs.append(
                (
                    DisplayTrajectory,
                    "pipeline.planned_path",
                    "/display_planned_path",
                    RELIABLE,
                    "planned_path",
                    self._on_planned_path,
                    g_other,
                )
            )
        else:
            self.get_logger().warning("moveit_msgs not found: planned paths disabled")
        for msg_type, key, default, qos, name, cb, group in subs:
            topic = self._sub(msg_type, key, default, qos, name, cb, group)
            self.get_logger().debug(f"subscribed {topic} ({msg_type.__name__})")

    # ---------------------------------------------------------------- robot

    def _setup_robot_source(self) -> None:
        source = self.p["urdf_source"]
        if source not in ("auto", "topic", "config"):
            raise ValueError(f"urdf_source must be auto|topic|config, got {source!r}")
        if source in ("auto", "topic"):
            topic = live.topic(
                self.topics, "robot.robot_description", "/robot_description"
            )
            self.create_subscription(
                String,
                topic,
                self.stats.wrap("robot_description", self._on_robot_description),
                TRANSIENT_LOCAL,
            )
        if source == "config":
            self._init_robot_from_config()
        elif source == "auto":
            self._fallback_timer = self.create_timer(
                self.p["robot_description_timeout"],
                self._robot_fallback,
                clock=self._steady,
            )

    def _robot_fallback(self) -> None:
        self._fallback_timer.cancel()
        if self.robot is None:
            self.get_logger().info(
                "no robot_description received: building the cell URDF from configs"
            )
            self._init_robot_from_config()

    def _init_robot_from_config(self) -> None:
        from ctrl_weld.description import build_cell_urdf

        p = self.p
        with self.stats.measure("urdf_build"):
            xml = build_cell_urdf(p["robot"], p["camera"], p["weld_head"], p["cell"])
        self._init_robot(xml, "config")

    def _with_sawhorses(self, xml: str) -> str:
        """Add the cell's sawhorse visuals (not in robot_description)."""
        from ctrl_weld.cell import STAND_LINK, add_cell_parts
        from ctrl_weld.hardware import load_cell_config

        if "sawhorse_" in xml or f'name="{STAND_LINK}"' not in xml:
            return xml
        try:
            cell = load_cell_config(self.p["cell"])
        except Exception as e:  # noqa: BLE001 - visuals only
            self.get_logger().warning(f"no sawhorse visuals: {e}")
            return xml
        return add_cell_parts(xml, cell, groups=("cage_support",))

    def _on_robot_description(self, msg: String) -> None:
        self._init_robot(msg.data, "topic")

    def _init_robot(self, xml: str, source: str) -> None:
        with self._robot_lock:
            if self.robot is not None:
                if source == "topic" and self.urdf_source_used == "config":
                    self.get_logger().warning(
                        "robot_description arrived after the config fallback; "
                        "keeping the config model (restart to use the topic)"
                    )
                return
            xml = self._with_sawhorses(xml)
            model = UrdfModel.from_string(xml)
            tcp = [self.p["tcp_frame"]] if self.p["tcp_frame"] in model.links else []
            robot = RobotLogger(
                model, scene.ROBOT, axes_links=tcp, axis_length=0.05, recording=self.rec
            )
            with self.stats.measure("robot_static"):
                robot.log_static()
            self.model, self.robot, self.urdf_source_used = model, robot, source
            self.get_logger().info(
                f"robot model from {source}: {model.name}, {len(model.links)} links, "
                f"joints {model.joint_names}"
            )
            if self._q:
                robot.log_joint_state(dict(self._q), time=self._now())

    def _on_joint_state(self, msg: JointState) -> None:
        self._q.update(ros_convert.joint_state_to_dict(msg))
        t = self._stamp(msg.header)
        if self.robot is None or not self.limit["joint_states"].ready(t):
            return
        self.robot.log_joint_state(dict(self._q), time=t)

    # --------------------------------------------------------------- frames

    def _now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _stamp(self, header: Any) -> float:
        t = ros_convert.stamp_to_sec(header.stamp)
        return t if t > 0 else self._now()

    def _T_world(self, frame: str, stamp: Any = None) -> np.ndarray | None:
        """``T_world_frame`` via TF (at ``stamp``, else latest), else URDF FK."""
        world = self.p["world_frame"]
        if not frame or frame == world:
            return np.eye(4)
        for key, when in (("tf", stamp), ("tf_latest", None)):
            if key == "tf" and (stamp is None or ros_convert.stamp_to_sec(stamp) <= 0):
                continue
            try:
                tf = self.tf_buffer.lookup_transform(
                    world, frame, Time.from_msg(when) if when is not None else Time()
                )
            except TransformException:
                continue
            self._pose_source[key] += 1
            return ros_convert.transform_to_matrix(tf.transform)
        model = self.model
        if model is not None and frame in model.links and model.root == world:
            self._pose_source["fk"] += 1
            return model.fk_all(dict(self._q))[frame]
        return None

    # --------------------------------------------------------------- camera

    def _on_color_info(self, msg: CameraInfo) -> None:
        self._color_info = ros_convert.camera_info_to_K(msg)

    def _on_depth_info(self, msg: CameraInfo) -> None:
        self._depth_info = ros_convert.camera_info_to_K(msg)

    def _camera_pose(self, msg: Image) -> np.ndarray | None:
        frame = msg.header.frame_id or self.p["camera_frame"]
        T = self._T_world(frame, msg.header.stamp)
        if T is None:
            self.get_logger().warning(
                f"no pose for camera frame {frame!r} yet (TF / URDF)",
                throttle_duration_sec=5.0,
            )
        return T

    def _on_color(self, msg: Image) -> None:
        t = self._stamp(msg.header)
        if not self.limit["color"].ready(t):
            return
        rgb = ros_convert.image_to_numpy(msg)
        if rgb.ndim == 2:
            rgb = np.repeat(rgb[..., None], 3, axis=2).astype(np.uint8)
        self._rgb = (t, rgb)
        T = self._camera_pose(msg)
        if T is None:
            return
        K, w, h = self._color_info or (None, msg.width, msg.height)
        scene.log_camera(
            scene.CAMERA,
            K,
            w,
            h,
            T,
            rgb=rgb,
            jpeg_quality=int(self.p["jpeg_quality"]) or None,
            rot90=int(self.p["camera_rot90"]),
            time=t,
            recording=self.rec,
        )

    def _on_depth(self, msg: Image) -> None:
        t = self._stamp(msg.header)
        if not self.limit["depth"].ready(t):
            return
        depth = ros_convert.image_to_numpy(msg)
        meter = ros_convert.depth_meter(msg.encoding)
        T = self._camera_pose(msg)
        if T is None:
            return
        # Back-projection uses the depth intrinsics (= colour ones when aligned);
        # the 2D view's Pinhole comes from the colour stream when it is known.
        color = self._color_info
        depth_info = self._depth_info
        K = depth_info[0] if depth_info is not None else None
        if K is None and color is not None:
            K = color[0]
        if color is not None and color[0] is not None:
            pin_K, w, h = color
        else:
            pin_K, w, h = K, msg.width, msg.height
        scene.log_camera(
            scene.CAMERA,
            pin_K,
            w,
            h,
            T,
            depth=depth,
            depth_meter=meter,
            rot90=int(self.p["camera_rot90"]),
            time=t,
            recording=self.rec,
        )
        if K is None or not self.p["show_depth_cloud"]:
            return
        if not self.limit["cloud"].ready(t):
            return
        with self.stats.measure("depth_cloud"):
            rgb = None
            if self._rgb is not None and abs(self._rgb[0] - t) < 0.25:
                rgb = self._rgb[1]
            pts, colors = ros_convert.backproject_depth(
                depth,
                K,
                meter=meter,
                stride=int(self.p["depth_stride"]),
                z_min=float(self.p["depth_min"]),
                z_max=float(self.p["depth_max"]),
                T_world_cam=T,
                rgb=rgb,
                max_points=int(self.p["cloud_max_points"]),
                rng=self._rng,
            )
            scene.log_point_cloud(pts, colors, scene.CLOUD, time=t, recording=self.rec)

    # ---------------------------------------------------------- ground truth

    def _on_gt_cage(self, msg: String) -> None:
        self._gt_cage = ros_convert.cage_from_json(msg.data)
        self._gt_logged = False
        self._apply_gt_visibility()

    def _apply_gt_visibility(self) -> None:
        t = self._now()
        if not self.p["show_ground_truth"]:
            scene.clear(scene.GT, time=t, recording=self.rec)
            self._gt_logged = False
            return
        cage = self._gt_cage
        if cage is None or self._gt_logged:
            return
        scene.log_cage(cage, scene.GT_CAGE, static=False, time=t, recording=self.rec)
        for state in CrossingState:
            scene.log_scalar(
                f"gt/crossings/{state.value}",
                len(cage.crossings_in(state)),
                recording=self.rec,
            )
        self._gt_logged = True
        self.get_logger().info(
            f"ground-truth cage: {len(cage.bars)} bars, {len(cage.crossings)} crossings"
        )

    def _on_gt_contacts(self, msg: String) -> None:
        t = self._now()
        if not self.p["show_ground_truth"] or not self.limit["contacts"].ready(t):
            return
        contacts = ros_convert.contacts_from_json(msg.data)
        pts = np.array([c.position for c in contacts]).reshape(-1, 3)
        scene.log_contacts(pts, [c.label for c in contacts], time=t, recording=self.rec)
        scene.log_scalar("contacts", len(contacts), recording=self.rec)
        model = self.model
        if model is None:
            return
        links = sorted(
            {b for c in contacts for b in (c.body1, c.body2) if b in model.links}
        )
        fk = model.fk_all(dict(self._q)) if links else {}
        scene.log_contacts(
            np.array([fk[n][:3, 3] for n in links]).reshape(-1, 3),
            links,
            f"{scene.GT}/contact_links",
            radius=0.03,
            recording=self.rec,
        )

    # ------------------------------------------------------------ perception

    def _frame_T(self, header: Any) -> np.ndarray | None:
        T = self._T_world(header.frame_id)
        if T is None:
            self.get_logger().warning(
                f"no transform {self.p['world_frame']} <- {header.frame_id!r}",
                throttle_duration_sec=5.0,
            )
        return T

    def _refresh_static(self) -> None:
        """Re-send the data logged once (web mode): the server buffer drops the
        oldest messages when full, so a viewer opened later would miss them."""
        import rerun as rr

        with self.stats.measure("static_refresh"):
            rr.send_blueprint(
                session.default_blueprint(),
                make_active=False,
                make_default=True,
                recording=self.rec,
            )
            scene.log_world(self.rec)
            with self._robot_lock:
                if self.robot is not None:
                    self.robot.log_static()
                if self.ghost is not None:
                    self.ghost.log_static()
            if self._last_detected is not None:
                self._log_detected(*self._last_detected)

    def _log_detected(self, cage: Cage, unknown: set[int], t: float) -> None:
        self._last_detected = (cage, unknown, t)
        scene.log_cage(cage, scene.CAGE, static=False, time=t, recording=self.rec)
        scene.log_unknown_crossings(cage, unknown, recording=self.rec)
        scene.log_crossing_counts(cage, recording=self.rec)
        scene.log_scalar("crossings/unknown", len(unknown), recording=self.rec)

    def _on_cage_model(self, msg: Any) -> None:
        T = self._frame_T(msg.header)
        if T is None:
            return
        cage, unknown = ros_convert.cage_from_cage_model(msg, T)
        self._detected_bars = cage.bars
        self._log_detected(cage, unknown, self._stamp(msg.header))

    def _on_crossings(self, msg: Any) -> None:
        T = self._frame_T(msg.header)
        if T is None:
            return
        cage, unknown = ros_convert.cage_from_crossing_array(msg, T)
        self._log_detected(cage, unknown, self._stamp(msg.header))

    def _on_scan_cloud(self, msg: PointCloud2) -> None:
        t = self._stamp(msg.header)
        if not self.limit["scan_cloud"].ready(t):
            return
        T = self._frame_T(msg.header)
        if T is None:
            return
        pts, colors = ros_convert.pointcloud2_to_numpy(
            msg, int(self.p["scan_cloud_max_points"]), self._rng
        )
        scene.log_point_cloud(
            ros_convert.transform_points(pts, T),
            colors,
            scene.SCAN_CLOUD,
            radius=0.0015,
            time=t,
            recording=self.rec,
        )

    def _on_planned_path(self, msg: Any) -> None:
        model = self.model
        if model is None:
            return
        waypoints, times = ros_convert.display_trajectory_to_waypoints(msg)
        if not waypoints:
            return
        t = self._now()
        if self.ghost is None:
            self.ghost = RobotLogger(
                model,
                scene.PLAN_GHOST,
                color=np.array(scene.COLOR_GHOST) / 255.0,
                alpha=0.35,
                recording=self.rec,
            )
            self.ghost.log_static()
        self.ghost.log_joint_state(waypoints[-1], time=t)
        tcp = self.p["tcp_frame"] if self.p["tcp_frame"] in model.links else None
        if tcp is not None:
            idx = np.unique(
                np.linspace(0, len(waypoints) - 1, MAX_PATH_WAYPOINTS).astype(int)
            )
            path = np.array([model.fk_all(waypoints[i])[tcp][:3, 3] for i in idx])
            scene.log_path(path, time=t, recording=self.rec)
        scene.log_scalar("plan_duration_s", times[-1], recording=self.rec)

    # ------------------------------------------------------------- lifecycle

    def _log_stats(self) -> None:
        self.get_logger().debug(
            f"callback cost: {self.stats.summary()}; camera pose from {self._pose_source}"
        )

    def close(self) -> None:
        """Flush the recording (finalises ``save:`` files); log callback costs."""
        self.get_logger().info(f"callback cost: {self.stats.summary()}")
        self.get_logger().info(f"camera/frame pose sources: {self._pose_source}")
        session.finish(self.rec, self.p["mode"], block=False)


def main(args: list[str] | None = None) -> None:
    rclpy.init(args=args)
    node = TwinNode()
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    try:
        executor.spin()
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        # A second SIGINT (launch + process group) must not abort the flush.
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        node.close()
        executor.shutdown()
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
