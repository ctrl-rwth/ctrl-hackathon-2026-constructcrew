"""Job node: the worker workflow executor + web UI on the sim robot.

Thin ROS layer (AGENTS.md rule 2): implements :class:`ctrl_weld.job.motion_cell.RobotIO`
and wires it to the pure executor and UI server.

- subscribes ``robot.joint_states``, ``camera.color_image`` (UI camera) and,
  with ``localizer: sim_gt`` only, ``sim_gt.cage`` (the simulator's cage pose,
  TEST ONLY: deliberate exception to AGENTS.md rule 3 until cage localization
  exists; refused unless ``/clock`` is published, i.e. a sim is running)
- sends ``robot.follow_joint_trajectory`` goals (sim joint trajectory server)
- publishes ``job.view`` (std_msgs/String JSON, latched): crossings per job
  status in the world frame, for the Rerun twin's job layer
- serves the UI at ``http://localhost:<port>`` (``configs/ui/<ui_config>.yaml``)

Parameters: ``robot``, ``weld_head``, ``cell`` (cell URDF for IK), ``params``
(``configs/job``), ``ui_config`` (``configs/ui``), ``localizer`` (``sim_gt``),
``twin`` (show the 3D tab).
"""

from __future__ import annotations

import json
import threading
import time
from typing import Any

import numpy as np
import rclpy
from builtin_interfaces.msg import Duration
from control_msgs.action import FollowJointTrajectory
from ctrl_weld.cage.model import Cage
from ctrl_weld.config import CONFIG_ROOT, load_config
from ctrl_weld.description import build_cell_urdf
from ctrl_weld.job.executor import ExecResult, Executor, Snapshot
from ctrl_weld.job.motion_cell import MotionCell
from ctrl_weld.job.params import JobParams
from ctrl_weld.planning.weld_motion import Knot, WeldMotionPlanner
from ctrl_weld.planning.weld_pose import Arm
from ctrl_weld.ui.__main__ import settings as ui_settings
from ctrl_weld.ui.backend import Backend
from ctrl_weld.ui.server import serve
from ctrl_weld.urdf import UrdfModel
from rclpy.action import ActionClient
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import Image, JointState
from std_msgs.msg import String
from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

LATCHED = QoSProfile(
    depth=1,
    durability=DurabilityPolicy.TRANSIENT_LOCAL,
    reliability=ReliabilityPolicy.RELIABLE,
)


def _topics() -> dict[str, Any]:
    import yaml

    return yaml.safe_load((CONFIG_ROOT / "topics.yaml").read_text())


def _duration(t: float) -> Duration:
    s = int(t)
    return Duration(sec=s, nanosec=round((t - s) * 1e9))


def job_view_message(snap: Snapshot, cage: Cage | None) -> dict[str, Any]:
    """Crossings per status in the world frame (pose estimate, else model placement)."""
    out: dict[str, Any] = {"groups": {}, "current": snap.current, "localized": False}
    if snap.job is None or cage is None:
        return out
    T = np.asarray(
        snap.T_world_cage if snap.T_world_cage is not None else cage.T_world_cage
    )
    out["localized"] = snap.T_world_cage is not None
    R, p = T[:3, :3], T[:3, 3]
    by_id = {c.id: c for c in cage.crossings}
    out_of_reach = set(snap.out_of_reach)
    for c in snap.job["crossings"]:
        cr = by_id[c["id"]]
        g = out["groups"].setdefault(
            c["status"], {"points": [], "normals": [], "labels": []}
        )
        g["points"].append((R @ cr.point + p).round(5).tolist())
        g["normals"].append((R @ cr.normal).round(4).tolist())
        label = f"c{c['id']} {c['label']} ({c['i']},{c['j']})"
        if c["reason"] and c["reason"] != "plan":
            label += f" {c['reason']}"
        if c["id"] in out_of_reach:
            label += " out of reach"
        g["labels"].append(label)
    return out


class JobNode(Node):
    def __init__(self) -> None:
        super().__init__("job")
        for name, default in (
            ("robot", "gofa_crb15000_12_127"),
            ("weld_head", "dummy_torch"),
            ("camera", "d405"),
            ("cell", "default"),
            ("params", "default"),
            ("ui_config", "default"),
            ("localizer", "sim_gt"),
            ("twin", True),
        ):
            self.declare_parameter(name, default)
        g = lambda n: self.get_parameter(n).value
        topics = _topics()
        self.group = ReentrantCallbackGroup()
        self._lock = threading.Lock()
        self._q: dict[str, float] | None = None
        self._q_stamp = 0.0
        self._image: Image | None = None
        self._jpeg: tuple[int, bytes] | None = None
        self._gt: np.ndarray | None = None
        self._clock_seen = False
        self._goal_handle: Any = None

        robot_cfg = load_config("robot", g("robot"))
        self.home = {k: float(v) for k, v in robot_cfg["home"].items()}
        urdf = build_cell_urdf(g("robot"), g("camera"), g("weld_head"), g("cell"))
        arm = Arm(UrdfModel.from_string(urdf), "weld_tcp")
        self.joint_names = arm.joints
        self.params = JobParams.load(g("params"))
        planner = WeldMotionPlanner(
            arm,
            velocity_scaling=float(robot_cfg["motion"]["velocity_scaling"]),
            **self.params.motion,
        )

        self.create_subscription(
            JointState, topics["robot"]["joint_states"], self._on_js, 10,
            callback_group=self.group,
        )  # fmt: skip
        self.create_subscription(
            Image, topics["camera"]["color_image"], self._on_image, 2,
            callback_group=self.group,
        )  # fmt: skip
        self.create_subscription(
            Clock, "/clock", self._on_clock, 1, callback_group=self.group
        )
        self.localizer = str(g("localizer"))
        if self.localizer == "sim_gt":
            self.create_subscription(
                String, topics["sim_gt"]["cage"], self._on_gt, LATCHED,
                callback_group=self.group,
            )  # fmt: skip
            self.get_logger().warning(
                "localizer sim_gt: the cage pose comes from the SIMULATOR GROUND TRUTH "
                "(test setup only, AGENTS.md rule 3 exception; no vision)"
            )
        else:
            raise ValueError(
                f"unknown localizer {self.localizer!r} (only sim_gt for now)"
            )
        self.fjt = ActionClient(
            self, FollowJointTrajectory, topics["robot"]["follow_joint_trajectory"],
            callback_group=self.group,
        )  # fmt: skip
        self.pub_view = self.create_publisher(String, topics["job"]["view"], LATCHED)

        self.cell = MotionCell(self, planner, self.home)
        self.executor_ = Executor(self.cell, on_change=self._on_change)
        ui = load_config("ui", g("ui_config"))
        self.backend = Backend(
            self.executor_,
            params=self.params,
            cage_template=ui.get("default_cage", "st1000_ifc"),
            camera_jpeg=self._camera_jpeg,
            robot_status=self._robot_status,
            mode="SIM",
        )
        self.camera_width = int(ui.get("camera_width", 640))
        self.executor_.start_thread()
        port = int(ui.get("port", 8080))
        self.server = serve(
            self.backend,
            host=ui.get("host", "127.0.0.1"),
            port=port,
            settings=ui_settings(ui, self.params, twin=bool(g("twin")), mode="SIM"),
        )
        self.get_logger().info(f"worker workflow UI: http://localhost:{port}")

    # ------------------------------------------------------------ callbacks
    def _on_js(self, msg: JointState) -> None:
        with self._lock:
            self._q = dict(
                zip(msg.name, (float(x) for x in msg.position), strict=False)
            )
            self._q_stamp = time.monotonic()

    def _on_image(self, msg: Image) -> None:
        with self._lock:
            self._image = msg

    def _on_clock(self, _msg: Clock) -> None:
        self._clock_seen = True

    def _on_gt(self, msg: String) -> None:
        d = json.loads(msg.data)
        with self._lock:
            self._gt = np.asarray(d["T_world_cage"], dtype=float)

    def _on_change(self, snap: Snapshot) -> None:
        cage = self.executor_.cage
        self.pub_view.publish(String(data=json.dumps(job_view_message(snap, cage))))

    # ------------------------------------------------------------ RobotIO
    def joint_positions(self) -> dict[str, float] | None:
        with self._lock:
            if self._q is None:
                return None
            return {n: self._q[n] for n in self.joint_names if n in self._q}

    def cage_pose(self) -> np.ndarray | None:
        if not self._clock_seen:
            raise RuntimeError("sim_gt localizer needs a running sim (/clock not seen)")
        deadline = time.monotonic() + 5.0
        while time.monotonic() < deadline:
            with self._lock:
                if self._gt is not None:
                    self.get_logger().warning(
                        "localize: using the SIM GROUND TRUTH cage pose"
                    )
                    return self._gt.copy()
            time.sleep(0.1)
        return None

    def run(self, knots: list[Knot]) -> ExecResult:
        if not self.fjt.wait_for_server(timeout_sec=5.0):
            return ExecResult(False, message="trajectory server not available")
        traj = JointTrajectory(joint_names=list(self.joint_names))
        for k in knots:
            traj.points.append(
                JointTrajectoryPoint(
                    positions=[float(k.q[n]) for n in self.joint_names],
                    time_from_start=_duration(k.t),
                )
            )
        goal = FollowJointTrajectory.Goal(trajectory=traj)
        done = threading.Event()
        box: dict[str, Any] = {}

        def on_goal(fut) -> None:
            gh = fut.result()
            box["gh"] = gh
            if not gh.accepted:
                done.set()
                return
            self._goal_handle = gh
            gh.get_result_async().add_done_callback(
                lambda f: (box.update(res=f.result()), done.set())
            )

        self.fjt.send_goal_async(goal).add_done_callback(on_goal)
        timeout = knots[-1].t + 30.0
        if not done.wait(timeout):
            self.cancel()
            return ExecResult(False, message="trajectory timed out")
        self._goal_handle = None
        if "res" not in box:
            return ExecResult(False, message="goal rejected")
        res = box["res"]
        code, text = res.result.error_code, res.result.error_string
        status = res.status  # action_msgs/GoalStatus
        if status == 5:  # CANCELED
            return ExecResult(False, cancelled=True)
        if code == 0 and status == 4:  # SUCCEEDED
            return ExecResult(True)
        return ExecResult(
            False, contact="contact" in text.lower(), message=text or f"error {code}"
        )

    def cancel(self) -> None:
        gh = self._goal_handle
        if gh is not None:
            gh.cancel_goal_async()

    # ------------------------------------------------------------ UI extras
    def _robot_status(self) -> dict[str, Any]:
        age = time.monotonic() - self._q_stamp if self._q_stamp else None
        return {"connected": age is not None and age < 0.5, "joint_state_age_s": age}

    def _camera_jpeg(self) -> bytes | None:
        import cv2

        with self._lock:
            img = self._image
        if img is None:
            return None
        key = img.header.stamp.sec * 1_000_000_000 + img.header.stamp.nanosec
        if self._jpeg and self._jpeg[0] == key:
            return self._jpeg[1]
        a = np.frombuffer(img.data, np.uint8).reshape(img.height, img.width, -1)
        if img.encoding == "rgb8":
            a = cv2.cvtColor(a, cv2.COLOR_RGB2BGR)
        if a.shape[1] > self.camera_width:
            h = int(a.shape[0] * self.camera_width / a.shape[1])
            a = cv2.resize(a, (self.camera_width, h), interpolation=cv2.INTER_AREA)
        ok, buf = cv2.imencode(".jpg", a, [cv2.IMWRITE_JPEG_QUALITY, 80])
        if not ok:
            return None
        self._jpeg = (key, buf.tobytes())
        return self._jpeg[1]

    def shutdown(self) -> None:
        self.server.shutdown()
        self.executor_.shutdown()


def main(args: list[str] | None = None) -> int:
    rclpy.init(args=args)
    node = JobNode()
    ex = MultiThreadedExecutor(num_threads=4)
    ex.add_node(node)
    try:
        ex.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0


__all__ = ["JobNode", "job_view_message", "main"]
