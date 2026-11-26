"""Headless smoke test client for a running ``sim_node`` (``sim_smoke``).

Checks, with timeouts: ``/joint_states`` rate, one colour + one depth frame
(+ camera_info), ``/sim/gt/cage`` (latched), real-time factor from ``/clock``,
an invalid FJT goal (INVALID_JOINTS) and a short FJT goal current -> offset ->
current (SUCCESSFUL, tracking error from feedback). Prints one JSON summary
line and exits non-zero on any failure.

    ros2 run ctrl_weld_sim sim_smoke --ros-args -p timeout:=60.0
"""

from __future__ import annotations

import json
import sys
import threading
import time

import numpy as np
import rclpy
from control_msgs.action import FollowJointTrajectory
from rclpy.action import ActionClient
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import CameraInfo, Image, JointState
from std_msgs.msg import String
from trajectory_msgs.msg import JointTrajectoryPoint

from ctrl_weld_sim.convert import duration_msg, image_to_numpy, load_topics, time_to_sec


class Smoke(Node):
    def __init__(self) -> None:
        super().__init__("sim_smoke")
        self.declare_parameter("timeout", 90.0)  # s wall, per wait
        self.declare_parameter("min_joint_state_rate", 50.0)  # Hz
        self.declare_parameter("min_rtf", 0.9)
        self.declare_parameter("offset", 0.15)  # rad added to joints 1, 4, 6
        self.timeout = float(self.get_parameter("timeout").value)
        topics = load_topics()
        self.lock = threading.Lock()
        self.js: list[tuple[float, JointState]] = []
        self.clock: list[tuple[float, float]] = []
        self.images: dict[str, object] = {}
        self.image_count: dict[str, int] = {}
        self.cage: str | None = None
        cam = topics["camera"]
        self.create_subscription(
            JointState, topics["robot"]["joint_states"], self._on_js, 50
        )
        self.create_subscription(Clock, "/clock", self._on_clock, 50)
        for key, typ in (
            ("color_image", Image),
            ("depth_image", Image),
            ("color_info", CameraInfo),
            ("depth_info", CameraInfo),
        ):
            self.create_subscription(
                typ, cam[key], lambda m, k=key: self._on_image(k, m), 2
            )
        latched = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self.create_subscription(
            String, topics["sim_gt"]["cage"], self._on_cage, latched
        )
        self.fjt = ActionClient(
            self, FollowJointTrajectory, topics["robot"]["follow_joint_trajectory"]
        )

    def _on_js(self, msg: JointState) -> None:
        with self.lock:
            self.js.append((time.monotonic(), msg))

    def _on_clock(self, msg: Clock) -> None:
        with self.lock:
            self.clock.append((time.monotonic(), time_to_sec(msg.clock)))

    def _on_image(self, key: str, msg: object) -> None:
        with self.lock:
            self.images.setdefault(key, msg)
            self.image_count[key] = self.image_count.get(key, 0) + 1

    def _on_cage(self, msg: String) -> None:
        self.cage = msg.data

    def wait(self, cond, what: str) -> None:
        end = time.monotonic() + self.timeout
        while not cond():
            if time.monotonic() > end:
                raise TimeoutError(f"timeout waiting for {what}")
            time.sleep(0.05)

    def send(self, names: list[str], points: list[JointTrajectoryPoint]):
        goal = FollowJointTrajectory.Goal()
        goal.trajectory.joint_names = names
        goal.trajectory.points = points
        errors: list[float] = []

        def on_fb(fb) -> None:
            errors.append(float(np.abs(fb.feedback.error.positions).max()))

        fut = self.fjt.send_goal_async(goal, feedback_callback=on_fb)
        self.wait(fut.done, "goal response")
        handle = fut.result()
        if not handle.accepted:
            return None, errors
        res = handle.get_result_async()
        self.wait(res.done, "goal result")
        return res.result().result, errors

    def run(self) -> dict[str, object]:
        out: dict[str, object] = {}
        self.wait(lambda: len(self.js) > 0, "/joint_states")
        n0 = len(self.js)
        t0 = time.monotonic()
        time.sleep(2.0)
        with self.lock:
            out["joint_state_hz_wall"] = (len(self.js) - n0) / (time.monotonic() - t0)
        assert out["joint_state_hz_wall"] >= float(
            self.get_parameter("min_joint_state_rate").value
        ), out

        self.wait(lambda: len(self.images) == 4, "colour + depth + camera_info")
        color = image_to_numpy(self.images["color_image"])
        depth = image_to_numpy(self.images["depth_image"])
        info = self.images["color_info"]
        assert self.images["color_image"].encoding == "rgb8"
        assert self.images["depth_image"].encoding == "16UC1"
        assert color.shape[:2] == depth.shape == (info.height, info.width)
        assert (
            self.images["depth_image"].header.frame_id == "camera_color_optical_frame"
        )
        out["image"] = [int(info.width), int(info.height)]
        with self.lock:
            c0 = self.image_count["depth_image"]
        time.sleep(2.0)
        with self.lock:
            out["camera_hz_wall"] = (self.image_count["depth_image"] - c0) / 2.0
        out["depth_valid_fraction"] = float((depth > 0).mean())
        out["depth_median_mm"] = float(np.median(depth[depth > 0]))
        assert out["depth_valid_fraction"] > 0.05

        self.wait(lambda: self.cage is not None, "/sim/gt/cage")
        cage = json.loads(self.cage)
        out["cage_crossings"] = None if cage is None else len(cage["crossings"])

        if self.clock:
            with self.lock:
                c = list(self.clock)
            w0, s0 = c[0]
            w1, s1 = c[-1]
            out["rtf_clock"] = (s1 - s0) / max(w1 - w0, 1e-6)

        self.wait(lambda: self.fjt.server_is_ready(), "FJT action server")
        with self.lock:
            js = self.js[-1][1]
        names = list(js.name)
        q0 = np.array(js.position)

        res, _ = self.send(names[:-1], [self._pt(q0[:-1], 1.0)])
        out["invalid_joints_code"] = None if res is None else int(res.error_code)
        assert res is None or res.error_code == -2, out

        off = np.zeros(len(q0))
        d = float(self.get_parameter("offset").value)
        off[[0, 3, 5]] = d
        t_send = time.monotonic()
        res, errors = self.send(
            names,
            [self._pt(q0 + off, 1.5), self._pt(q0, 3.0)],
        )
        out["fjt_wall_s"] = time.monotonic() - t_send
        out["fjt_error_code"] = None if res is None else int(res.error_code)
        out["fjt_error_string"] = None if res is None else res.error_string
        out["fjt_max_feedback_error_rad"] = max(errors) if errors else None
        assert res is not None and res.error_code == 0, out
        with self.lock:
            q1 = np.array(self.js[-1][1].position)
        out["final_error_rad"] = float(np.abs(q1 - q0).max())
        assert out["final_error_rad"] < 0.02, out

        with self.lock:
            c = list(self.clock)
        if c:
            w0, s0 = c[0]
            w1, s1 = c[-1]
            out["rtf_clock"] = (s1 - s0) / max(w1 - w0, 1e-6)
            assert out["rtf_clock"] >= float(self.get_parameter("min_rtf").value), out
        return out

    @staticmethod
    def _pt(q: np.ndarray, t: float) -> JointTrajectoryPoint:
        p = JointTrajectoryPoint()
        p.positions = [float(x) for x in q]
        p.time_from_start = duration_msg(t)
        return p


def main(args: list[str] | None = None) -> int:
    rclpy.init(args=args)
    node = Smoke()
    ex = MultiThreadedExecutor(num_threads=3)
    ex.add_node(node)
    spin = threading.Thread(target=ex.spin, daemon=True)
    spin.start()
    code = 0
    try:
        summary = node.run()
        print("SIM_SMOKE PASS " + json.dumps(summary), flush=True)
    except (AssertionError, TimeoutError) as exc:
        print(f"SIM_SMOKE FAIL {exc}", flush=True)
        code = 1
    ex.shutdown()
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()
    return code


if __name__ == "__main__":  # pragma: no cover
    sys.exit(main())
