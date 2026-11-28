"""sim_node in-process: topics, FollowJointTrajectory, reset (needs Docker + EGL)."""

import json
import threading
import time

import numpy as np
import pytest

pytest.importorskip("ctrl_weld")

import rclpy
from control_msgs.action import FollowJointTrajectory
from ctrl_weld_sim import convert
from ctrl_weld_sim.node import SimNode
from rclpy.action import ActionClient
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from sensor_msgs.msg import Image, JointState
from std_msgs.msg import String
from std_srvs.srv import Trigger
from trajectory_msgs.msg import JointTrajectoryPoint

TOPICS = convert.load_topics()


class Client(Node):
    def __init__(self) -> None:
        super().__init__("sim_test_client")
        self.msgs: dict[str, list] = {
            "js": [],
            "color": [],
            "depth": [],
            "cage": [],
            "contacts": [],
        }
        cam = TOPICS["camera"]
        self.create_subscription(
            JointState, TOPICS["robot"]["joint_states"], self.msgs["js"].append, 10
        )
        self.create_subscription(
            Image, cam["color_image"], self.msgs["color"].append, 2
        )
        self.create_subscription(
            Image, cam["depth_image"], self.msgs["depth"].append, 2
        )
        latched = QoSProfile(
            depth=1,
            reliability=ReliabilityPolicy.RELIABLE,
            durability=DurabilityPolicy.TRANSIENT_LOCAL,
        )
        self.create_subscription(
            String, TOPICS["sim_gt"]["cage"], self.msgs["cage"].append, latched
        )
        self.create_subscription(
            String, TOPICS["sim_gt"]["contacts"], self.msgs["contacts"].append, 10
        )
        self.fjt = ActionClient(
            self, FollowJointTrajectory, TOPICS["robot"]["follow_joint_trajectory"]
        )
        self.reset = self.create_client(Trigger, TOPICS["sim"]["reset"])


def wait(cond, timeout=30.0) -> None:
    end = time.monotonic() + timeout
    while not cond():
        assert time.monotonic() < end, "timeout"
        time.sleep(0.02)


@pytest.fixture(scope="module")
def graph():
    rclpy.init()
    sim = SimNode(cage="mat", camera_decimation=4, camera_rate=10.0, rtf=2.0)
    client = Client()
    ex = MultiThreadedExecutor(num_threads=6)
    ex.add_node(sim)
    ex.add_node(client)
    thread = threading.Thread(target=ex.spin, daemon=True)
    thread.start()
    yield sim, client
    ex.shutdown()
    sim.shutdown()
    sim.destroy_node()
    client.destroy_node()
    rclpy.shutdown()


def point(q, t) -> JointTrajectoryPoint:
    p = JointTrajectoryPoint()
    p.positions = [float(x) for x in q]
    p.time_from_start = convert.duration_msg(t)
    return p


def send(client: Client, names, points, cancel_after: float | None = None):
    goal = FollowJointTrajectory.Goal()
    goal.trajectory.joint_names = list(names)
    goal.trajectory.points = points
    fb = []
    fut = client.fjt.send_goal_async(goal, feedback_callback=fb.append)
    wait(fut.done)
    handle = fut.result()
    assert handle.accepted
    if cancel_after is not None:
        time.sleep(cancel_after)
        handle.cancel_goal_async()
    res = handle.get_result_async()
    wait(res.done, 60.0)
    return res.result(), fb


def test_topics(graph) -> None:
    sim, client = graph
    wait(
        lambda: (
            client.msgs["js"]
            and client.msgs["depth"]
            and client.msgs["color"]
            and client.msgs["cage"]
        )
    )
    js = client.msgs["js"][-1]
    assert list(js.name) == list(sim.runner.joint_names)
    depth = convert.image_to_numpy(client.msgs["depth"][-1])
    color = convert.image_to_numpy(client.msgs["color"][-1])
    cfg = sim.scene.camera_cfg
    assert depth.shape == (cfg.color.height // 4, cfg.color.width // 4)
    assert color.shape == (*depth.shape, 3)
    assert client.msgs["depth"][-1].header.frame_id == "camera_color_optical_frame"
    assert (depth > 0).any()  # coverage depends on the cell (nothing under the cage)
    cage = json.loads(client.msgs["cage"][0].data)
    assert len(cage["crossings"]) == len(sim.scene.cage.crossings)
    wait(lambda: client.msgs["contacts"])
    assert "contacts" in json.loads(client.msgs["contacts"][-1].data)


def test_follow_joint_trajectory(graph) -> None:
    sim, client = graph
    wait(lambda: client.fjt.server_is_ready())
    names = list(sim.runner.joint_names)
    q0 = sim.runner.positions()
    off = np.array([0.1, 0, 0, 0.2, 0, 0.2])
    res, fb = send(client, names, [point(q0 + off, 1.0), point(q0, 2.0)])
    assert res.result.error_code == 0, res.result.error_string
    assert res.status == 4  # SUCCEEDED
    assert fb and max(np.abs(f.feedback.error.positions).max() for f in fb) < 0.01
    # Joint names in another order are fine; missing joints are not.
    res, _ = send(client, names[::-1], [point((q0 + off)[::-1], 1.0)])
    assert res.result.error_code == 0
    res, _ = send(client, names[:5], [point(q0[:5], 1.0)])
    assert res.result.error_code == FollowJointTrajectory.Result.INVALID_JOINTS
    assert res.status == 6  # ABORTED
    # Outside the joint limits.
    bad = q0.copy()
    bad[0] = 100.0
    res, _ = send(client, names, [point(bad, 1.0)])
    assert res.result.error_code == FollowJointTrajectory.Result.INVALID_GOAL


def test_cancel_and_reset(graph) -> None:
    sim, client = graph
    names = list(sim.runner.joint_names)
    q0 = sim.runner.positions()
    q1 = q0.copy()
    q1[0] += 0.5
    res, _ = send(client, names, [point(q1, 3.0)], cancel_after=0.5)
    assert res.status == 5  # CANCELED
    moved = sim.runner.positions()
    assert 0.0 < moved[0] - q0[0] < 0.5
    wait(lambda: client.reset.service_is_ready())
    fut = client.reset.call_async(Trigger.Request())
    wait(fut.done)
    assert fut.result().success
    np.testing.assert_allclose(
        sim.runner.positions(),
        [sim.runner.start_positions[j] for j in names],
        atol=1e-3,
    )
