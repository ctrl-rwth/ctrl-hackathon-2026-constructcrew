"""Passive MuJoCo window mirroring ``/joint_states`` (``sim_viewer``).

Builds the same scene as ``sim_node`` (same params) and shows it with
``mujoco.viewer`` (GLFW, needs X11: run with ``MUJOCO_GL=glfw``). Kinematic
mirror only: physics runs in ``sim_node``.
"""

from __future__ import annotations

import threading
import time

import mujoco
import mujoco.viewer
import rclpy
from ctrl_weld.sim.scene import build_cell_scene, load_cage
from rclpy.node import Node
from sensor_msgs.msg import JointState

from ctrl_weld_sim.convert import load_topics


class SimViewer(Node):
    def __init__(self) -> None:
        super().__init__("sim_viewer")
        for name, default in (
            ("robot", "gofa_crb15000_12_127"),
            ("camera", "d405"),
            ("weld_head", "dummy_torch"),
            ("cell", "default"),
            ("cage", "beam"),
            ("seed", 0),
        ):
            self.declare_parameter(name, default)
        p = {
            n: self.get_parameter(n).value
            for n in ("robot", "camera", "weld_head", "cell", "cage", "seed")
        }
        self.scene = build_cell_scene(
            p["robot"],
            p["camera"],
            p["weld_head"],
            p["cell"],
            load_cage(str(p["cage"]), int(p["seed"])),
        )
        self.data = self.scene.home_data()
        self.lock = threading.Lock()
        topic = load_topics()["robot"]["joint_states"]
        self.create_subscription(JointState, topic, self._on_js, 10)

    def _on_js(self, msg: JointState) -> None:
        adr = self.scene.robot.qpos_adr
        with self.lock:
            for name, q in zip(msg.name, msg.position, strict=False):
                if name in adr:
                    self.data.qpos[adr[name]] = q


def main(args: list[str] | None = None) -> int:
    rclpy.init(args=args)
    node = SimViewer()
    spin = threading.Thread(target=rclpy.spin, args=(node,), daemon=True)
    spin.start()
    m = node.scene.model
    with mujoco.viewer.launch_passive(m, node.data) as viewer:
        while viewer.is_running() and rclpy.ok():
            with node.lock:
                mujoco.mj_kinematics(m, node.data)
                viewer.sync()
            time.sleep(1 / 30)
    node.destroy_node()
    if rclpy.ok():
        rclpy.shutdown()
    return 0
