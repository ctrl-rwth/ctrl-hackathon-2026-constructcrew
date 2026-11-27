"""Fake sim/perception publishers to run the twin without MuJoCo (test harness).

    ros2 run ctrl_weld_viz twin_fake_sources
    ros2 launch ctrl_weld_viz twin_fake.launch.py      # + robot_state_publisher + twin

Publishes, with names from ``configs/topics.yaml`` and wall-clock stamps:

- ``/joint_states``: a smooth sweep over the cage (``ctrl_weld.viz.demo.joint_sweep``);
- ``/sim/gt/cage``: a generated cage (``generate_from_config(cage, seed)``), JSON,
  transient local;
- colour ``rgb8`` + aligned depth ``16UC1`` [mm, 0 = invalid] + both
  camera_infos in ``camera_color_optical_frame``, rendered by splatting points
  sampled on the bar surfaces (``ctrl_weld.viz.demo.render_camera``);
- ``/sim/gt/contacts``: torch-nozzle contacts when the TCP is near a bar (JSON);
- with ``fake_perception``: a noisy ``CageModel`` and ``CrossingArray`` derived
  from the ground truth (open crossings turn welded one by one, one crossing
  is UNKNOWN), the accumulated ``/ctrl_weld/scan_cloud`` and a
  ``DisplayTrajectory`` preview of the sweep.

Everything here is fake: the "perception" is ground truth plus noise, only to
exercise the twin's display paths (AGENTS.md rule 3 still holds for real code).
"""

from __future__ import annotations

import json
import signal
from typing import Any

import numpy as np
import rclpy
from builtin_interfaces.msg import Duration, Time
from ctrl_weld.cage.generator import generate_from_config
from ctrl_weld.cage.model import Cage, CrossingState
from ctrl_weld.hardware import load_camera_config, load_robot_config
from ctrl_weld.urdf import UrdfModel
from ctrl_weld.viz import demo, live, ros_convert
from geometry_msgs.msg import Point, Vector3
from rclpy.executors import ExternalShutdownException
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from scipy.spatial import cKDTree
from sensor_msgs.msg import CameraInfo, Image, JointState, PointCloud2
from sensor_msgs_py import point_cloud2
from std_msgs.msg import Header, String

TRANSIENT_LOCAL = QoSProfile(
    depth=1,
    reliability=ReliabilityPolicy.RELIABLE,
    durability=DurabilityPolicy.TRANSIENT_LOCAL,
)


def _stamp(t: float) -> Time:
    sec, nanosec = ros_convert.sec_to_stamp_fields(t)
    return Time(sec=sec, nanosec=nanosec)


class FakeSources(Node):
    def __init__(self) -> None:
        super().__init__("twin_fake_sources")
        defaults: dict[str, Any] = {
            "robot": "gofa_crb15000_12_127",  # configs/robot/<name>
            "camera": "d405",  # configs/camera/<name> (intrinsics)
            "weld_head": "dummy_torch",
            "cell": "default",
            "cage": "mat",  # configs/cage/<name> for the generator
            "seed": 0,
            "sweep_period": 20.0,  # s, one full joint sweep
            "joint_rate": 100.0,  # Hz
            "camera_rate": 10.0,  # Hz
            "image_scale": 0.5,  # x camera config resolution (splat density)
            "surface_points": 150000,  # bar surface samples for the renderer
            "fake_perception": True,
            "perception_rate": 1.0,  # Hz, CrossingArray + scan cloud
            "contacts_rate": 5.0,  # Hz
            "plan_rate": 0.5,  # Hz, DisplayTrajectory
            "camera_frame": "camera_color_optical_frame",
            "world_frame": "world",
            "tcp_frame": "weld_tcp",
        }
        for k, v in defaults.items():
            self.declare_parameter(k, v)
        p = {k: self.get_parameter(k).value for k in defaults}
        self.p = p
        topics = live.load_topics()

        def name(key: str, default: str) -> str:
            return live.topic(topics, key, default)

        from ctrl_weld.description import build_cell_urdf

        self.model = UrdfModel.from_string(
            build_cell_urdf(p["robot"], p["camera"], p["weld_head"], p["cell"])
        )
        self.joint_names = list(load_robot_config(p["robot"]).joint_names)
        cam = load_camera_config(p["camera"])
        s = float(p["image_scale"])
        self.width = round(cam.color.width * s)
        self.height = round(cam.color.height * s)
        self.K = cam.K.copy()
        self.K[:2] *= s
        self.near, self.far = cam.min_range, max(cam.max_range, 0.6)
        self.rng = np.random.default_rng(int(p["seed"]))
        self.cage = generate_from_config(p["cage"], int(p["seed"]))
        self.surface = demo.sample_bar_surfaces(
            self.cage, int(p["surface_points"]), self.rng
        )
        self.surface_tree = cKDTree(self.surface)
        self.scan = np.zeros((0, 3), np.float32)
        self.t0 = self._now()
        self._welded: set[int] = set()

        self.pub_js = self.create_publisher(
            JointState, name("robot.joint_states", "/joint_states"), 10
        )
        self.pub_rgb = self.create_publisher(
            Image, name("camera.color_image", "/camera/color/image_raw"), 5
        )
        self.pub_rgb_info = self.create_publisher(
            CameraInfo, name("camera.color_info", "/camera/color/camera_info"), 5
        )
        self.pub_depth = self.create_publisher(
            Image,
            name("camera.depth_image", "/camera/aligned_depth_to_color/image_raw"),
            5,
        )
        self.pub_depth_info = self.create_publisher(
            CameraInfo,
            name("camera.depth_info", "/camera/aligned_depth_to_color/camera_info"),
            5,
        )
        self.pub_gt = self.create_publisher(
            String, name("sim_gt.cage", "/sim/gt/cage"), TRANSIENT_LOCAL
        )
        self.pub_contacts = self.create_publisher(
            String, name("sim_gt.contacts", "/sim/gt/contacts"), 10
        )
        self.pub_gt.publish(String(data=json.dumps(self.cage.to_dict())))
        self.create_timer(1.0 / p["joint_rate"], self._tick_joints)
        self.create_timer(1.0 / p["camera_rate"], self._tick_camera)
        self.create_timer(1.0 / p["contacts_rate"], self._tick_contacts)
        if p["fake_perception"]:
            from ctrl_weld_interfaces.msg import CageModel, CrossingArray
            from moveit_msgs.msg import DisplayTrajectory

            self._msgs = (CageModel, CrossingArray, DisplayTrajectory)
            self.pub_model = self.create_publisher(
                CageModel,
                name("pipeline.cage_model", "/ctrl_weld/cage_model"),
                TRANSIENT_LOCAL,
            )
            self.pub_crossings = self.create_publisher(
                CrossingArray, name("pipeline.crossings", "/ctrl_weld/crossings"), 10
            )
            self.pub_scan = self.create_publisher(
                PointCloud2, name("pipeline.scan_cloud", "/ctrl_weld/scan_cloud"), 2
            )
            self.pub_plan = self.create_publisher(
                DisplayTrajectory,
                name("pipeline.planned_path", "/display_planned_path"),
                10,
            )
            self._detected = self._noisy_cage()
            self.create_timer(1.0 / p["perception_rate"], self._tick_perception)
            self.create_timer(1.0 / p["plan_rate"], self._tick_plan)
        self.get_logger().info(
            f"fake sources: cage {p['cage']}/{p['seed']} "
            f"({len(self.cage.crossings)} crossings), camera {self.width}x{self.height}"
        )

    # ------------------------------------------------------------- helpers

    def _now(self) -> float:
        return self.get_clock().now().nanoseconds * 1e-9

    def _q(self, t: float) -> dict[str, float]:
        sweep = demo.joint_sweep(t - self.t0, float(self.p["sweep_period"]))
        # demo.joint_sweep is keyed joint_1..joint_6; map onto the robot config.
        return {n: float(v) for n, v in zip(self.joint_names, sweep.values())}

    def _header(self, t: float, frame: str) -> Header:
        return Header(stamp=_stamp(t), frame_id=frame)

    # -------------------------------------------------------------- timers

    def _tick_joints(self) -> None:
        t = self._now()
        q = self._q(t)
        self.pub_js.publish(
            JointState(
                header=self._header(t, ""), name=list(q), position=list(q.values())
            )
        )

    def _camera_info(self, header: Header) -> CameraInfo:
        P = np.zeros((3, 4))
        P[:, :3] = self.K
        return CameraInfo(
            header=header,
            width=self.width,
            height=self.height,
            distortion_model="plumb_bob",
            d=[0.0] * 5,
            k=self.K.reshape(-1).tolist(),
            r=np.eye(3).reshape(-1).tolist(),
            p=P.reshape(-1).tolist(),
        )

    def _tick_camera(self) -> None:
        t = self._now()
        T = self.model.fk_all(self._q(t))[self.p["camera_frame"]]
        depth, rgb, visible = demo.render_camera(
            self.surface,
            T,
            self.rng,
            K=self.K,
            width=self.width,
            height=self.height,
            near=self.near,
            far=self.far,
        )
        header = self._header(t, self.p["camera_frame"])
        self.pub_rgb.publish(
            Image(
                header=header,
                height=self.height,
                width=self.width,
                encoding="rgb8",
                is_bigendian=0,
                step=self.width * 3,
                data=rgb.tobytes(),
            )
        )
        self.pub_depth.publish(
            Image(
                header=header,
                height=self.height,
                width=self.width,
                encoding="16UC1",
                is_bigendian=0,
                step=self.width * 2,
                data=depth.astype("<u2").tobytes(),
            )
        )
        info = self._camera_info(header)
        self.pub_rgb_info.publish(info)
        self.pub_depth_info.publish(info)
        if self.p["fake_perception"] and len(visible):
            keep = visible[self.rng.choice(len(visible), min(len(visible), 3000))]
            self.scan = np.concatenate([self.scan, keep.astype(np.float32)])[-80000:]

    def _tick_contacts(self) -> None:
        t = self._now()
        tcp = self.model.fk_all(self._q(t))[self.p["tcp_frame"]][:3, 3]
        dist, i = self.surface_tree.query(tcp)
        contacts = []
        if dist < 0.015:  # m: nozzle tip "touching" a bar
            contacts.append(
                {
                    "pos": self.surface[i].tolist(),
                    "body1": "torch_nozzle",
                    "body2": "cage",
                    "dist": float(dist - 0.015),
                }
            )
        self.pub_contacts.publish(String(data=json.dumps({"contacts": contacts})))

    # ---------------------------------------------------------- perception

    def _noisy_cage(self) -> Cage:
        d = self.cage.to_dict()
        for b in d["bars"]:
            b["points"] = (
                np.asarray(b["points"])
                + self.rng.normal(0, 0.002, (len(b["points"]), 3))
            ).tolist()
        return Cage.from_dict(d)

    def _crossing_msgs(self) -> list[Any]:
        from ctrl_weld_interfaces.msg import Crossing as CrossingMsg

        T = self.cage.T_world_cage
        R = T[:3, :3]
        out = []
        for k, c in enumerate(self._detected.crossings):
            p = R @ c.point + T[:3, 3]
            state = ros_convert.STATE_TO_MSG[c.state]
            if c.id in self._welded:
                state = ros_convert.MSG_STATE_WELDED
            if k == 0:
                state = ros_convert.MSG_STATE_UNKNOWN
            out.append(
                CrossingMsg(
                    id=c.id,
                    bar_ids=list(c.bar_ids),
                    point=Point(x=p[0], y=p[1], z=p[2]),
                    dir_a=Vector3(**dict(zip("xyz", (R @ c.dir_a).tolist()))),
                    dir_b=Vector3(**dict(zip("xyz", (R @ c.dir_b).tolist()))),
                    normal=Vector3(**dict(zip("xyz", (R @ c.normal).tolist()))),
                    state=state,
                    confidence=0.5 if k == 0 else 0.9,
                )
            )
        return out

    def _tick_perception(self) -> None:
        from ctrl_weld_interfaces.msg import Bar as BarMsg

        CageModel, CrossingArray, _ = self._msgs
        t = self._now()
        header = self._header(t, self.p["world_frame"])
        open_ids = [
            c.id
            for c in self._detected.crossings
            if c.state == CrossingState.OPEN and c.id not in self._welded
        ]
        if open_ids:  # "weld" one per update
            self._welded.add(open_ids[0])
        else:
            self._welded.clear()
        crossings = self._crossing_msgs()
        self.pub_crossings.publish(CrossingArray(header=header, crossings=crossings))
        T = self.cage.T_world_cage
        bars = []
        for b in self._detected.bars:
            pts = b.points @ T[:3, :3].T + T[:3, 3]
            bars.append(
                BarMsg(
                    id=b.id,
                    radius=b.radius,
                    role=b.role,
                    points=[Point(x=x, y=y, z=z) for x, y, z in pts.tolist()],
                )
            )
        self.pub_model.publish(CageModel(header=header, bars=bars, crossings=crossings))
        if len(self.scan):
            self.pub_scan.publish(
                point_cloud2.create_cloud_xyz32(header, self.scan.tolist())
            )

    def _tick_plan(self) -> None:
        from moveit_msgs.msg import RobotTrajectory
        from trajectory_msgs.msg import JointTrajectory, JointTrajectoryPoint

        _, _, DisplayTrajectory = self._msgs
        t = self._now()
        points = []
        for dt in np.linspace(0.0, 2.0, 21):
            q = self._q(t + dt)
            sec, nanosec = ros_convert.sec_to_stamp_fields(float(dt))
            points.append(
                JointTrajectoryPoint(
                    positions=[q[n] for n in self.joint_names],
                    time_from_start=Duration(sec=sec, nanosec=nanosec),
                )
            )
        msg = DisplayTrajectory()
        msg.trajectory_start.joint_state = JointState(
            name=self.joint_names, position=list(self._q(t).values())
        )
        msg.trajectory = [
            RobotTrajectory(
                joint_trajectory=JointTrajectory(
                    header=self._header(t, self.p["world_frame"]),
                    joint_names=self.joint_names,
                    points=points,
                )
            )
        ]
        self.pub_plan.publish(msg)


def main(args: list[str] | None = None) -> None:
    rclpy.init(args=args)
    node = FakeSources()
    try:
        rclpy.spin(node)
    except (KeyboardInterrupt, ExternalShutdownException):
        pass
    finally:
        signal.signal(signal.SIGINT, signal.SIG_IGN)
        node.destroy_node()
        rclpy.try_shutdown()


if __name__ == "__main__":
    main()
