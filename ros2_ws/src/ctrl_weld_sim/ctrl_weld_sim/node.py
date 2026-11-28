"""MuJoCo cell simulation node (``sim_node``).

Same ROS boundary as the real cell (ADR-004), names from ``configs/topics.yaml``:

- ``robot.joint_states`` (sensor_msgs/JointState) at ``joint_state_rate``
- ``robot.follow_joint_trajectory`` (control_msgs/action/FollowJointTrajectory)
- ``camera.color_image`` rgb8, ``camera.depth_image`` 16UC1 [mm, aligned to
  colour, 0 = invalid], both ``camera_info`` (same K, D = 0), frame
  ``camera_color_optical_frame``, at ``camera_rate``
- ``/clock`` (sim time) when ``publish_clock``
- ``sim_gt.cage`` (std_msgs/String, Cage JSON, transient local) and
  ``sim_gt.contacts`` (std_msgs/String, JSON) -- GROUND TRUTH, metrics/twin only
- ``sim.reset`` (std_srvs/Trigger): back to the start pose
- static TF ``world -> cage`` (robot TF comes from robot_state_publisher)

Threads: a sim thread steps physics in real time (``rtf``) and publishes joint
states / clock / contacts; a render thread (owns the EGL context and its own
``MjData``) renders the latest snapshot so rendering never blocks the control
loop; the executor serves the action and the service. ``SimRunner`` is guarded
by one lock.
"""

from __future__ import annotations

import json
import queue
import threading
import time
from typing import Any

import mujoco
import numpy as np
import rclpy
from control_msgs.action import FollowJointTrajectory
from ctrl_weld.cage.as_built import AsBuiltParams, perturb
from ctrl_weld.cell import place_cage
from ctrl_weld.hardware import load_cell_config
from ctrl_weld.sim.camera import WristCamera
from ctrl_weld.sim.runner import (
    RealTimePacer,
    SimRunner,
    Tolerances,
    TrajState,
    find_clear_start,
)
from ctrl_weld.sim.scene import CAGE_BODY, build_cell_scene, load_cage, scene_summary
from ctrl_weld.sim.trajectory import FJTErrorCode, TrajectoryError
from rclpy._rclpy_pybind11 import RCLError  # raised when publishing after shutdown
from rclpy.action import ActionServer, CancelResponse, GoalResponse
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.executors import MultiThreadedExecutor
from rclpy.node import Node
from rclpy.qos import DurabilityPolicy, QoSProfile, ReliabilityPolicy
from rosgraph_msgs.msg import Clock
from sensor_msgs.msg import CameraInfo, Image, JointState
from std_msgs.msg import String
from std_srvs.srv import Trigger
from tf2_ros import StaticTransformBroadcaster

from ctrl_weld_sim import convert

OPTICAL_FRAME = "camera_color_optical_frame"
WORLD_FRAME = "world"

PARAMS: dict[str, Any] = {
    "robot": "gofa_crb15000_12_127",  # configs/robot/<name> or path
    "camera": "d405",  # configs/camera/<name> or path
    "weld_head": "dummy_torch",  # configs/weld_head/<name> or path
    "cell": "default",  # configs/cell/<name> or path
    "cage": "beam",  # generator config name | path/to/cage.json | none
    "seed": 0,  # cage generator + depth noise seed
    # Ground truth only (metrics; AGENTS.md rule 3): move the placed cage like a
    # real, hand-placed one (ctrl_weld.cage.as_built.perturb). "" = off, else a
    # JSON dict of AsBuiltParams, e.g. '{"shift": 0.1, "yaw_deg": 10}'.
    "as_built": "",
    "as_built_seed": -1,  # perturbation seed; < 0: use `seed`
    "topics_file": "",  # default configs/topics.yaml
    "rtf": 1.0,  # target real-time factor (<= 0: as fast as possible)
    "joint_state_rate": 200.0,  # Hz (sim time)
    "publish_clock": True,  # publish /clock and stamp everything with sim time
    "clock_rate": 500.0,  # Hz (sim time)
    "publish_camera": True,
    "camera_rate": 0.0,  # Hz (sim time); 0 = camera config rate
    "camera_decimation": 1,  # render at (W, H) / n, K scaled
    "camera_noise": True,  # depth noise model from the camera YAML
    "contacts_rate": 10.0,  # Hz (sim time), /sim/gt/contacts
    "abort_on_contact": True,  # abort the active trajectory on robot contact
    "contact_abort_depth": 0.0,  # m, penetration that triggers the abort
    "no_cage_contact_bodies": "",  # comma list of robot bodies that do not collide with the cage (e.g. torch_nozzle: welding by touch)
    "path_tolerance": 0.1,  # rad, default per-joint path tolerance (0 = off)
    "goal_tolerance": 0.01,  # rad, default per-joint goal tolerance (0 = off)
    "goal_time_tolerance": 1.0,  # s after the trajectory end
    "stopped_velocity_tolerance": 0.01,  # rad/s
    "feedback_rate": 20.0,  # Hz (wall), action feedback
    "reject_invalid_goals": False,  # True: reject like JTC; False: accept + abort with error code
    "start_pose": "auto",  # auto: home, lifted until contact-free | home
}


def _qos_latched() -> QoSProfile:
    return QoSProfile(
        depth=1,
        reliability=ReliabilityPolicy.RELIABLE,
        durability=DurabilityPolicy.TRANSIENT_LOCAL,
    )


class SimNode(Node):
    def __init__(self, **overrides: Any) -> None:
        super().__init__("sim", parameter_overrides=[])
        for name, default in PARAMS.items():
            self.declare_parameter(name, overrides.get(name, default))
        p = {name: self.get_parameter(name).value for name in PARAMS}
        self.p = p
        topics = convert.load_topics(p["topics_file"] or None)
        self.topics = topics

        cage = load_cage(str(p["cage"]), int(p["seed"]))
        place = True
        if cage is not None and str(p["as_built"]).strip():
            cage = place_cage(cage, load_cell_config(p["cell"]))
            ab_seed = int(p["as_built_seed"])
            cage, T_off = perturb(
                cage,
                int(p["seed"]) if ab_seed < 0 else ab_seed,
                AsBuiltParams.from_dict(json.loads(str(p["as_built"]))),
            )
            place = False
            self.get_logger().info(
                "as-built cage (ground truth): offset "
                f"{T_off[:3, 3].round(4).tolist()} m, yaw "
                f"{np.degrees(np.arctan2(T_off[1, 0], T_off[0, 0])):.2f} deg"
            )
        self.scene = build_cell_scene(
            p["robot"],
            p["camera"],
            p["weld_head"],
            p["cell"],
            cage,
            place=place,
            no_cage_contact_bodies=tuple(
                x.strip()
                for x in str(p["no_cage_contact_bodies"]).split(",")
                if x.strip()
            ),
        )
        self.runner = SimRunner(
            self.scene,
            tolerances=Tolerances(
                path=float(p["path_tolerance"]),
                goal=float(p["goal_tolerance"]),
                goal_time=float(p["goal_time_tolerance"]),
                stopped_velocity=float(p["stopped_velocity_tolerance"]),
            ),
            abort_on_contact=bool(p["abort_on_contact"]),
            contact_abort_depth=float(p["contact_abort_depth"]),
        )
        if p["start_pose"] == "auto":
            start, lift = find_clear_start(self.runner)
            if lift > 0:
                self.get_logger().warn(
                    f"home pose touches the cage/stand; start pose lifted "
                    f"{lift:.2f} m (TCP straight up): "
                    + ", ".join(f"{k}={v:.3f}" for k, v in start.items())
                )
            self.runner.start_positions = start
            self.runner.reset()
        elif p["start_pose"] != "home":
            raise ValueError("start_pose must be 'auto' or 'home'")
        self.lock = threading.Lock()
        self.get_logger().info(f"scene: {scene_summary(self.scene)}")

        # Publishers.
        self.pub_js = self.create_publisher(
            JointState, topics["robot"]["joint_states"], 10
        )
        self.pub_clock = (
            self.create_publisher(Clock, "/clock", 10) if p["publish_clock"] else None
        )
        cam = topics["camera"]
        self.pub_color = self.create_publisher(Image, cam["color_image"], 2)
        self.pub_depth = self.create_publisher(Image, cam["depth_image"], 2)
        self.pub_color_info = self.create_publisher(CameraInfo, cam["color_info"], 2)
        self.pub_depth_info = self.create_publisher(CameraInfo, cam["depth_info"], 2)
        gt = topics["sim_gt"]
        self.pub_cage = self.create_publisher(String, gt["cage"], _qos_latched())
        self.pub_contacts = self.create_publisher(
            String, gt.get("contacts", "/sim/gt/contacts"), 10
        )
        cage = self.scene.cage  # placed on the cell's sawhorses, if the cell has them
        cage_json = "null" if cage is None else json.dumps(cage.to_dict())
        self.pub_cage.publish(String(data=cage_json))
        self.tf_static = StaticTransformBroadcaster(self)
        if cage is not None:
            self.tf_static.sendTransform(
                convert.transform_msg(
                    cage.T_world_cage, WORLD_FRAME, CAGE_BODY, self.stamp()
                )
            )

        group = ReentrantCallbackGroup()
        self.action = ActionServer(
            self,
            FollowJointTrajectory,
            topics["robot"]["follow_joint_trajectory"],
            execute_callback=self._execute,
            goal_callback=self._on_goal,
            cancel_callback=lambda _goal: CancelResponse.ACCEPT,
            callback_group=group,
        )
        self.srv_reset = self.create_service(
            Trigger,
            topics.get("sim", {}).get("reset", "/sim/reset"),
            self._on_reset,
            callback_group=group,
        )

        # Rates (sim time).
        cam_cfg = self.scene.camera_cfg
        self.camera_period = 1.0 / (float(p["camera_rate"]) or cam_cfg.color.rate_hz)
        self.js_period = 1.0 / float(p["joint_state_rate"])
        self.clock_period = 1.0 / float(p["clock_rate"])
        self.contacts_period = 1.0 / float(p["contacts_rate"])

        self.stats = {"frames": 0, "render_ms": 0.0, "noise_ms": 0.0, "pub_ms": 0.0}
        self._render_q: queue.Queue = queue.Queue(maxsize=1)
        self._running = True
        self._camera_ready = threading.Event()
        self._render_thread = None
        if p["publish_camera"]:
            self._render_thread = threading.Thread(
                target=self._render_loop, name="sim_render", daemon=True
            )
            self._render_thread.start()
            self._camera_ready.wait(timeout=30.0)
        self._sim_thread = threading.Thread(
            target=self._sim_loop, name="sim_physics", daemon=True
        )
        self._sim_thread.start()
        self.get_logger().info(
            f"sim ready: FJT {topics['robot']['follow_joint_trajectory']}, "
            f"camera {1.0 / self.camera_period:.1f} Hz, rtf {p['rtf']}"
        )

    # ------------------------------------------------------------- helpers
    def stamp(self, sim_time: float | None = None):
        """Sim time when publishing /clock, else the node (wall) clock."""
        if self.p["publish_clock"]:
            return convert.time_msg(self.runner.time if sim_time is None else sim_time)
        return self.get_clock().now().to_msg()

    def shutdown(self) -> None:
        self._running = False
        self._sim_thread.join(timeout=2.0)
        if self._render_thread is not None:
            self._render_thread.join(timeout=2.0)

    # ------------------------------------------------------------ sim loop
    def _sim_loop(self) -> None:
        try:
            self._sim_loop_body()
        except RCLError:
            if rclpy.ok():
                raise  # a real error, not a publish after Ctrl-C

    def _render_loop(self) -> None:
        try:
            self._render_loop_body()
        except RCLError:
            if rclpy.ok():
                raise

    def _sim_loop_body(self) -> None:
        runner = self.runner
        pacer = RealTimePacer(runner.timestep, rtf=float(self.p["rtf"]))
        next_js = next_clock = next_cam = next_contacts = runner.time
        wall0, sim0 = time.monotonic(), runner.time
        next_report = wall0 + 10.0
        while self._running and rclpy.ok():
            wall = time.monotonic()
            with self.lock:
                n = pacer.steps_due(wall, runner.time)
                for _ in range(n):
                    runner.step()
                    t = runner.time
                    if t + 1e-9 >= next_clock and self.pub_clock is not None:
                        self.pub_clock.publish(Clock(clock=convert.time_msg(t)))
                        next_clock += self.clock_period
                    if t + 1e-9 >= next_js:
                        self.pub_js.publish(
                            convert.joint_state_msg(runner.joint_state(), self.stamp(t))
                        )
                        next_js += self.js_period
                    if t + 1e-9 >= next_cam:
                        snap = (t, runner.data.qpos.copy())
                        try:
                            self._render_q.get_nowait()  # drop a stale frame
                        except queue.Empty:
                            pass
                        self._render_q.put_nowait(snap)
                        next_cam += self.camera_period
                    if t + 1e-9 >= next_contacts:
                        msg = convert.contacts_json(
                            t, runner.drain_contacts(), runner.contact_stats
                        )
                        self.pub_contacts.publish(String(data=msg))
                        next_contacts += self.contacts_period
                # Never let publish schedules fall behind sim time after a drop.
                t = runner.time
                next_js, next_clock = max(next_js, t), max(next_clock, t)
                next_cam, next_contacts = max(next_cam, t), max(next_contacts, t)
                sleep = pacer.seconds_until_next(time.monotonic(), t)
            if wall >= next_report:
                rtf = (runner.time - sim0) / (wall - wall0)
                fr = max(self.stats["frames"], 1)
                self.get_logger().info(
                    f"rtf {rtf:.2f}, dropped {pacer.dropped:.2f} s, camera frames "
                    f"{self.stats['frames']} (render {self.stats['render_ms'] / fr:.1f} ms,"
                    f" noise {self.stats['noise_ms'] / fr:.1f} ms,"
                    f" publish {self.stats['pub_ms'] / fr:.1f} ms)"
                )
                next_report = wall + 10.0
            if n == 0:
                time.sleep(min(max(sleep, 2e-4), 0.005))

    # --------------------------------------------------------- render loop
    def _render_loop_body(self) -> None:
        model = self.scene.model
        data = mujoco.MjData(model)
        cfg = self.scene.camera_cfg
        try:
            cam = WristCamera(
                model,
                cfg,
                self.scene.robot.camera_name,
                decimation=int(self.p["camera_decimation"]),
                seed=int(self.p["seed"]),
                noise=bool(self.p["camera_noise"]),
            )
        except (RuntimeError, ImportError, mujoco.FatalError) as exc:  # no GL
            self.get_logger().error(f"camera disabled, renderer failed: {exc}")
            self._camera_ready.set()
            return
        self._camera_ready.set()
        with cam:
            while self._running and rclpy.ok():
                try:
                    t, qpos = self._render_q.get(timeout=0.2)
                except queue.Empty:
                    continue
                data.qpos[:] = qpos
                data.time = t
                mujoco.mj_kinematics(model, data)
                mujoco.mj_camlight(model, data)
                frame = cam.render(data)
                t0 = time.perf_counter()
                stamp = self.stamp(t)
                info = convert.camera_info_msg(
                    frame.K, frame.width, frame.height, OPTICAL_FRAME, stamp
                )
                self.pub_color.publish(
                    convert.image_msg(frame.rgb, "rgb8", OPTICAL_FRAME, stamp)
                )
                self.pub_color_info.publish(info)
                self.pub_depth.publish(
                    convert.image_msg(frame.depth_mm, "16UC1", OPTICAL_FRAME, stamp)
                )
                self.pub_depth_info.publish(info)
                self.stats["frames"] += 1
                self.stats["render_ms"] += frame.render_ms
                self.stats["noise_ms"] += frame.noise_ms
                self.stats["pub_ms"] += (time.perf_counter() - t0) * 1e3

    # -------------------------------------------------------------- action
    def _validate(self, goal: FollowJointTrajectory.Goal) -> None:
        from ctrl_weld.sim.trajectory import JointTrajectory

        with self.lock:
            JointTrajectory.from_goal(
                self.runner.joint_names,
                list(goal.trajectory.joint_names),
                convert.trajectory_points(goal.trajectory.points),
                self.runner.positions(),
                self.runner.velocities(),
                self.runner.limits,
            )

    def _on_goal(self, goal: FollowJointTrajectory.Goal) -> GoalResponse:
        if self.p["reject_invalid_goals"]:
            try:
                self._validate(goal)
            except TrajectoryError as exc:
                self.get_logger().error(f"rejecting goal: {exc.message}")
                return GoalResponse.REJECT
        return GoalResponse.ACCEPT

    def _start_time(self, goal: FollowJointTrajectory.Goal) -> float | None:
        stamp = convert.time_to_sec(goal.trajectory.header.stamp)
        if stamp <= 0.0:
            return None
        if self.p["publish_clock"]:
            return stamp
        now = self.get_clock().now().nanoseconds * 1e-9
        return self.runner.time + (stamp - now)

    def _execute(self, goal_handle) -> FollowJointTrajectory.Result:
        goal: FollowJointTrajectory.Goal = goal_handle.request
        result = FollowJointTrajectory.Result()
        tol_path = {t.name: t.position for t in goal.path_tolerance}
        tol_goal = {t.name: t.position for t in goal.goal_tolerance}
        try:
            with self.lock:
                gid = self.runner.set_trajectory(
                    list(goal.trajectory.joint_names),
                    convert.trajectory_points(goal.trajectory.points),
                    start_time=self._start_time(goal),
                    path_tolerance=tol_path,
                    goal_tolerance=tol_goal,
                    goal_time_tolerance=convert.time_to_sec(goal.goal_time_tolerance),
                )
        except TrajectoryError as exc:
            self.get_logger().error(f"goal aborted ({exc.code.name}): {exc.message}")
            result.error_code = int(exc.code)
            result.error_string = exc.message
            goal_handle.abort()
            return result

        period = 1.0 / float(self.p["feedback_rate"])
        names = list(self.runner.joint_names)
        while rclpy.ok():
            with self.lock:
                if goal_handle.is_cancel_requested:
                    self.runner.cancel(gid)
                st = self.runner.status(gid)
                state = st.state
                if not state.terminal and st.desired is not None:
                    fb = FollowJointTrajectory.Feedback()
                    fb.header.stamp = self.stamp()
                    fb.joint_names = names
                    fb.desired = convert.point_msg(st.desired)
                    fb.actual = convert.point_msg(None, self.runner.positions())
                    fb.actual.velocities = self.runner.velocities().tolist()
                    fb.error = convert.point_msg(
                        None, st.desired.positions - self.runner.positions()
                    )
                    goal_handle.publish_feedback(fb)
            if state.terminal:
                break
            time.sleep(period)
        with self.lock:
            st = self.runner.status(gid)
            self.runner.forget(gid)
        result.error_code = int(st.error_code)
        result.error_string = st.error_string
        if st.state == TrajState.SUCCEEDED:
            goal_handle.succeed()
        elif st.state == TrajState.CANCELED:
            goal_handle.canceled()
        else:
            self.get_logger().warn(
                f"goal aborted ({FJTErrorCode(st.error_code).name}): {st.error_string}"
            )
            goal_handle.abort()
        return result

    # ------------------------------------------------------------- service
    def _on_reset(self, _req: Trigger.Request, res: Trigger.Response):
        with self.lock:
            self.runner.reset()
            q = self.runner.positions()
        res.success = True
        res.message = "reset to start pose " + np.array2string(q, precision=3)
        return res


def main(args: list[str] | None = None) -> int:
    rclpy.init(args=args)
    node = SimNode()
    executor = MultiThreadedExecutor(num_threads=4)
    executor.add_node(node)
    try:
        executor.spin()
    except KeyboardInterrupt:
        pass
    finally:
        node.shutdown()
        node.destroy_node()
        if rclpy.ok():
            rclpy.shutdown()
    return 0
