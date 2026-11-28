"""Minimal synchronous MoveIt client: IK, collision-checked joint moves, scene objects.

Uses the standard move_group interfaces (no moveit_py): ``/compute_ik``
(GetPositionIK, collision-aware), the ``/move_action`` action (MoveGroup,
plan + execute through the configured controller, i.e. the FJT boundary of the
sim or the real robot), ``/compute_cartesian_path`` + ``/execute_trajectory``
(straight TCP lines) and ``/apply_planning_scene``. All calls block the
calling thread (run them from a worker thread, not from an executor callback
of the same group). Speeds: the robot YAML ``motion`` scaling (never raised;
AGENTS.md rule 4). Frames: ``world``. Units: m, rad.
"""

from __future__ import annotations

import threading
import time
from collections.abc import Callable, Sequence
from typing import Any

import numpy as np
from geometry_msgs.msg import Pose
from moveit_msgs.action import ExecuteTrajectory, MoveGroup
from moveit_msgs.msg import (
    AllowedCollisionEntry,
    BoundingVolume,
    CollisionObject,
    Constraints,
    JointConstraint,
    MoveItErrorCodes,
    OrientationConstraint,
    PlanningScene,
    PlanningSceneComponents,
    PlanningSceneWorld,
    PositionConstraint,
    RobotState,
)
from moveit_msgs.srv import (
    ApplyPlanningScene,
    GetCartesianPath,
    GetPlanningScene,
    GetPositionIK,
    GetStateValidity,
)
from rclpy.action import ActionClient
from rclpy.callback_groups import ReentrantCallbackGroup
from rclpy.duration import Duration
from rclpy.node import Node
from sensor_msgs.msg import JointState
from shape_msgs.msg import SolidPrimitive
from std_msgs.msg import Header

from ctrl_weld_localization.convert import pose_msg


class MoveItError(RuntimeError):
    """``code``: MoveItErrorCodes value (0 = not a MoveIt result, e.g. a timeout)."""

    def __init__(self, msg: str, code: int = 0) -> None:
        super().__init__(msg)
        self.code = int(code)

    @property
    def planning_failed(self) -> bool:
        """Nothing was executed: the robot did not move."""
        return self.code in (
            MoveItErrorCodes.PLANNING_FAILED,
            MoveItErrorCodes.NO_IK_SOLUTION,
            MoveItErrorCodes.INVALID_MOTION_PLAN,
            MoveItErrorCodes.GOAL_IN_COLLISION,
            MoveItErrorCodes.START_STATE_IN_COLLISION,
            MoveItErrorCodes.GOAL_CONSTRAINTS_VIOLATED,
            MoveItErrorCodes.TIMED_OUT,
        )


def _wait(future: Any, timeout: float, what: str) -> Any:
    done = threading.Event()
    future.add_done_callback(lambda _f: done.set())
    if not done.wait(timeout):
        raise MoveItError(f"{what} timed out after {timeout:.0f} s")
    return future.result()


class MoveItClient:
    def __init__(
        self,
        node: Node,
        group: str,
        tip_link: str,
        joint_names: Sequence[str],
        velocity_scaling: float,
        acceleration_scaling: float,
        frame: str = "world",
    ) -> None:
        self.node = node
        self.group = group
        self.tip = tip_link
        self.joints = list(joint_names)
        self.vel = float(velocity_scaling)
        self.acc = float(acceleration_scaling)
        self.frame = frame
        self.window: dict[str, tuple[float, float]] = {}  # joint -> (min, max) rad
        # Called with (RobotTrajectory, label) before every execution.
        self.before_execute: Callable[[Any, str], None] | None = None
        cb = ReentrantCallbackGroup()
        self.ik = node.create_client(GetPositionIK, "/compute_ik", callback_group=cb)
        self.scene = node.create_client(
            ApplyPlanningScene, "/apply_planning_scene", callback_group=cb
        )
        self.move = ActionClient(node, MoveGroup, "/move_action", callback_group=cb)
        self.cartesian = node.create_client(
            GetCartesianPath, "/compute_cartesian_path", callback_group=cb
        )
        self.execute = ActionClient(
            node, ExecuteTrajectory, "/execute_trajectory", callback_group=cb
        )
        self.validity = node.create_client(
            GetStateValidity, "/check_state_validity", callback_group=cb
        )
        self.get_scene = node.create_client(
            GetPlanningScene, "/get_planning_scene", callback_group=cb
        )

    def wait_ready(self, timeout: float = 60.0) -> None:
        end = time.monotonic() + timeout
        for name, ok in (
            ("/compute_ik", lambda t: self.ik.wait_for_service(timeout_sec=t)),
            (
                "/apply_planning_scene",
                lambda t: self.scene.wait_for_service(timeout_sec=t),
            ),
            ("/move_action", lambda t: self.move.wait_for_server(timeout_sec=t)),
            (
                "/compute_cartesian_path",
                lambda t: self.cartesian.wait_for_service(timeout_sec=t),
            ),
            (
                "/execute_trajectory",
                lambda t: self.execute.wait_for_server(timeout_sec=t),
            ),
        ):
            if not ok(max(end - time.monotonic(), 0.1)):
                raise MoveItError(f"{name} not available (is move_group running?)")

    # ------------------------------------------------------------------ IK
    def solve_ik(
        self,
        T_world_tip: np.ndarray,
        seed: Sequence[float],
        timeout: float = 0.5,
        avoid_collisions: bool = True,
    ) -> np.ndarray | None:
        req = GetPositionIK.Request()
        r = req.ik_request
        r.group_name = self.group
        r.ik_link_name = self.tip
        r.avoid_collisions = bool(avoid_collisions)
        r.robot_state = RobotState(
            joint_state=JointState(name=self.joints, position=[float(v) for v in seed]),
            is_diff=True,
        )
        r.pose_stamped.header = Header(frame_id=self.frame)
        r.pose_stamped.pose = pose_msg(T_world_tip)
        r.timeout = Duration(seconds=timeout).to_msg()
        res = _wait(self.ik.call_async(req), 10.0 + timeout, "compute_ik")
        if res.error_code.val != MoveItErrorCodes.SUCCESS:
            return None
        js = res.solution.joint_state
        pos = dict(zip(js.name, js.position, strict=False))
        q = np.array([pos[j] for j in self.joints])
        for j, (lo, hi) in self.window.items():
            if not lo <= pos[j] <= hi:
                return None  # outside the planning window (e.g. cable wind-up)
        return q

    def contacts(self, q: Sequence[float]) -> list[str]:
        """Colliding link/object pairs at joints ``q`` (diagnostics)."""
        req = GetStateValidity.Request()
        req.group_name = self.group
        req.robot_state = RobotState(
            joint_state=JointState(name=self.joints, position=[float(v) for v in q]),
            is_diff=True,
        )
        res = _wait(self.validity.call_async(req), 10.0, "check_state_validity")
        return sorted({f"{c.contact_body_1}-{c.contact_body_2}" for c in res.contacts})

    # ---------------------------------------------------------------- moves
    def move_joints(
        self,
        q: Sequence[float],
        label: str = "",
        planning_time: float = 5.0,
        timeout: float = 120.0,
    ) -> None:
        """Collision-checked plan to ``q`` and execution (raises on failure).
        Pilz PTP first (straight line in joint space: no IK branch or
        roundabout paths), OMPL if PTP finds no collision-free motion."""
        try:
            traj = self._plan_joints(
                q, label, planning_time, "pilz_industrial_motion_planner", "PTP"
            )
        except MoveItError as exc:
            if not exc.planning_failed:
                raise
            self.node.get_logger().warning(f"{exc}; falling back to OMPL")
            traj = self._plan_joints(q, label, planning_time, "ompl", "")
        self.execute_planned(traj, label, timeout)

    def _plan_joints(
        self,
        q: Sequence[float],
        label: str,
        planning_time: float,
        pipeline: str,
        planner: str,
    ) -> Any:
        goal = MoveGroup.Goal()
        req = goal.request
        req.pipeline_id = pipeline
        req.planner_id = planner
        req.group_name = self.group
        req.num_planning_attempts = 3
        req.allowed_planning_time = float(planning_time)
        req.max_velocity_scaling_factor = self.vel
        req.max_acceleration_scaling_factor = self.acc
        req.start_state.is_diff = True
        req.goal_constraints = [
            Constraints(
                joint_constraints=[
                    JointConstraint(
                        joint_name=j,
                        position=float(v),
                        tolerance_above=1e-3,
                        tolerance_below=1e-3,
                        weight=1.0,
                    )
                    for j, v in zip(self.joints, q, strict=True)
                ]
            )
        ]
        goal.planning_options.plan_only = True
        goal.planning_options.replan = False
        handle = _wait(self.move.send_goal_async(goal), 15.0, "move_action goal")
        if not handle.accepted:
            raise MoveItError(f"move {label!r}: move_action goal rejected")
        result = _wait(handle.get_result_async(), 30.0, "move_action result")
        code = result.result.error_code.val
        if code != MoveItErrorCodes.SUCCESS:
            raise MoveItError(
                f"plan {label!r} ({pipeline} {planner}) failed: MoveItErrorCodes {code}",
                code,
            )
        return result.result.planned_trajectory

    def execute_planned(self, traj: Any, label: str, timeout: float = 120.0) -> None:
        """Run ``before_execute(traj, label)`` (preview / confirmation; may raise
        to cancel), then execute exactly this trajectory."""
        if self.before_execute is not None:
            self.before_execute(traj, label)
        goal = ExecuteTrajectory.Goal(trajectory=traj)
        handle = _wait(
            self.execute.send_goal_async(goal), 15.0, "execute_trajectory goal"
        )
        if not handle.accepted:
            raise MoveItError(f"{label!r}: execute_trajectory rejected")
        result = _wait(handle.get_result_async(), timeout, "execute_trajectory result")
        code = result.result.error_code.val
        if code != MoveItErrorCodes.SUCCESS:
            raise MoveItError(f"{label!r} failed: MoveItErrorCodes {code}", code)

    def move_lin(
        self,
        T_world_tip: np.ndarray,
        label: str = "",
        velocity_scaling: float = 0.1,
        acceleration_scaling: float = 0.05,
        timeout: float = 60.0,
    ) -> None:
        """Pilz LIN: straight TCP line from the current pose to ``T_world_tip``
        (trajectory collision-checked by the pipeline's ValidateSolution).
        ``velocity_scaling`` is the fraction of pilz_cartesian_limits
        max_trans_vel, ``acceleration_scaling`` of max_trans_acc (keep it small:
        the real robot caps joint acceleration). Raises; any planning failure
        is reported as PLANNING_FAILED (nothing moved)."""
        goal = MoveGroup.Goal()
        req = goal.request
        req.pipeline_id = "pilz_industrial_motion_planner"
        req.planner_id = "LIN"
        req.group_name = self.group
        req.num_planning_attempts = 1
        req.allowed_planning_time = 5.0
        req.max_velocity_scaling_factor = float(velocity_scaling)
        req.max_acceleration_scaling_factor = float(acceleration_scaling)
        req.start_state.is_diff = True
        pose = pose_msg(T_world_tip)
        hdr = Header(frame_id=self.frame)
        region = BoundingVolume(
            primitives=[SolidPrimitive(type=SolidPrimitive.SPHERE, dimensions=[1e-4])],
            primitive_poses=[pose],
        )
        req.goal_constraints = [
            Constraints(
                position_constraints=[
                    PositionConstraint(
                        header=hdr,
                        link_name=self.tip,
                        constraint_region=region,
                        weight=1.0,
                    )
                ],
                orientation_constraints=[
                    OrientationConstraint(
                        header=hdr,
                        link_name=self.tip,
                        orientation=pose.orientation,
                        absolute_x_axis_tolerance=1e-3,
                        absolute_y_axis_tolerance=1e-3,
                        absolute_z_axis_tolerance=1e-3,
                        weight=1.0,
                    )
                ],
            )
        ]
        goal.planning_options.plan_only = True
        goal.planning_options.replan = False
        handle = _wait(self.move.send_goal_async(goal), 15.0, "move_action goal")
        if not handle.accepted:
            raise MoveItError(f"LIN {label!r}: move_action goal rejected")
        result = _wait(handle.get_result_async(), 30.0, "move_action result")
        code = result.result.error_code.val
        if code != MoveItErrorCodes.SUCCESS:
            raise MoveItError(
                f"LIN {label!r} planning failed: MoveItErrorCodes {code}",
                MoveItErrorCodes.PLANNING_FAILED,
            )
        self.execute_planned(result.result.planned_trajectory, label, timeout)

    def _cartesian(
        self,
        targets: Sequence[np.ndarray],
        max_step: float = 0.0025,
        speed: float = 0.02,
        start_q: Sequence[float] | None = None,
    ) -> Any:
        req = GetCartesianPath.Request()
        req.header = Header(frame_id=self.frame)
        if start_q is None:
            req.start_state.is_diff = True
        else:
            req.start_state = RobotState(
                joint_state=JointState(
                    name=self.joints, position=[float(v) for v in start_q]
                ),
                is_diff=True,
            )
        req.group_name = self.group
        req.link_name = self.tip
        req.waypoints = [pose_msg(T) for T in targets]
        req.max_step = float(max_step)
        req.jump_threshold = 0.0
        req.revolute_jump_threshold = 0.1  # rad per step (a step moves a few mrad)
        req.avoid_collisions = True
        req.max_velocity_scaling_factor = self.vel
        req.max_acceleration_scaling_factor = self.acc
        req.cartesian_speed_limited_link = self.tip
        req.max_cartesian_speed = float(speed)
        return _wait(self.cartesian.call_async(req), 15.0, "compute_cartesian_path")

    def cartesian_ok(
        self, targets: Sequence[np.ndarray], start_q: Sequence[float]
    ) -> bool:
        """Can the straight lines through ``targets`` be planned from ``start_q``
        (plan only, nothing moves)?"""
        res = self._cartesian(targets, start_q=start_q)
        return res.error_code.val == MoveItErrorCodes.SUCCESS and res.fraction >= 0.999

    def move_cartesian(
        self,
        targets: Sequence[np.ndarray],
        label: str = "",
        max_step: float = 0.0025,
        speed: float = 0.02,
        timeout: float = 60.0,
    ) -> None:
        """Straight TCP lines through ``targets`` (``/compute_cartesian_path``:
        IK every ``max_step`` m seeded from the previous step, collision-checked,
        joint jumps rejected), executed as one trajectory at <= ``speed`` m/s TCP.
        Raises with ``planning_failed`` if not the whole line can be planned."""
        res = self._cartesian(targets, max_step, speed)
        if res.error_code.val != MoveItErrorCodes.SUCCESS or res.fraction < 0.999:
            raise MoveItError(
                f"cartesian {label!r}: only {res.fraction:.0%} of the line planned",
                MoveItErrorCodes.PLANNING_FAILED,
            )
        goal = ExecuteTrajectory.Goal(trajectory=res.solution)
        handle = _wait(
            self.execute.send_goal_async(goal), 15.0, "execute_trajectory goal"
        )
        if not handle.accepted:
            raise MoveItError(f"cartesian {label!r}: execute_trajectory rejected")
        result = _wait(handle.get_result_async(), timeout, "execute_trajectory result")
        code = result.result.error_code.val
        if code != MoveItErrorCodes.SUCCESS:
            raise MoveItError(
                f"cartesian {label!r} failed: MoveItErrorCodes {code}", code
            )

    # ---------------------------------------------------------------- scene
    def _apply(self, objects: list[CollisionObject]) -> None:
        req = ApplyPlanningScene.Request(
            scene=PlanningScene(
                is_diff=True, world=PlanningSceneWorld(collision_objects=objects)
            )
        )
        res = _wait(self.scene.call_async(req), 10.0, "apply_planning_scene")
        if not res.success:
            raise MoveItError("apply_planning_scene failed")

    def set_objects(self, oid: str, shapes: list[tuple[SolidPrimitive, Pose]]) -> None:
        """Replace collision object ``oid`` with the given primitives (world)."""
        obj = CollisionObject(id=oid, header=Header(frame_id=self.frame))
        obj.primitives = [s for s, _ in shapes]
        obj.primitive_poses = [p for _, p in shapes]
        obj.operation = CollisionObject.ADD
        self._apply([obj])

    def allow_collisions(self, links: Sequence[str], oid: str, allowed: bool) -> None:
        """Allowed-collision matrix: let ``links`` touch object ``oid`` (or not).
        The ACM diff replaces the whole matrix, so read, change, write back."""
        req = GetPlanningScene.Request()
        req.components.components = PlanningSceneComponents.ALLOWED_COLLISION_MATRIX
        res = _wait(self.get_scene.call_async(req), 10.0, "get_planning_scene")
        acm = res.scene.allowed_collision_matrix
        names = list(acm.entry_names)
        rows = [list(e.enabled) for e in acm.entry_values]
        for n in [*links, oid]:
            if n not in names:
                names.append(n)
                for r in rows:
                    r.append(False)
                rows.append([False] * len(names))
        for link in links:
            i, j = names.index(link), names.index(oid)
            rows[i][j] = rows[j][i] = bool(allowed)
        acm.entry_names = names
        acm.entry_values = [AllowedCollisionEntry(enabled=r) for r in rows]
        req2 = ApplyPlanningScene.Request(
            scene=PlanningScene(is_diff=True, allowed_collision_matrix=acm)
        )
        res2 = _wait(self.scene.call_async(req2), 10.0, "apply_planning_scene")
        if not res2.success:
            raise MoveItError("apply_planning_scene (ACM) failed")

    def remove(self, oid: str) -> None:
        obj = CollisionObject(id=oid, header=Header(frame_id=self.frame))
        obj.operation = CollisionObject.REMOVE
        self._apply([obj])


def box(size: Sequence[float], T: np.ndarray) -> tuple[SolidPrimitive, Pose]:
    return (
        SolidPrimitive(type=SolidPrimitive.BOX, dimensions=[float(v) for v in size]),
        pose_msg(T),
    )


def cylinder(
    p0: np.ndarray, p1: np.ndarray, radius: float
) -> tuple[SolidPrimitive, Pose]:
    """Cylinder between two points (z along the axis)."""
    d = np.asarray(p1, float) - np.asarray(p0, float)
    L = float(np.linalg.norm(d))
    z = d / L
    x = np.cross([0.0, 0.0, 1.0], z)
    if np.linalg.norm(x) < 1e-6:
        x = np.array([1.0, 0.0, 0.0])
    x = x / np.linalg.norm(x)
    T = np.eye(4)
    T[:3, 0], T[:3, 1], T[:3, 2] = x, np.cross(z, x), z
    T[:3, 3] = 0.5 * (np.asarray(p0, float) + np.asarray(p1, float))
    return (
        SolidPrimitive(type=SolidPrimitive.CYLINDER, dimensions=[L, float(radius)]),
        pose_msg(T),
    )
