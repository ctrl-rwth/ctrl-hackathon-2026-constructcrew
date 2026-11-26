"""ROS-free simulation core: stepping, trajectory execution, contacts, poses.

:class:`SimRunner` owns one ``MjData`` for a :class:`~ctrl_weld.sim.scene.SimScene`:

- :meth:`SimRunner.step` advances physics by one model timestep (2 ms). Each step
  samples the active trajectory at the current sim time and drives the position
  servos with velocity and acceleration feed-forward (``ctrl = q_d + kv/kp qd_d``,
  ``qfrc_applied = M(q) qdd_d``), checks path / goal tolerances, and records
  contacts.
- :meth:`SimRunner.set_trajectory` validates and starts a FollowJointTrajectory
  goal (raises :class:`~ctrl_weld.sim.trajectory.TrajectoryError` with the FJT
  error code). A new goal preempts the active one (aborted, "preempted").
- Contacts involving the robot (robot-cage, robot-table, robot-self) are
  reported with bodies, geoms, cage element ids and penetration depth [m];
  ``abort_on_contact`` aborts the active trajectory (``PATH_TOLERANCE_VIOLATED``)
  and holds position, like a robot controller's collision supervision.
- :class:`RealTimePacer` decides how many steps to take to follow wall time
  at a real-time factor (the ROS node uses it; tests step as fast as possible).

Not thread-safe: call it from one thread or guard it with a lock.
Frames: poses are in ``world`` (4x4). Units: m, rad, s, N m.
"""

from __future__ import annotations

import math
from collections.abc import Mapping, Sequence
from dataclasses import dataclass, field
from enum import Enum

import mujoco
import numpy as np
from numpy.typing import NDArray

from ctrl_weld.sim.robot_mjcf import site_pose
from ctrl_weld.sim.scene import BAR, ROBOT, TABLE, TIE_WIRE, WELD_BEAD, SimScene
from ctrl_weld.sim.trajectory import (
    FJTErrorCode,
    JointLimits,
    JointTrajectory,
    Sample,
    TrajectoryError,
    TrajectoryPoint,
    tolerance_vector,
)
from ctrl_weld.urdf import UrdfModel

Array = NDArray[np.float64]
CAGE_KINDS = (BAR, TIE_WIRE, WELD_BEAD)


class TrajState(str, Enum):
    IDLE = "idle"
    PENDING = "pending"  # accepted, start time in the future
    EXECUTING = "executing"
    SUCCEEDED = "succeeded"
    ABORTED = "aborted"
    CANCELED = "canceled"

    @property
    def terminal(self) -> bool:
        return self in (TrajState.SUCCEEDED, TrajState.ABORTED, TrajState.CANCELED)


@dataclass(frozen=True)
class Tolerances:
    """Default tolerances (controller parameters); goals may override per joint.

    ``inf`` disables a check. ``goal_time`` [s] after the trajectory end to reach
    the goal tolerance; ``stopped_velocity`` [rad/s] for "has stopped".
    """

    path: float = 0.1  # rad, |actual - desired| while executing
    goal: float = 0.01  # rad, |actual - final| at the end
    goal_time: float = 1.0  # s
    stopped_velocity: float = 0.01  # rad/s


@dataclass
class TrajectoryStatus:
    goal_id: int
    state: TrajState
    error_code: FJTErrorCode = FJTErrorCode.SUCCESSFUL
    error_string: str = ""
    start_time: float = 0.0  # sim time [s]
    duration: float = 0.0  # s
    desired: Sample | None = None
    actual_positions: Array | None = None
    actual_velocities: Array | None = None

    @property
    def error_positions(self) -> Array | None:
        if self.desired is None or self.actual_positions is None:
            return None
        return self.desired.positions - self.actual_positions


@dataclass
class ContactInfo:
    """One contact pair involving the robot (worst sample since the last drain)."""

    kind: str  # "robot_cage" | "robot_table" | "robot_self" | "robot_other"
    geom1: str
    geom2: str
    body1: str
    body2: str
    element: dict[str, object] | None  # cage element {"kind", "id"} if any
    penetration: float  # m, >= 0 (MuJoCo -dist)
    position: Array  # world [m]
    first_time: float  # sim time [s]
    last_time: float
    steps: int = 1

    def to_dict(self) -> dict[str, object]:
        return {
            "kind": self.kind,
            "geom1": self.geom1,
            "geom2": self.geom2,
            "body1": self.body1,
            "body2": self.body2,
            "element": self.element,
            "penetration": self.penetration,
            "position": [float(x) for x in self.position],
            "first_time": self.first_time,
            "last_time": self.last_time,
            "steps": self.steps,
        }


@dataclass
class ContactStats:
    contact_steps: int = 0  # steps with at least one robot contact
    max_penetration: float = 0.0  # m
    pairs: set[tuple[str, str]] = field(default_factory=set)  # geom name pairs seen

    def to_dict(self) -> dict[str, object]:
        return {
            "contact_steps": self.contact_steps,
            "max_penetration": self.max_penetration,
            "pairs": sorted(list(p) for p in self.pairs),
        }


@dataclass
class JointStateReading:
    names: tuple[str, ...]
    positions: Array  # rad
    velocities: Array  # rad/s
    efforts: Array  # N m (servo torque)
    time: float  # sim time [s]


class SimRunner:
    """Simulation core for one scene (see module docstring)."""

    def __init__(
        self,
        scene: SimScene,
        *,
        tolerances: Tolerances | None = None,
        abort_on_contact: bool = True,
        contact_abort_depth: float = 0.0,
        feedforward: bool = True,
        start_positions: Mapping[str, float] | None = None,
    ) -> None:
        self.scene = scene
        self.model = scene.model
        self.data = mujoco.MjData(self.model)
        self.joint_names = tuple(scene.joint_names)
        rm = scene.robot
        self._qadr = np.array([rm.qpos_adr[j] for j in self.joint_names])
        self._dadr = np.array([rm.dof_adr[j] for j in self.joint_names])
        self._act = np.array(
            [self.model.actuator(rm.actuator_names[j]).id for j in self.joint_names]
        )
        self._kp = self.model.actuator_gainprm[self._act, 0].copy()
        self._kv = -self.model.actuator_biasprm[self._act, 2].copy()
        self.tolerances = tolerances or Tolerances()
        self.abort_on_contact = abort_on_contact
        self.contact_abort_depth = contact_abort_depth
        self.feedforward = feedforward
        self.limits = self._joint_limits()
        self.start_positions: dict[str, float] = dict(
            start_positions or scene.robot_cfg.home
        )

        self._traj: JointTrajectory | None = None
        self._status: dict[int, TrajectoryStatus] = {}
        self._active_id: int | None = None
        self._next_id = 1
        self._path_tol = np.full(len(self.joint_names), np.inf)
        self._goal_tol = np.full(len(self.joint_names), np.inf)
        self._goal_time = 0.0
        self._hold = np.zeros(len(self.joint_names))

        self._robot_geom = np.zeros(self.model.ngeom, dtype=bool)
        for g, lab in scene.geom_labels.items():
            self._robot_geom[g] = lab.kind == ROBOT
        self._events: dict[tuple[int, int], ContactInfo] = {}
        self.contact_stats = ContactStats()
        self._qacc_buf = np.zeros(self.model.nv)
        self._qfrc_buf = np.zeros(self.model.nv)
        self.reset()

    # ------------------------------------------------------------------ setup
    def _joint_limits(self) -> JointLimits:
        urdf = UrdfModel(self.scene.robot.urdf)
        lo, hi, vel = [], [], []
        for j in self.joint_names:
            r = self.model.jnt_range[self.model.joint(j).id]
            lo.append(r[0])
            hi.append(r[1])
            v = urdf.joints[j].velocity if j in urdf.joints else None
            vel.append(math.inf if not v else v)
        return JointLimits(np.array(lo), np.array(hi), np.array(vel))

    def reset(self, positions: Mapping[str, float] | None = None) -> None:
        """Teleport to ``positions`` (default: start pose), zero velocity, hold.

        Keeps ``data.time`` (sim time stays monotonic); aborts an active goal.
        """
        self._finish_active(
            TrajState.ABORTED, FJTErrorCode.PATH_TOLERANCE_VIOLATED, "reset"
        )
        t = float(self.data.time)
        key = self.model.key(self.scene.robot.home_key).id
        mujoco.mj_resetDataKeyframe(self.model, self.data, key)
        self.data.time = t
        q = dict(self.start_positions if positions is None else positions)
        for i, j in enumerate(self.joint_names):
            if j in q:
                self.data.qpos[self._qadr[i]] = q[j]
        self.data.qvel[:] = 0.0
        self._hold = self.data.qpos[self._qadr].copy()
        self.data.ctrl[self._act] = self._hold
        self.data.qfrc_applied[:] = 0.0
        mujoco.mj_forward(self.model, self.data)
        self._events.clear()

    # ------------------------------------------------------------- readouts
    @property
    def time(self) -> float:
        return float(self.data.time)

    @property
    def timestep(self) -> float:
        return float(self.model.opt.timestep)

    def positions(self) -> Array:
        return self.data.qpos[self._qadr].copy()

    def velocities(self) -> Array:
        return self.data.qvel[self._dadr].copy()

    def joint_state(self) -> JointStateReading:
        return JointStateReading(
            names=self.joint_names,
            positions=self.positions(),
            velocities=self.velocities(),
            efforts=self.data.actuator_force[self._act].copy(),
            time=self.time,
        )

    def tcp_pose(self) -> Array:
        """World pose (4x4) of ``weld_tcp``."""
        return site_pose(self.model, self.data, self.scene.robot.tcp_site)

    def camera_pose(self) -> Array:
        """World pose (4x4) of ``camera_color_optical_frame``."""
        return site_pose(self.model, self.data, self.scene.robot.optical_site)

    # ---------------------------------------------------------- trajectories
    def set_trajectory(
        self,
        joint_names: Sequence[str],
        points: Sequence[TrajectoryPoint],
        *,
        start_time: float | None = None,
        path_tolerance: Mapping[str, float] | None = None,
        goal_tolerance: Mapping[str, float] | None = None,
        goal_time_tolerance: float = 0.0,
    ) -> int:
        """Validate and start a trajectory; return its goal id.

        ``start_time`` is sim time [s] (None or in the past = now). Tolerances
        follow FJT semantics: 0 -> controller default, < 0 -> no check.
        Raises :class:`TrajectoryError` (nothing changes then).
        """
        traj = JointTrajectory.from_goal(
            self.joint_names,
            joint_names,
            points,
            self.positions(),
            self.velocities(),
            self.limits,
        )
        tol = self.tolerances
        self._finish_active(
            TrajState.ABORTED, FJTErrorCode.PATH_TOLERANCE_VIOLATED, "preempted"
        )
        goal_id = self._next_id
        self._next_id += 1
        now = self.time
        start = now if start_time is None or start_time < now else float(start_time)
        self._traj = traj
        self._active_id = goal_id
        self._path_tol = tolerance_vector(self.joint_names, path_tolerance, tol.path)
        self._goal_tol = tolerance_vector(self.joint_names, goal_tolerance, tol.goal)
        self._goal_time = (
            goal_time_tolerance if goal_time_tolerance > 0 else tol.goal_time
        )
        state = TrajState.PENDING if start > now else TrajState.EXECUTING
        self._status[goal_id] = TrajectoryStatus(
            goal_id, state, start_time=start, duration=traj.duration
        )
        return goal_id

    def cancel(self, goal_id: int | None = None) -> bool:
        """Cancel the active goal (if ``goal_id`` matches); hold the current position."""
        if self._active_id is None or (
            goal_id is not None and goal_id != self._active_id
        ):
            return False
        self._finish_active(TrajState.CANCELED, FJTErrorCode.SUCCESSFUL, "canceled")
        return True

    def status(self, goal_id: int) -> TrajectoryStatus:
        return self._status[goal_id]

    @property
    def active_goal(self) -> int | None:
        return self._active_id

    def forget(self, goal_id: int) -> None:
        """Drop a finished goal's status."""
        if goal_id != self._active_id:
            self._status.pop(goal_id, None)

    def _finish_active(self, state: TrajState, code: FJTErrorCode, msg: str) -> None:
        if self._active_id is None:
            return
        st = self._status[self._active_id]
        st.state = state
        st.error_code = code
        st.error_string = msg
        st.actual_positions = self.positions()
        st.actual_velocities = self.velocities()
        self._active_id = None
        self._traj = None
        self._hold = self.positions()
        self.data.qfrc_applied[:] = 0.0

    # ------------------------------------------------------------- stepping
    def _apply_control(self) -> None:
        traj, gid = self._traj, self._active_id
        if traj is None or gid is None:
            self.data.ctrl[self._act] = self._hold
            return
        st = self._status[gid]
        t = self.time - st.start_time
        if st.state == TrajState.PENDING:
            if t < 0:
                self.data.ctrl[self._act] = traj.positions[0]
                st.desired = traj.sample(0.0)
                return
            st.state = TrajState.EXECUTING
        desired = traj.sample(t)
        st.desired = desired
        ctrl = desired.positions
        if self.feedforward:
            ctrl = ctrl + self._kv / self._kp * desired.velocities
            self._qacc_buf[:] = 0.0
            self._qacc_buf[self._dadr] = desired.accelerations
            mujoco.mj_mulM(self.model, self.data, self._qfrc_buf, self._qacc_buf)
            self.data.qfrc_applied[:] = 0.0
            self.data.qfrc_applied[self._dadr] = self._qfrc_buf[self._dadr]
        self.data.ctrl[self._act] = ctrl

    def _check_trajectory(self) -> None:
        traj, gid = self._traj, self._active_id
        if traj is None or gid is None:
            return
        st = self._status[gid]
        if st.state != TrajState.EXECUTING:
            return
        q, qd = self.positions(), self.velocities()
        st.actual_positions, st.actual_velocities = q, qd
        t = self.time - st.start_time
        if t < traj.duration:
            err = np.abs(st.desired.positions - q) if st.desired is not None else 0.0
            bad = err > self._path_tol
            if np.any(bad):
                j = int(np.argmax(bad))
                self._finish_active(
                    TrajState.ABORTED,
                    FJTErrorCode.PATH_TOLERANCE_VIOLATED,
                    f"path tolerance violated: {self.joint_names[j]} error "
                    f"{err[j]:.4f} rad > {self._path_tol[j]:.4f} rad",
                )
            return
        err = np.abs(traj.final_positions - q)
        stopped = np.all(np.abs(qd) <= self.tolerances.stopped_velocity)
        if np.all(err <= self._goal_tol) and stopped:
            st.desired = traj.sample(traj.duration)
            self._finish_active(TrajState.SUCCEEDED, FJTErrorCode.SUCCESSFUL, "")
            self._hold = traj.final_positions.copy()
        elif t > traj.duration + self._goal_time:
            j = int(np.argmax(err - self._goal_tol))
            self._finish_active(
                TrajState.ABORTED,
                FJTErrorCode.GOAL_TOLERANCE_VIOLATED,
                f"goal tolerance violated after {self._goal_time:.2f} s: "
                f"{self.joint_names[j]} error {err[j]:.4f} rad "
                f"(tol {self._goal_tol[j]:.4f}), max |qd| {np.abs(qd).max():.4f} rad/s",
            )
            self._hold = traj.final_positions.copy()

    def _record_contacts(self) -> list[ContactInfo]:
        d = self.data
        if d.ncon == 0:
            return []
        geoms = d.contact.geom[: d.ncon]
        robot = self._robot_geom[geoms]
        idx = np.nonzero(robot.any(axis=1))[0]
        if len(idx) == 0:
            return []
        labels = self.scene.geom_labels
        now = self.time
        new: list[ContactInfo] = []
        worst = 0.0
        for i in idx:
            g1, g2 = int(geoms[i, 0]), int(geoms[i, 1])
            l1, l2 = labels[g1], labels[g2]
            if l1.kind != ROBOT:  # robot first
                g1, g2, l1, l2 = g2, g1, l2, l1
            if l2.kind in CAGE_KINDS:
                kind = "robot_cage"
                element: dict[str, object] | None = {
                    "kind": l2.kind,
                    "id": l2.element_id,
                }
            elif l2.kind == TABLE:
                kind, element = "robot_table", None
            elif l2.kind == ROBOT:
                kind, element = "robot_self", None
            else:
                kind, element = "robot_other", None
            pen = max(0.0, -float(d.contact.dist[i]))
            worst = max(worst, pen)
            key = (g1, g2)
            ev = self._events.get(key)
            if ev is None:
                ev = ContactInfo(
                    kind,
                    l1.geom,
                    l2.geom,
                    l1.body,
                    l2.body,
                    element,
                    pen,
                    d.contact.pos[i].copy(),
                    now,
                    now,
                )
                self._events[key] = ev
                new.append(ev)
            else:
                ev.last_time = now
                ev.steps += 1
                if pen > ev.penetration:
                    ev.penetration = pen
                    ev.position = d.contact.pos[i].copy()
            self.contact_stats.pairs.add((l1.geom, l2.geom))
        self.contact_stats.contact_steps += 1
        self.contact_stats.max_penetration = max(
            self.contact_stats.max_penetration, worst
        )
        if (
            self.abort_on_contact
            and self._active_id is not None
            and worst >= self.contact_abort_depth
        ):
            ev = max(self._events.values(), key=lambda e: e.penetration)
            self._finish_active(
                TrajState.ABORTED,
                FJTErrorCode.PATH_TOLERANCE_VIOLATED,
                f"contact {ev.kind}: {ev.geom1} <-> {ev.geom2} "
                f"(penetration {ev.penetration * 1e3:.1f} mm)",
            )
        return new

    def step(self, n: int = 1) -> None:
        """Advance ``n`` physics steps."""
        for _ in range(n):
            self._apply_control()
            mujoco.mj_step(self.model, self.data)
            self._record_contacts()
            self._check_trajectory()

    def run_for(self, seconds: float) -> None:
        """Step for ``seconds`` of sim time (as fast as possible)."""
        self.step(round(seconds / self.timestep))

    def run_until_done(self, goal_id: int, timeout: float = 60.0) -> TrajectoryStatus:
        """Step until goal ``goal_id`` is terminal or ``timeout`` [s sim] passes."""
        end = self.time + timeout
        while not self._status[goal_id].state.terminal and self.time < end:
            self.step()
        return self._status[goal_id]

    # ------------------------------------------------------------- contacts
    def current_contacts(self) -> list[ContactInfo]:
        """Robot contacts in the current state (after :meth:`forward`)."""
        saved_events, saved_stats = self._events, self.contact_stats
        saved_abort = self.abort_on_contact
        self._events, self.contact_stats = {}, ContactStats()
        self.abort_on_contact = False
        try:
            self._record_contacts()
            return list(self._events.values())
        finally:
            self._events, self.contact_stats = saved_events, saved_stats
            self.abort_on_contact = saved_abort

    def drain_contacts(self) -> list[ContactInfo]:
        """Contact pairs since the last drain (worst penetration per pair)."""
        out = list(self._events.values())
        self._events = {}
        return out

    def forward(self) -> None:
        mujoco.mj_forward(self.model, self.data)


class RealTimePacer:
    """How many physics steps to take to track wall time at ``rtf``.

    ``rtf <= 0`` = as fast as possible (``max_steps`` per call). When the sim
    falls more than ``max_lag`` [s wall] behind, the backlog is dropped (counted
    in ``dropped``) instead of fast-forwarding.
    """

    def __init__(
        self,
        timestep: float,
        rtf: float = 1.0,
        max_lag: float = 0.1,
        max_steps: int = 50,
    ) -> None:
        self.timestep = timestep
        self.rtf = rtf
        self.max_lag = max_lag
        self.max_steps = max_steps
        self._wall0: float | None = None
        self._sim0 = 0.0
        self.dropped = 0.0  # s of sim time skipped (not simulated)

    def steps_due(self, wall: float, sim_time: float) -> int:
        if self.rtf <= 0:
            return self.max_steps
        if self._wall0 is None:
            self._wall0, self._sim0 = wall, sim_time
            return 0
        target = self._sim0 + (wall - self._wall0) * self.rtf
        behind = target - sim_time
        if behind > self.max_lag * self.rtf:
            self.dropped += behind
            self._wall0, self._sim0 = wall, sim_time
            return 0
        return max(0, min(self.max_steps, int(behind / self.timestep)))

    def seconds_until_next(self, wall: float, sim_time: float) -> float:
        """Wall seconds until the next step is due (0 if due now)."""
        if self.rtf <= 0 or self._wall0 is None:
            return 0.0
        target_wall = self._wall0 + (sim_time + self.timestep - self._sim0) / self.rtf
        return max(0.0, target_wall - wall)


def find_clear_start(
    runner: SimRunner,
    positions: Mapping[str, float] | None = None,
    *,
    max_lift: float = 0.6,
    lift_step: float = 0.05,
    clearance_steps: int = 1,
) -> tuple[dict[str, float], float]:
    """Contact-free start pose near ``positions`` (default: robot home).

    If the pose touches the cage/table, the TCP is lifted straight up (world z,
    orientation kept, damped least squares IK) in ``lift_step`` [m] increments up
    to ``max_lift``; the first contact-free lift plus ``clearance_steps`` more
    steps is returned with the lift [m]. Raises ``RuntimeError`` if none is free.
    """
    m = runner.model
    base = dict(positions or runner.scene.robot_cfg.home)
    data = mujoco.MjData(m)
    mujoco.mj_resetDataKeyframe(m, data, m.key(runner.scene.robot.home_key).id)
    qadr, dadr = runner._qadr, runner._dadr
    for i, j in enumerate(runner.joint_names):
        data.qpos[qadr[i]] = base[j]

    def in_contact() -> bool:
        mujoco.mj_forward(m, data)
        geoms = data.contact.geom[: data.ncon]
        return bool(runner._robot_geom[geoms].any()) if data.ncon else False

    if not in_contact():
        return base, 0.0
    site = m.site(runner.scene.robot.tcp_site).id
    mujoco.mj_forward(m, data)
    p0 = data.site_xpos[site].copy()
    R0 = data.site_xmat[site].reshape(3, 3).copy()
    jacp = np.zeros((3, m.nv))
    jacr = np.zeros((3, m.nv))
    lo, hi = runner.limits.lower, runner.limits.upper
    free_since: int | None = None
    n_steps = round(max_lift / lift_step)
    for k in range(1, n_steps + 1):
        target = p0 + np.array([0.0, 0.0, k * lift_step])
        for _ in range(100):
            mujoco.mj_kinematics(m, data)
            mujoco.mj_comPos(m, data)
            pe = target - data.site_xpos[site]
            R = data.site_xmat[site].reshape(3, 3)
            dR = R0 @ R.T
            quat = np.zeros(4)
            mujoco.mju_mat2Quat(quat, dR.reshape(9))
            re = np.zeros(3)
            mujoco.mju_quat2Vel(re, quat, 1.0)
            err = np.concatenate([pe, re])
            if np.linalg.norm(err) < 1e-6:
                break
            mujoco.mj_jacSite(m, data, jacp, jacr, site)
            J = np.vstack([jacp, jacr])[:, dadr]
            dq = J.T @ np.linalg.solve(J @ J.T + 1e-4 * np.eye(6), err)
            q = np.clip(data.qpos[qadr] + dq, lo, hi)
            data.qpos[qadr] = q
        if not in_contact():
            free_since = k if free_since is None else free_since
            if k - free_since >= clearance_steps:
                q = data.qpos[qadr]
                return (
                    {j: float(q[i]) for i, j in enumerate(runner.joint_names)},
                    k * lift_step,
                )
        else:
            free_since = None
    raise RuntimeError(f"no contact-free start pose within {max_lift} m lift")


__all__ = [
    "ContactInfo",
    "ContactStats",
    "JointStateReading",
    "RealTimePacer",
    "SimRunner",
    "Tolerances",
    "TrajState",
    "TrajectoryError",
    "TrajectoryPoint",
    "TrajectoryStatus",
    "find_clear_start",
]
