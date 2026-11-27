"""Fake ABB controller for EGM joint streaming: test the real driver without a robot.

Plays the controller side of EGM (as ``CtrlWeldEGM.mod`` + ``EGMRunJoint`` would):
every ``period`` it sends an ``EgmRobot`` message (joint feedback in degrees,
motors on, EGM running) via UDP to the ROS PC (``abb_hardware_interface``,
port 6511), and follows the joint references from the ``EgmSensor`` replies with
a first-order lag and a speed cap like RAPID's ``\\MaxSpeedDeviation``.

    python -m ctrl_weld.robot.egm_fake --host 127.0.0.1 --port 6511

Not a robot simulation: no dynamics, no limits other than the speed cap. The
protocol is ``egm.proto`` from abb_libegm (vendored in ``ctrl_weld/robot/egm``).
Units on the wire: degrees (joints), mm (Cartesian); this module's API uses deg.
"""

from __future__ import annotations

import argparse
import math
import socket
import time
from collections.abc import Sequence
from dataclasses import dataclass, field

from ctrl_weld.robot.egm import egm_pb2

N_JOINTS = 6


def encode_robot(
    seqno: int,
    tm_ms: int,
    feedback_deg: Sequence[float],
    planned_deg: Sequence[float],
    wall_time: float,
    motors_on: bool = True,
    egm_running: bool = True,
    converged: bool = False,
) -> bytes:
    """Serialized ``EgmRobot`` with every field abb_libegm checks."""
    msg = egm_pb2.EgmRobot()
    msg.header.seqno = seqno & 0xFFFFFFFF
    msg.header.tm = tm_ms & 0xFFFFFFFF
    msg.header.mtype = egm_pb2.EgmHeader.MSGTYPE_DATA
    sec = int(wall_time)
    usec = int((wall_time - sec) * 1e6)
    for part, joints in ((msg.feedBack, feedback_deg), (msg.planned, planned_deg)):
        part.joints.joints.extend(float(j) for j in joints)
        part.cartesian.pos.x = part.cartesian.pos.y = part.cartesian.pos.z = 0.0
        q = part.cartesian.orient
        q.u0, q.u1, q.u2, q.u3 = 1.0, 0.0, 0.0, 0.0
        part.time.sec = sec
        part.time.usec = usec
    msg.motorState.state = (
        egm_pb2.EgmMotorState.MOTORS_ON
        if motors_on
        else egm_pb2.EgmMotorState.MOTORS_OFF
    )
    msg.mciState.state = (
        egm_pb2.EgmMCIState.MCI_RUNNING
        if egm_running
        else egm_pb2.EgmMCIState.MCI_STOPPED
    )
    msg.mciConvergenceMet = converged
    msg.rapidExecState.state = egm_pb2.EgmRapidCtrlExecState.RAPID_RUNNING
    msg.utilizationRate = 0.0
    return msg.SerializeToString()


def decode_sensor(data: bytes) -> list[float] | None:
    """Planned joint references [deg] from a serialized ``EgmSensor`` (or None)."""
    msg = egm_pb2.EgmSensor()
    try:
        msg.ParseFromString(data)
    except Exception:  # noqa: BLE001 - any malformed datagram is ignored
        return None
    if not msg.planned.HasField("joints"):
        return None
    joints = list(msg.planned.joints.joints)
    return joints if len(joints) == N_JOINTS else None


def encode_sensor(seqno: int, planned_deg: Sequence[float]) -> bytes:
    """Serialized ``EgmSensor`` (what the ROS side sends); used by tests."""
    msg = egm_pb2.EgmSensor()
    msg.header.seqno = seqno
    msg.header.tm = 0
    msg.header.mtype = egm_pb2.EgmHeader.MSGTYPE_CORRECTION
    msg.planned.joints.joints.extend(float(j) for j in planned_deg)
    return msg.SerializeToString()


@dataclass
class FakeEgmRobot:
    """Joint state that follows EGM references [deg]."""

    q_deg: list[float]
    max_speed_deg_s: float = 20.0  # like \\MaxSpeedDeviation in CtrlWeldEGM.mod
    tau_s: float = 0.03  # first-order lag of the controller's tracking
    ref_deg: list[float] = field(default_factory=list)
    seqno: int = 0

    def __post_init__(self) -> None:
        if len(self.q_deg) != N_JOINTS:
            raise ValueError(f"need {N_JOINTS} joints, got {len(self.q_deg)}")
        self.q_deg = [float(q) for q in self.q_deg]
        if not self.ref_deg:
            self.ref_deg = list(self.q_deg)

    def set_reference(self, ref_deg: Sequence[float]) -> None:
        self.ref_deg = [float(r) for r in ref_deg]

    def step(self, dt: float) -> None:
        alpha = 1.0 - math.exp(-dt / self.tau_s) if self.tau_s > 0 else 1.0
        cap = self.max_speed_deg_s * dt
        for i, (q, r) in enumerate(zip(self.q_deg, self.ref_deg, strict=True)):
            dq = max(-cap, min(cap, alpha * (r - q)))
            self.q_deg[i] = q + dq

    def converged(self, tol_deg: float = 0.1) -> bool:
        return all(abs(r - q) <= tol_deg for q, r in zip(self.q_deg, self.ref_deg))

    def message(self, t_ms: int, wall_time: float) -> bytes:
        # The first message carries seqno 0 (worst case for the driver's
        # missed-message check; the real controller's start value is unknown).
        msg = encode_robot(
            self.seqno,
            t_ms,
            self.q_deg,
            self.ref_deg,
            wall_time,
            converged=self.converged(),
        )
        self.seqno += 1
        return msg


def run(
    host: str,
    port: int,
    q0_deg: Sequence[float],
    period_s: float = 0.004,
    duration_s: float = 0.0,
    max_speed_deg_s: float = 20.0,
    verbose: bool = True,
) -> FakeEgmRobot:
    """Send ``EgmRobot`` to ``host:port`` every ``period_s`` and follow replies.

    ``duration_s`` <= 0 runs until Ctrl-C. Returns the final robot state.
    """
    robot = FakeEgmRobot(list(q0_deg), max_speed_deg_s=max_speed_deg_s)
    sock = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    sock.bind(("0.0.0.0", 0))
    sock.setblocking(False)
    t0 = time.monotonic()
    next_t = t0
    replies = 0
    last_print = t0
    try:
        while duration_s <= 0 or time.monotonic() - t0 < duration_s:
            now = time.monotonic()
            sock.sendto(
                robot.message(int((now - t0) * 1000), time.time()), (host, port)
            )
            while True:
                try:
                    data = sock.recv(65535)
                except BlockingIOError:
                    break
                ref = decode_sensor(data)
                if ref is not None:
                    robot.set_reference(ref)
                    replies += 1
            robot.step(period_s)
            if verbose and now - last_print >= 1.0:
                last_print = now
                q = " ".join(f"{v:8.3f}" for v in robot.q_deg)
                print(f"[egm_fake] t={now - t0:6.1f}s replies={replies:6d} q_deg=[{q}]")
            next_t += period_s
            delay = next_t - time.monotonic()
            if delay > 0:
                time.sleep(delay)
            else:
                next_t = time.monotonic()
    except KeyboardInterrupt:
        pass
    finally:
        sock.close()
    return robot


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="python -m ctrl_weld.robot.egm_fake")
    parser.add_argument("--host", default="127.0.0.1", help="ROS PC (driver) address")
    parser.add_argument("--port", type=int, default=6511, help="driver EGM UDP port")
    parser.add_argument(
        "--robot", default="gofa_crb15000_12_127", help="start at this config's home"
    )
    parser.add_argument("--rate", type=float, default=250.0, help="Hz (EGM: 250)")
    parser.add_argument("--duration", type=float, default=0.0, help="s, 0 = forever")
    parser.add_argument("--max-speed", type=float, default=20.0, help="deg/s cap")
    parser.add_argument(
        "--start-deg",
        type=float,
        nargs=6,
        default=None,
        help="start joints [deg] (default: the robot config home)",
    )
    ns = parser.parse_args(argv)
    from ctrl_weld.hardware import load_robot_config

    cfg = load_robot_config(ns.robot)
    q0 = ns.start_deg or [math.degrees(q) for q in cfg.home_positions]
    print(f"[egm_fake] sending EgmRobot to {ns.host}:{ns.port} at {ns.rate:g} Hz")
    run(ns.host, ns.port, q0, 1.0 / ns.rate, ns.duration, ns.max_speed)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
