"""Fake EGM controller: wire format and tracking (no ROS, no robot)."""

from __future__ import annotations

import socket
import threading

import pytest
from ctrl_weld.robot import egm_fake
from ctrl_weld.robot.egm import egm_pb2


def test_robot_message_has_every_field_libegm_checks() -> None:
    data = egm_fake.encode_robot(7, 123, [1, 2, 3, 4, 5, 6], [0] * 6, 1700000000.25)
    msg = egm_pb2.EgmRobot()
    msg.ParseFromString(data)
    assert msg.header.seqno == 7 and msg.header.tm == 123
    assert msg.header.mtype == egm_pb2.EgmHeader.MSGTYPE_DATA
    assert list(msg.feedBack.joints.joints) == [1, 2, 3, 4, 5, 6]
    for part in (msg.feedBack, msg.planned):
        assert part.HasField("cartesian") and part.cartesian.HasField("orient")
        assert part.time.sec == 1700000000 and part.time.usec == 250000
    assert msg.motorState.state == egm_pb2.EgmMotorState.MOTORS_ON
    assert msg.mciState.state == egm_pb2.EgmMCIState.MCI_RUNNING
    assert msg.rapidExecState.state == egm_pb2.EgmRapidCtrlExecState.RAPID_RUNNING
    assert msg.HasField("mciConvergenceMet")


def test_sensor_roundtrip_and_garbage() -> None:
    ref = [10.0, -20.0, 30.0, 0.0, 45.0, -5.0]
    assert egm_fake.decode_sensor(egm_fake.encode_sensor(1, ref)) == ref
    assert egm_fake.decode_sensor(b"\xff\xfe garbage") is None
    assert egm_fake.decode_sensor(egm_fake.encode_sensor(1, [1.0, 2.0])) is None


def test_tracking_respects_speed_cap() -> None:
    robot = egm_fake.FakeEgmRobot([0.0] * 6, max_speed_deg_s=20.0, tau_s=0.0)
    robot.set_reference([10.0, 0, 0, 0, 0, -10.0])
    dt = 0.005  # 50 steps per 0.25 s
    for _ in range(round(0.25 / dt)):
        robot.step(dt)
    assert robot.q_deg[0] == pytest.approx(5.0, abs=0.01)  # 20 deg/s * 0.25 s
    assert robot.q_deg[5] == pytest.approx(-5.0, abs=0.01)
    for _ in range(round(1.0 / dt)):
        robot.step(dt)
    assert robot.converged()
    with pytest.raises(ValueError):
        egm_fake.FakeEgmRobot([0.0] * 5)


def test_udp_loop_follows_a_sensor() -> None:
    """A tiny stand-in for the driver replies with a fixed reference."""
    server = socket.socket(socket.AF_INET, socket.SOCK_DGRAM)
    server.bind(("127.0.0.1", 0))
    server.settimeout(0.5)
    port = server.getsockname()[1]
    target = [3.0, -3.0, 2.0, 0.0, 1.0, 0.5]
    got: list[int] = []
    stop = threading.Event()

    def serve() -> None:
        while not stop.is_set():
            try:
                data, addr = server.recvfrom(65535)
            except TimeoutError:
                continue
            msg = egm_pb2.EgmRobot()
            msg.ParseFromString(data)
            got.append(msg.header.seqno)
            server.sendto(egm_fake.encode_sensor(len(got), target), addr)

    th = threading.Thread(target=serve, daemon=True)
    th.start()
    try:
        robot = egm_fake.run("127.0.0.1", port, [0.0] * 6, 0.004, 0.6, verbose=False)
    finally:
        stop.set()
        th.join(timeout=2)
        server.close()
    assert len(got) > 50
    assert got == sorted(got)
    assert robot.q_deg == pytest.approx(target, abs=0.2)
