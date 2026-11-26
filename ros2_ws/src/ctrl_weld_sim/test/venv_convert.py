"""Message conversions (no running graph needed)."""

import json

import numpy as np
import pytest

pytest.importorskip("ctrl_weld")

from ctrl_weld.sim.runner import ContactInfo, ContactStats
from ctrl_weld_sim import convert


def test_time_roundtrip() -> None:
    for t in (0.0, 1.5, 12.000000001, 1234.999999999):
        assert convert.time_to_sec(convert.time_msg(t)) == pytest.approx(t, abs=2e-9)


def test_images_roundtrip() -> None:
    stamp = convert.time_msg(1.0)
    rgb = np.random.default_rng(0).integers(0, 255, (4, 6, 3), dtype=np.uint8)
    depth = np.arange(24, dtype=np.uint16).reshape(4, 6) * 1000
    m1 = convert.image_msg(rgb, "rgb8", "cam", stamp)
    m2 = convert.image_msg(depth, "16UC1", "cam", stamp)
    assert m1.step == 18 and m2.step == 12 and m2.is_bigendian == 0
    np.testing.assert_array_equal(convert.image_to_numpy(m1), rgb)
    np.testing.assert_array_equal(convert.image_to_numpy(m2), depth)


def test_camera_info() -> None:
    K = np.array([[400.0, 0, 320], [0, 410.0, 240], [0, 0, 1]])
    msg = convert.camera_info_msg(K, 640, 480, "cam", convert.time_msg(0.0))
    assert list(msg.k) == K.reshape(9).tolist()
    assert list(msg.d) == [0.0] * 5
    assert msg.p[0] == 400.0 and msg.p[3] == 0.0 and msg.p[6] == 240.0


def test_transform() -> None:
    T = np.eye(4)
    T[:3, :3] = [[0, -1, 0], [1, 0, 0], [0, 0, 1]]
    T[:3, 3] = [0.5, 0.1, 0.0]
    msg = convert.transform_msg(T, "world", "cage", convert.time_msg(0.0))
    q = msg.transform.rotation
    assert q.w == pytest.approx(np.sqrt(0.5)) and q.z == pytest.approx(np.sqrt(0.5))
    assert msg.transform.translation.x == 0.5


def test_contacts_json() -> None:
    c = ContactInfo(
        "robot_cage",
        "g1",
        "g2",
        "torch_nozzle",
        "cage",
        {"kind": "bar", "id": 3},
        0.002,
        np.array([0.1, 0.2, 0.3]),
        1.0,
        1.1,
        5,
    )
    data = json.loads(
        convert.contacts_json(1.2, [c], ContactStats(5, 0.002, {("g1", "g2")}))
    )
    assert data["contacts"][0]["dist"] == pytest.approx(-0.002)
    assert data["contacts"][0]["position"] == [0.1, 0.2, 0.3]
    assert data["stats"]["pairs"] == [["g1", "g2"]]


def test_topics_have_sim_names() -> None:
    topics = convert.load_topics()
    assert topics["sim_gt"]["contacts"] == "/sim/gt/contacts"
    assert topics["sim"]["reset"] == "/sim/reset"
