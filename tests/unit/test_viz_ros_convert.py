"""ROS message converters and live-twin helpers, with SimpleNamespace stand-ins."""

import json
from types import SimpleNamespace as NS

import numpy as np
import pytest
import rerun as rr
from ctrl_weld.cage.model import Bar, Cage, Crossing, CrossingState
from ctrl_weld.viz import live, ros_convert, scene
from scipy.spatial.transform import Rotation


def stamp(t: float) -> NS:
    sec, nanosec = ros_convert.sec_to_stamp_fields(t)
    return NS(sec=sec, nanosec=nanosec)


def vec(x: float, y: float, z: float) -> NS:
    return NS(x=x, y=y, z=z)


def image(arr: np.ndarray, encoding: str, pad: int = 0, big: bool = False) -> NS:
    h, w = arr.shape[:2]
    a = arr.astype(arr.dtype.newbyteorder(">" if big else "<"))
    rows = a.reshape(h, -1).view(np.uint8)
    rows = np.concatenate([rows, np.zeros((h, pad), np.uint8)], axis=1)
    return NS(
        height=h,
        width=w,
        encoding=encoding,
        is_bigendian=int(big),
        step=rows.shape[1],
        data=rows.tobytes(),
    )


# ------------------------------------------------------------------ basics


def test_stamp_roundtrip() -> None:
    assert ros_convert.stamp_to_sec(stamp(12.25)) == pytest.approx(12.25)
    assert ros_convert.sec_to_stamp_fields(3.9999999999) == (3, 999_999_999)


def test_quaternion_roundtrip() -> None:
    R = Rotation.from_euler("xyz", [0.3, -1.1, 2.5]).as_matrix()
    q = ros_convert.matrix_to_quat_xyzw(R)
    np.testing.assert_allclose(ros_convert.quat_xyzw_to_matrix(q), R, atol=1e-12)
    np.testing.assert_allclose(np.abs(q), np.abs(Rotation.from_matrix(R).as_quat()))
    tf = NS(translation=vec(1, 2, 3), rotation=NS(x=q[0], y=q[1], z=q[2], w=q[3]))
    T = ros_convert.transform_to_matrix(tf)
    np.testing.assert_allclose(T[:3, :3], R, atol=1e-12)
    np.testing.assert_allclose(T[:3, 3], [1, 2, 3])
    pose = NS(position=vec(1, 2, 3), orientation=tf.rotation)
    np.testing.assert_allclose(ros_convert.pose_to_matrix(pose), T)


# ------------------------------------------------------------------ images


def test_rgb_and_bgr_with_padding() -> None:
    rgb = np.random.default_rng(0).integers(0, 255, (4, 5, 3), dtype=np.uint8)
    out = ros_convert.image_to_numpy(image(rgb, "rgb8", pad=3))
    np.testing.assert_array_equal(out, rgb)
    out = ros_convert.image_to_numpy(image(rgb[..., ::-1].copy(), "bgr8"))
    np.testing.assert_array_equal(out, rgb)
    rgba = np.concatenate([rgb, np.full((4, 5, 1), 9, np.uint8)], axis=2)
    np.testing.assert_array_equal(ros_convert.image_to_numpy(image(rgba, "rgba8")), rgb)


@pytest.mark.parametrize("big", [False, True])
def test_depth_16uc1_and_32fc1(big: bool) -> None:
    d = np.array([[0, 500], [1000, 65535]], np.uint16)
    out = ros_convert.image_to_numpy(image(d, "16UC1", pad=2, big=big))
    assert out.dtype == np.uint16
    np.testing.assert_array_equal(out, d)
    f = np.array([[0.5, np.nan], [1.25, 0.0]], np.float32)
    out = ros_convert.image_to_numpy(image(f, "32FC1", big=big))
    np.testing.assert_array_equal(out, f)
    assert ros_convert.depth_meter("16UC1") == 1000.0
    assert ros_convert.depth_meter("32FC1") == 1.0
    z = ros_convert.depth_to_meters(d, 1000.0)
    assert np.isnan(z[0, 0]) and z[0, 1] == pytest.approx(0.5)


def test_image_errors() -> None:
    with pytest.raises(ValueError, match="unsupported"):
        ros_convert.image_to_numpy(image(np.zeros((2, 2), np.uint8), "yuv422"))
    msg = image(np.zeros((2, 2), np.uint16), "16UC1")
    msg.data = msg.data[:-1]
    with pytest.raises(ValueError, match="bytes"):
        ros_convert.image_to_numpy(msg)
    with pytest.raises(ValueError):
        ros_convert.depth_meter("rgb8")


def test_camera_info() -> None:
    K = [[200.0, 0, 80], [0, 210.0, 60], [0, 0, 1]]
    info = NS(k=np.array(K).reshape(-1), width=160, height=120)
    K_out, w, h = ros_convert.camera_info_to_K(info)
    np.testing.assert_allclose(K_out, K)
    assert (w, h) == (160, 120)
    assert ros_convert.camera_info_to_K(NS(k=[0.0] * 9, width=1, height=1))[0] is None


def test_backproject_depth_roundtrip() -> None:
    K = np.array([[100.0, 0, 20], [0, 100.0, 10], [0, 0, 1]])
    depth = np.zeros((20, 40), np.uint16)
    depth[10, 20] = 500  # principal point, 0.5 m
    depth[10, 30] = 1000  # 10 px right at 1 m -> x = 0.1 m
    depth[0, 0] = 5000  # beyond z_max
    T = np.eye(4)
    T[:3, 3] = [1.0, 2.0, 3.0]
    rgb = np.zeros((20, 40, 3), np.uint8)
    rgb[10, 30] = (1, 2, 3)
    pts, colors = ros_convert.backproject_depth(
        depth, K, meter=1000.0, z_max=2.0, T_world_cam=T, rgb=rgb
    )
    np.testing.assert_allclose(pts, [[1.0, 2.0, 3.5], [1.1, 2.0, 4.0]], atol=1e-6)
    assert colors is not None
    np.testing.assert_array_equal(colors[1], (1, 2, 3))
    pts, colors = ros_convert.backproject_depth(depth, K, stride=20, max_points=1)
    assert len(pts) <= 1 and colors is None
    pts, _ = ros_convert.backproject_depth(
        depth.astype(np.float32) / 1000, K, meter=1.0, max_points=1
    )
    assert len(pts) == 1


def test_subsample_indices() -> None:
    assert len(ros_convert.subsample_indices(10, None)) == 10
    idx = ros_convert.subsample_indices(1000, 50, np.random.default_rng(1))
    assert len(idx) == 50 and len(set(idx)) == 50 and np.all(np.diff(idx) > 0)


# ----------------------------------------------------------- joints, plans


def test_joint_state() -> None:
    msg = NS(name=["a", "b", "c"], position=[0.1, 0.2])
    assert ros_convert.joint_state_to_dict(msg) == {"a": 0.1, "b": 0.2}


def traj(names: list[str], points: list[tuple[list[float], float]]) -> NS:
    return NS(
        joint_names=names,
        points=[NS(positions=p, time_from_start=stamp(t)) for p, t in points],
    )


def test_joint_trajectory_and_display_trajectory() -> None:
    jt = traj(["a"], [([0.0], 0.0), ([1.0], 0.5)])
    w, t = ros_convert.joint_trajectory_to_waypoints(jt, start={"a": 9, "b": 2})
    assert w == [{"a": 0.0, "b": 2}, {"a": 1.0, "b": 2}] and t == [0.0, 0.5]
    msg = NS(
        trajectory_start=NS(joint_state=NS(name=["a", "b"], position=[5.0, 7.0])),
        trajectory=[
            NS(joint_trajectory=jt),
            NS(joint_trajectory=traj(["b"], [([3.0], 1.0)])),
        ],
    )
    w, t = ros_convert.display_trajectory_to_waypoints(msg)
    assert t == pytest.approx([0.0, 0.5, 1.5])
    assert w[0] == {"a": 0.0, "b": 7.0}
    assert w[-1] == {"a": 1.0, "b": 3.0}


# ---------------------------------------------------------- cage, crossings


def crossing_msg(cid: int, state: int, normal: tuple = (0, 0, 1)) -> NS:
    return NS(
        id=cid,
        bar_ids=[0, 1],
        point=vec(0.1 * cid, 0, 0),
        dir_a=vec(2, 0, 0),
        dir_b=vec(0, 0, 0),  # zero -> fallback
        normal=vec(*normal),
        state=state,
        confidence=0.9,
    )


def test_crossings_states_and_unknown() -> None:
    msgs = [crossing_msg(i, s) for i, s in enumerate([0, 1, 2, 3, 7])]
    crossings, unknown = ros_convert.crossings_from_msgs(msgs)
    assert [c.state for c in crossings] == [
        CrossingState.OPEN,
        CrossingState.TIED,
        CrossingState.WELDED,
        CrossingState.OPEN,
        CrossingState.OPEN,
    ]
    assert unknown == {3, 4}
    np.testing.assert_allclose(crossings[0].dir_a, [1, 0, 0])
    np.testing.assert_allclose(crossings[0].dir_b, [0, 1, 0])
    for state in CrossingState:
        assert ros_convert.STATE_FROM_MSG[ros_convert.STATE_TO_MSG[state]] == state


def test_cage_model_and_crossing_array() -> None:
    bars = [
        NS(id=0, radius=0.006, role="x", points=[vec(0, 0, 0), vec(1, 0, 0)]),
        NS(id=1, radius=0.0, role="", points=[vec(0, 0, 0), vec(0, 1, 0)]),
        NS(id=2, radius=0.006, role="x", points=[vec(0, 0, 0)]),  # dropped
    ]
    header = NS(frame_id="world", stamp=stamp(1.0))
    T = np.eye(4)
    T[0, 3] = 0.5
    msg = NS(header=header, bars=bars, crossings=[crossing_msg(0, 3)])
    cage, unknown = ros_convert.cage_from_cage_model(msg, T)
    assert [b.id for b in cage.bars] == [0, 1]
    assert cage.bars[1].radius == 0.005 and cage.bars[1].role == "bar"
    assert unknown == {0} and cage.T_world_cage[0, 3] == 0.5
    arr = NS(header=header, crossings=[crossing_msg(0, 1), crossing_msg(1, 2)])
    cage, unknown = ros_convert.cage_from_crossing_array(arr)
    assert len(cage.crossings) == 2 and not cage.bars and not unknown


def test_cage_json_roundtrip() -> None:
    cage = Cage(
        [Bar(0, [[0, 0, 0], [1, 0, 0]], 0.006), Bar(1, [[0, 0, 0], [0, 1, 0]], 0.006)],
        [Crossing(0, (0, 1), [0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1], "tied")],
    )
    out = ros_convert.cage_from_json(json.dumps(cage.to_dict()))
    assert out.crossings[0].state == CrossingState.TIED and len(out.bars) == 2


def test_contacts_json_formats() -> None:
    text = json.dumps(
        {
            "contacts": [
                {"pos": [1, 2, 3], "body1": "torch_nozzle", "body2": "bar_3"},
                {"position": [0, 0, 0], "geom1": "g1", "geom2": "g2", "dist": -0.001},
                {"point": [0, 0, 1], "bodies": ["a", "b"], "force": [3, 4, 0]},
                {"pos": [1, 2]},  # bad position: skipped
                {"body1": "x"},  # no position: skipped
            ]
        }
    )
    contacts = ros_convert.contacts_from_json(text)
    assert [c.label for c in contacts] == ["torch_nozzle|bar_3", "g1|g2", "a|b"]
    assert contacts[1].distance == pytest.approx(-0.001)
    assert contacts[2].force == pytest.approx(5.0)
    assert ros_convert.contacts_from_json("[]") == []
    assert ros_convert.contacts_from_json("") == []
    assert len(ros_convert.contacts_from_json(json.dumps([{"p": [0, 0, 0]}]))) == 1


# ------------------------------------------------------------ point clouds


def cloud_msg(xyz: np.ndarray, rgb: np.ndarray | None, pad: int = 4) -> NS:
    fields = [
        NS(name=n, offset=4 * i, datatype=7, count=1) for i, n in enumerate("xyz")
    ]
    names, formats = ["x", "y", "z"], ["<f4"] * 3
    if rgb is not None:
        fields.append(NS(name="rgb", offset=12, datatype=7, count=1))
        names.append("rgb")
        formats.append("<u4")
    dtype = np.dtype(
        {
            "names": names,
            "formats": formats,
            "offsets": [0, 4, 8, 12][: len(names)],
            "itemsize": 16 + pad,
        }
    )
    arr = np.zeros(len(xyz), dtype)
    for i, n in enumerate("xyz"):
        arr[n] = xyz[:, i]
    if rgb is not None:
        arr["rgb"] = (
            (rgb[:, 0].astype(np.uint32) << 16)
            | (rgb[:, 1].astype(np.uint32) << 8)
            | rgb[:, 2]
        )
    return NS(
        header=NS(frame_id="world"),
        height=1,
        width=len(xyz),
        fields=fields,
        is_bigendian=False,
        point_step=dtype.itemsize,
        row_step=dtype.itemsize * len(xyz),
        data=arr.tobytes(),
    )


def test_pointcloud2_xyz_rgb_and_nan() -> None:
    xyz = np.array([[0, 0, 1], [np.nan, 0, 0], [1, 2, 3]], np.float32)
    rgb = np.array([[255, 0, 0], [0, 0, 0], [1, 2, 3]], np.uint8)
    pts, colors = ros_convert.pointcloud2_to_numpy(cloud_msg(xyz, rgb))
    np.testing.assert_allclose(pts, xyz[[0, 2]])
    assert colors is not None
    np.testing.assert_array_equal(colors, rgb[[0, 2]])
    pts, colors = ros_convert.pointcloud2_to_numpy(cloud_msg(xyz, None), max_points=1)
    assert pts.shape == (1, 3) and colors is None
    bad = cloud_msg(xyz, None)
    bad.fields = bad.fields[:2]
    with pytest.raises(ValueError, match="'z'"):
        ros_convert.pointcloud2_to_numpy(bad)


def test_pointcloud2_with_sensor_msgs_py() -> None:
    pc2 = pytest.importorskip("sensor_msgs_py.point_cloud2")
    header = pytest.importorskip("std_msgs.msg").Header(frame_id="world")
    xyz = np.random.default_rng(0).random((50, 3)).astype(np.float32)
    msg = pc2.create_cloud_xyz32(header, xyz)
    pts, colors = ros_convert.pointcloud2_to_numpy(msg)
    np.testing.assert_allclose(pts, xyz)
    assert colors is None
    T = np.eye(4)
    T[2, 3] = 1.0
    np.testing.assert_allclose(
        ros_convert.transform_points(pts, T)[:, 2], xyz[:, 2] + 1
    )


# ------------------------------------------------------------ live helpers


def test_rate_limiter() -> None:
    lim = live.RateLimiter(10.0)
    accepted = [t for t in np.arange(0.0, 1.0, 0.01) if lim.ready(float(t))]
    assert 9 <= len(accepted) <= 11
    assert lim.ready(0.0)  # time jumped back (sim reset): re-armed
    assert all(live.RateLimiter(0).ready(0.0) for _ in range(3))


def test_callback_stats() -> None:
    stats = live.CallbackStats()
    f = stats.wrap("sum", lambda n: sum(range(n)))
    assert f(1000) == sum(range(1000))
    with stats.measure("sum"):
        pass
    snap = stats.snapshot()
    assert snap["sum"]["count"] == 2 and snap["sum"]["wall_ms_max"] >= 0
    assert "sum: n=2" in stats.summary()
    assert live.CallbackStats().summary() == "no callbacks yet"


def test_topics() -> None:
    topics = live.load_topics()
    assert live.topic(topics, "robot.joint_states", "x") == "/joint_states"
    assert live.topic(topics, "sim_gt.contacts", "x") == "/sim/gt/contacts"
    assert live.topic(topics, "pipeline.planned_path", "x") == "/display_planned_path"
    assert live.topic(topics, "nope.nothing", "/default") == "/default"


# ------------------------------------------------------- scene additions


def test_live_overlays_log() -> None:
    rec = rr.new_recording("test_viz_live_overlays")
    mem = rec.memory_recording()
    cage = Cage(
        [Bar(0, [[0, 0, 0], [1, 0, 0]], 0.006)],
        [Crossing(3, (0, 0), [0, 0, 0], [1, 0, 0], [0, 1, 0], [0, 0, 1])],
    )
    assert scene.log_unknown_crossings(cage, {3}, time=0.0, recording=rec) == 1
    assert scene.log_unknown_crossings(cage, set(), recording=rec) == 0
    scene.log_contacts(np.zeros((2, 3)), ["a|b", "c|d"], time=1.0, recording=rec)
    scene.log_contacts(np.zeros((0, 3)), recording=rec)
    scene.clear(scene.GT, time=2.0, recording=rec)
    K = np.array([[100.0, 0, 8], [0, 100.0, 6], [0, 0, 1]])
    rgb = np.zeros((12, 16, 3), np.uint8)
    scene.log_camera(
        scene.CAMERA, K, 16, 12, np.eye(4), rgb=rgb, jpeg_quality=80, recording=rec
    )
    rec.flush()
    assert mem.num_msgs() > 0
