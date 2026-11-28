"""Cage model importer on small synthetic tube meshes (no challenge data needed)."""

import itertools

import numpy as np
import pytest
import trimesh
from ctrl_weld.cage.importer import (
    AxisSegment,
    ModelCageConfig,
    build_model_cage,
    cage_from_model,
    chain_segments,
    check_expectations,
    import_from_config,
    read_glb,
    snap_diameter,
    tube_axis,
)
from ctrl_weld.cage.model import Cage, CrossingState

R = 0.006  # 12 mm bars [m]
ORIGIN = np.zeros(3)

# Model frame [m]: one C-shaped "longitudinal" bar in the xz plane (legs at
# z = r and z = 0.3 - r) and two "transverse" C bars in yz planes, nested
# inside it (legs touching the longitudinal legs from the inside).
LONG = np.array([[0, 0, R], [1.0, 0, R], [1.0, 0, 0.3 - R], [0, 0, 0.3 - R]])


def _transverse(x: float) -> np.ndarray:
    return np.array(
        [
            [x, -0.3, 3 * R],
            [x, 0.3, 3 * R],
            [x, 0.3, 0.3 - 3 * R],
            [x, -0.3, 0.3 - 3 * R],
        ]
    )


BARS = [LONG, _transverse(0.25), _transverse(0.75)]
CROSSINGS = np.array(
    [[x, 0.0, z] for x in (0.25, 0.75) for z in (2 * R, 0.3 - 2 * R)]
)  # surface contact points


def _tubes(polylines, offset=ORIGIN, scale=1.0) -> list[trimesh.Trimesh]:
    out = []
    for pl in polylines:
        for a, b in itertools.pairwise(pl):
            out.append(
                trimesh.creation.cylinder(
                    radius=R * scale,
                    segment=[(a + offset) * scale, (b + offset) * scale],
                    sections=12,
                )
            )
    return out


def _segments(polylines, offset=ORIGIN) -> list[AxisSegment]:
    return [tube_axis(m.vertices) for m in _tubes(polylines, offset)]


def test_tube_axis_recovers_cylinder() -> None:
    a, b = np.array([0.1, 0.2, 0.3]), np.array([0.5, -0.1, 0.35])
    m = trimesh.creation.cylinder(radius=R, segment=[a, b], sections=12)
    seg = tube_axis(m.vertices)
    ends = sorted([seg.p0, seg.p1], key=lambda p: p[0])
    np.testing.assert_allclose(ends, [a, b], atol=1e-9)
    assert seg.radius == pytest.approx(R, rel=0.05)
    # Short, fat bend chord (length ~ 4 diameters) still works.
    m = trimesh.creation.cylinder(
        radius=R, segment=[a, a + [0.03, 0.03, 0]], sections=12
    )
    seg = tube_axis(m.vertices)
    assert np.linalg.norm(seg.p1 - seg.p0) == pytest.approx(np.hypot(0.03, 0.03))


def test_snap_diameter() -> None:
    assert snap_diameter(0.0059) == pytest.approx(0.006)
    assert snap_diameter(0.00805 / 2) == pytest.approx(0.004)


def test_chain_segments_rebuilds_polylines() -> None:
    segs = _segments(BARS)
    rng = np.random.default_rng(0)
    shuffled = [segs[i] for i in rng.permutation(len(segs))]
    # Flip some segments: chaining must not depend on segment direction.
    shuffled = [
        AxisSegment(s.p1, s.p0, s.radius) if k % 2 else s
        for k, s in enumerate(shuffled)
    ]
    chains = chain_segments(shuffled, tol=1e-4)
    assert len(chains) == 3
    for pts, radius in chains:
        assert len(pts) == 4
        assert radius == pytest.approx(R, rel=0.05)
        match = [b for b in BARS if np.allclose(b[[0, -1]], pts[[0, -1]], atol=1e-6)]
        match += [b for b in BARS if np.allclose(b[[0, -1]], pts[[-1, 0]], atol=1e-6)]
        assert len(match) == 1


def test_chain_segments_rejects_branches() -> None:
    p = np.zeros(3)
    segs = [
        AxisSegment(p, np.array([1.0, 0, 0]), R),
        AxisSegment(p, np.array([0, 1.0, 0]), R),
        AxisSegment(p, np.array([0, 0, 1.0]), R),
    ]
    with pytest.raises(ValueError, match="meet"):
        chain_segments(segs, tol=1e-4)


def test_build_model_cage_frame_and_crossings() -> None:
    offset = np.array([2.0, 3.0, 0.5])  # arbitrary model origin
    bars, crossings, T, rep = build_model_cage(
        _segments(BARS, offset), CROSSINGS + offset, chain_tol=1e-4
    )
    assert rep.n_bars == 3 and rep.n_crossings == 4
    assert rep.diameters_mm == {"12": 3}
    assert rep.max_crossing_gap_m < 1e-6
    assert rep.max_point_offset_m < 1e-6
    np.testing.assert_allclose(rep.bars_extent_m, [1.0 + 2 * R, 0.6 + 2 * R, 0.3])
    # Cage frame: origin at the footprint centre on the support plane.
    np.testing.assert_allclose(T[:3, 3], offset + [0.5, 0.0, 0.0], atol=1e-9)
    pts = np.vstack([b.points for b in bars])
    assert pts[:, 2].min() == pytest.approx(R)
    roles = sorted(b.role for b in bars)
    assert roles == ["longitudinal", "transverse", "transverse"]
    for c in crossings:
        a, b = bars[c.bar_ids[0]], bars[c.bar_ids[1]]
        assert c.state is CrossingState.OPEN
        assert a.role == "transverse" and b.role == "longitudinal"  # inner, outer
        top = c.point[2] > 0.15
        np.testing.assert_allclose(c.normal, [0, 0, 1 if top else -1], atol=1e-9)
        assert abs(c.dir_a @ c.dir_b) < 1e-9


def test_frame_follows_long_side() -> None:
    """A model whose long side is along y gets cage x along it (yaw 90 deg)."""
    Rz = np.array([[0.0, -1, 0], [1, 0, 0], [0, 0, 1]])
    bars_y = [b @ Rz.T for b in BARS]
    bars, _, _, rep = build_model_cage(
        _segments(bars_y), CROSSINGS @ Rz.T, chain_tol=1e-4
    )
    np.testing.assert_allclose(rep.bars_extent_m, [1.0 + 2 * R, 0.6 + 2 * R, 0.3])
    long_bar = next(b for b in bars if b.role == "longitudinal")
    assert np.ptp(long_bar.points[:, 0]) == pytest.approx(1.0)


def test_crossing_without_contact_is_rejected() -> None:
    far = CROSSINGS.copy()
    far[0] += [0.0, 0.0, 0.05]  # nearest bars there are not touching
    with pytest.raises(ValueError, match="from the contact"):
        build_model_cage(_segments(BARS), far, chain_tol=1e-4, crossing_tol=0.002)


def _write_glb(path, scale_mm=True) -> None:
    """GLB like the organizers' file: mesh in mm, node transform scales to m."""
    k = 1000.0 if scale_mm else 1.0
    rebar = trimesh.util.concatenate(_tubes(BARS, scale=k))
    spheres = trimesh.util.concatenate(
        [
            trimesh.creation.icosphere(1, radius=0.01 * k).apply_translation(p * k)
            for p in CROSSINGS
        ]
    )
    scene = trimesh.Scene()
    S = np.diag([1 / k, 1 / k, 1 / k, 1.0])
    scene.add_geometry(rebar, node_name="rebar", geom_name="g0", transform=S)
    scene.add_geometry(spheres, node_name="crossings", geom_name="g1", transform=S)
    path.write_bytes(scene.export(file_type="glb"))


def _config(path) -> dict:
    return {
        "type": "model",
        "model": {"path": str(path), "outline_node": "", "chain_tol": 0.0005},
        "expect": {"crossings": 4, "bars": 3, "diameters_mm": {"12": 3}},
        "placement": {"xyz": [1.0, 0.0, -0.4], "rpy": [0, 0, 0]},
        "states": {"pattern": "random", "tied_fraction": 0.5, "welded_fraction": 0.0},
    }


def test_glb_import_roundtrip(tmp_path) -> None:
    path = tmp_path / "cage.glb"
    _write_glb(path)
    model = read_glb(ModelCageConfig.from_dict(_config(path)).model)
    assert len(model.segments) == 9
    assert len(model.crossing_points) == 4
    cage = import_from_config(_config(path), seed=3)
    assert isinstance(cage, Cage)
    assert cage.meta["type"] == "model" and cage.meta["seed"] == 3
    np.testing.assert_allclose(cage.T_world_cage[:3, 3], [1.0, 0.0, -0.4])
    assert len(cage.crossings_in(CrossingState.TIED)) == 2
    assert len(cage.tie_wires) == 2
    again = import_from_config(_config(path), seed=3)
    assert [c.state for c in again.crossings] == [c.state for c in cage.crossings]
    # JSON roundtrip of the shared model.
    loaded = Cage.from_dict(cage.to_dict())
    assert len(loaded.bars) == 3 and len(loaded.crossings) == 4


def test_expectations(tmp_path) -> None:
    path = tmp_path / "cage.glb"
    _write_glb(path)
    cfg = ModelCageConfig.from_dict(_config(path))
    _, report = cage_from_model(read_glb(cfg.model), cfg, 0)
    assert check_expectations(report, cfg.expect) == []
    bad = {"crossings": 5, "bar_lengths_m": {2.288: 1, 2.0: 2}, "length_tol_m": 0.002}
    problems = check_expectations(report, bad)
    assert any("crossings" in p for p in problems)
    assert any("2.0 m" in p for p in problems)
    assert not any("2.288" in p for p in problems)  # 1 + 0.288 + 1
    d = _config(path)
    d["expect"]["bars"] = 4
    with pytest.raises(ValueError, match="bars 3 != 4"):
        import_from_config(d, 0)


def test_config_validation(tmp_path) -> None:
    with pytest.raises(ValueError, match="model.path"):
        ModelCageConfig.from_dict({"type": "model"})
    with pytest.raises(ValueError, match="unknown"):
        ModelCageConfig.from_dict({"type": "model", "model": {"path": "x"}, "beam": {}})
    with pytest.raises(FileNotFoundError):
        read_glb(
            ModelCageConfig.from_dict(
                {"model": {"path": str(tmp_path / "no.glb")}}
            ).model
        )
