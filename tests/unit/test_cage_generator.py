import copy
import json
from pathlib import Path

import numpy as np
import pytest
from ctrl_weld.cage import Cage, CrossingState
from ctrl_weld.cage.contacts import find_contacts, min_clearance
from ctrl_weld.cage.generator import (
    generate_cage,
    generate_from_config,
    load_cage_params,
)
from ctrl_weld.cage.params import CageParams
from ctrl_weld.geometry import polyline_closest_point, transform_points

BEAM = load_cage_params("beam").to_dict()
MAT = load_cage_params("mat").to_dict()


def _variant(base: dict, **sections: dict) -> dict:
    d = copy.deepcopy(base)
    for key, val in sections.items():
        if isinstance(val, dict):
            d[key] = {**d.get(key, {}), **val}
        else:
            d[key] = val
    return d


VARIANTS = {
    "beam": BEAM,
    "beam_all_faces": _variant(
        BEAM,
        beam={
            "intermediate": {"top": 2, "bottom": 1, "left": 2, "right": 1},
            "bend_segments": 4,
            "intermediate_diameter": 0.012,
        },
        states={"pattern": "random"},
    ),
    "beam_no_jitter": _variant(BEAM, jitter={"bar_end": 0, "spacing": 0, "lateral": 0}),
    "mat": MAT,
    "mat_flat": _variant(
        MAT,
        mat={"top_mat": {"enabled": False}, "x_bar_diameter": 0.012},
        states={"pattern": "checker"},
    ),
}


def _match(cage: Cage) -> None:
    """Analytic crossings agree with find_contacts on the generated bars."""
    contacts = find_contacts(cage.bars, tol=1e-6)
    assert len(contacts) == len(cage.crossings)
    found = {c.bar_ids: c for c in contacts}
    assert len(found) == len(contacts)  # one contact per bar pair
    for c in cage.crossings:
        k = found[c.bar_ids]
        assert np.linalg.norm(k.point - c.point) < 1e-6
        assert abs(k.gap) < 1e-9
        assert k.normal @ c.normal > 1 - 1e-9  # same sign: from bar a to bar b
        assert abs(k.dir_a @ c.dir_a) > 1 - 1e-9
        assert abs(k.dir_b @ c.dir_b) > 1 - 1e-9


@pytest.mark.parametrize("name", sorted(VARIANTS))
@pytest.mark.parametrize("seed", range(8))
def test_ground_truth_matches_contacts(name: str, seed: int) -> None:
    cage = generate_cage(VARIANTS[name], seed)
    _match(cage)
    # No interpenetration: every segment pair is at least touching distance.
    assert min_clearance(cage.bars) > -1e-9


def test_beam_default_counts() -> None:
    cage = generate_from_config("beam", 0)
    roles = [b.role for b in cage.bars]
    assert roles.count("longitudinal") == 6 and roles.count("stirrup") == 7
    assert len(cage.crossings) == 42
    assert cage.meta["counts"] == {
        "bars": 13,
        "crossings": 42,
        "open": 23,
        "tied": 15,
        "welded": 4,
    }


def test_mat_default_counts() -> None:
    cage = generate_from_config("mat", 0)
    roles = [b.role for b in cage.bars]
    assert roles.count("grid_x") == 4 and roles.count("grid_y") == 5
    assert roles.count("top_grid_x") == 2 and roles.count("top_grid_y") == 3
    assert roles.count("chair") == 4
    assert len(cage.crossings) == 20 + 6 + 8


def test_crossing_ids_unique_and_pairs_unique() -> None:
    for cfg in ("beam", "mat"):
        cage = generate_from_config(cfg, 3)
        assert [c.id for c in cage.crossings] == list(range(len(cage.crossings)))
        pairs = [c.bar_ids for c in cage.crossings]
        assert len(set(pairs)) == len(pairs)
        assert all(a < b for a, b in pairs)
        ids = {b.id for b in cage.bars}
        assert ids == set(range(len(cage.bars)))


def test_deterministic_per_seed() -> None:
    for cfg in (BEAM, MAT):
        a = json.dumps(generate_cage(cfg, 7).to_dict())
        b = json.dumps(generate_cage(cfg, 7).to_dict())
        assert a == b
        c = generate_cage(cfg, 8)
        assert json.dumps(c.to_dict()) != a
        pa = np.concatenate([b.points for b in generate_cage(cfg, 7).bars])
        pc = np.concatenate([b.points for b in c.bars])
        assert not np.allclose(pa, pc)


def test_states_do_not_change_geometry() -> None:
    other = _variant(BEAM, states={"tied_fraction": 0.8, "welded_fraction": 0.0})
    a, b = generate_cage(BEAM, 5), generate_cage(other, 5)
    for x, y in zip(a.bars, b.bars, strict=True):
        assert np.array_equal(x.points, y.points)


@pytest.mark.parametrize("pattern", ["corners", "random", "checker"])
def test_state_fractions_honoured(pattern: str) -> None:
    for base in (BEAM, MAT):
        params = _variant(
            base,
            states={"pattern": pattern, "tied_fraction": 0.3, "welded_fraction": 0.2},
        )
        for seed in range(5):
            cage = generate_cage(params, seed)
            n = len(cage.crossings)
            assert len(cage.crossings_in(CrossingState.TIED)) == round(0.3 * n)
            assert len(cage.crossings_in(CrossingState.WELDED)) == round(0.2 * n)
            assert len(cage.tie_wires) == len(cage.crossings_in(CrossingState.TIED))
            assert len(cage.weld_beads) == len(cage.crossings_in(CrossingState.WELDED))
            tied_ids = {c.id for c in cage.crossings_in(CrossingState.TIED)}
            assert {t.crossing_id for t in cage.tie_wires} == tied_ids
            welded = {c.id for c in cage.crossings_in(CrossingState.WELDED)}
            assert {w.crossing_id for w in cage.weld_beads} == welded


def test_random_pattern_varies_with_seed() -> None:
    params = _variant(BEAM, states={"pattern": "random"})
    a = [c.state for c in generate_cage(params, 0).crossings]
    b = [c.state for c in generate_cage(params, 1).crossings]
    assert a != b


def test_corners_pattern_ties_corner_bars_first() -> None:
    cage = generate_from_config("beam", 2)  # 15 tied < 28 corner crossings
    corner_bars = {
        b.id
        for b in cage.bars
        if b.role == "longitudinal"
        and min(abs(b.points[0, 2] - z) for z in (0.0, 0.4)) < 0.03
    }
    assert len(corner_bars) == 4
    stirrups = [b.id for b in cage.bars if b.role == "stirrup"]
    end_stirrups = {stirrups[0], stirrups[-1]}
    for c in cage.crossings:
        corner = c.bar_ids[0] in corner_bars
        end = c.bar_ids[1] in end_stirrups
        if corner and end:  # highest priority: always tied (8 < 15)
            assert c.state is CrossingState.TIED
        if c.state is CrossingState.TIED:
            assert corner or end
    # mat: all chair crossings (needed to stand) are tied first
    mat = generate_from_config("mat", 2)
    chairs = {b.id for b in mat.bars if b.role == "chair"}
    for c in mat.crossings:
        if c.bar_ids[1] in chairs:
            assert c.state is CrossingState.TIED


def test_checker_pattern() -> None:
    params = _variant(MAT, mat={"top_mat": {"enabled": False}})
    params["states"] = {
        "pattern": "checker",
        "tied_fraction": 0.5,
        "welded_fraction": 0,
    }
    cage = generate_cage(params, 0)
    n_y = sum(b.role == "grid_y" for b in cage.bars)
    for c in cage.crossings:
        i, k = c.id // n_y, c.id % n_y
        assert (c.state is CrossingState.TIED) == ((i + k) % 2 == 0)


def test_beam_normals_point_outward() -> None:
    for seed in range(5):
        cage = generate_from_config("beam", seed)
        pts = np.concatenate([b.points for b in cage.bars])
        centroid = pts.mean(axis=0)
        for c in cage.crossings:
            assert np.linalg.norm(c.normal) == pytest.approx(1.0)
            assert abs(c.normal[0]) < 1e-12  # in the stirrup plane
            assert c.normal @ (c.point - centroid) > 0
            assert abs(c.normal @ c.dir_a) < 1e-9 and abs(c.normal @ c.dir_b) < 1e-9


def test_mat_normals() -> None:
    cage = generate_from_config("mat", 0)
    roles = {b.id: b.role for b in cage.bars}
    for c in cage.crossings:
        expected = [0, 1, 0] if roles[c.bar_ids[1]] == "chair" else [0, 0, 1]
        assert np.allclose(c.normal, expected)


def test_stirrups_touch_bars_exactly() -> None:
    cage = generate_from_config("beam", 1)
    for c in cage.crossings:
        a, b = cage.bar(c.bar_ids[0]), cage.bar(c.bar_ids[1])
        _, _, _, da = polyline_closest_point(a.points, c.point)
        _, _, _, db = polyline_closest_point(b.points, c.point)
        assert da == pytest.approx(a.radius, abs=1e-9)
        assert db == pytest.approx(b.radius, abs=1e-9)


def test_tie_wires_wrap_crossing_without_cutting_bars() -> None:
    for cfg in ("beam", "mat"):
        cage = generate_from_config(cfg, 4)
        by_id = {c.id: c for c in cage.crossings}
        for tie in cage.tie_wires[:6]:
            c = by_id[tie.crossing_id]
            ext = np.linalg.norm(tie.points - c.point, axis=1)
            assert ext.max() < 0.045 and tie.radius == pytest.approx(0.0007)
            for bar_id in c.bar_ids:
                bar = cage.bar(bar_id)
                d = [polyline_closest_point(bar.points, p)[3] for p in tie.points]
                assert min(d) >= bar.radius + tie.radius - 1e-6
                assert min(d) < bar.radius + tie.radius + 0.0015  # wraps tightly
            # The loop goes behind bar a (the far side from the torch).
            assert np.any(
                (tie.points - c.point) @ c.normal < -cage.bar(c.bar_ids[0]).radius
            )


def test_weld_beads_at_crossings() -> None:
    cage = generate_from_config("beam", 0)
    by_id = {c.id: c for c in cage.crossings}
    for bead in cage.weld_beads:
        c = by_id[bead.crossing_id]
        assert np.linalg.norm(bead.center - c.point) < 0.005
        assert np.allclose(bead.axes.T @ bead.axes, np.eye(3))
        assert np.all((bead.radii > 0.002) & (bead.radii < 0.02))


def test_default_placement_within_reach() -> None:
    for cfg in ("beam", "mat"):
        cage = generate_from_config(cfg, 0)
        pts = transform_points(
            cage.T_world_cage, np.array([c.point for c in cage.crossings])
        )
        horiz = np.linalg.norm(pts[:, :2], axis=1)
        assert horiz.max() < 0.9 and horiz.min() > 0.2
        assert pts[:, 2].min() >= 0.0 and pts[:, 2].max() < 0.5
        bar_pts = transform_points(
            cage.T_world_cage, np.concatenate([b.points for b in cage.bars])
        )
        assert np.linalg.norm(bar_pts[:, :2], axis=1).max() < 0.95


def test_meta_and_json_roundtrip(tmp_path: Path) -> None:
    cage = generate_from_config("mat", 11)
    assert cage.meta["type"] == "mat" and cage.meta["seed"] == 11
    assert cage.meta["generator_version"]
    assert cage.meta["params"]["mat"]["top_mat"]["enabled"] is True
    assert "beam" not in cage.meta["params"]
    # The resolved params regenerate the same cage.
    again = generate_cage(cage.meta["params"], 11)
    assert json.dumps(again.to_dict()["bars"]) == json.dumps(cage.to_dict()["bars"])
    path = tmp_path / "c.json"
    cage.save(path)
    loaded = Cage.load(path)
    assert len(loaded.weld_beads) == len(cage.weld_beads)
    assert np.allclose(loaded.T_world_cage, cage.T_world_cage)
    _match(loaded)


def test_params_validation() -> None:
    with pytest.raises(ValueError, match="unknown keys"):
        CageParams.from_dict({"beam": {"lenght": 1.0}})
    with pytest.raises(ValueError):
        CageParams.from_dict({"type": "slab"})
    with pytest.raises(ValueError):
        CageParams.from_dict({"states": {"tied_fraction": 0.7, "welded_fraction": 0.5}})
    with pytest.raises(ValueError):
        CageParams.from_dict({"beam": {"bend_segments": 5}})
    p = CageParams.from_dict({"type": "mat", "mat": {"top_mat": {"enabled": False}}})
    assert p.mat.top_mat.height == pytest.approx(0.12)  # defaults kept
    assert generate_cage(p, 0).meta["counts"]["crossings"] == 20
