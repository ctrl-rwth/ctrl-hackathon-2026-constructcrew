"""Worker workflow jobs: grid indices, tie/weld split, job file and states."""

import copy
import json

import numpy as np
import pytest
from ctrl_weld.cage.generator import generate_from_config
from ctrl_weld.cage.importer import ModelCageConfig, build_cage_from_chains, finish_cage
from ctrl_weld.cage.model import Cage
from ctrl_weld.job import (
    Job,
    JobParams,
    JobSourceError,
    JobStateError,
    Reason,
    Role,
    SplitRule,
    Status,
    index_crossings,
    plan_split,
)
from ctrl_weld.job.__main__ import main as job_cli

R = 0.006  # [m]


def _cage(chains) -> Cage:
    cfg = ModelCageConfig.from_dict(
        {
            "type": "model",
            "model": {"path": "synthetic"},
            "states": {"tied_fraction": 0.0},
        }
    )
    cage, _ = finish_cage(build_cage_from_chains(chains, None), cfg, 0)
    return cage


def _mat(nx: int, ny: int, pitch: float = 0.1, z: float = 0.0) -> list:
    """nx bars along y (positioned along x) on top of ny bars along x."""
    lx, ly = (nx - 1) * pitch, (ny - 1) * pitch
    out = [
        (np.array([[-0.05, j * pitch, z + R], [lx + 0.05, j * pitch, z + R]]), R)
        for j in range(ny)
    ]
    out += [
        (
            np.array(
                [[i * pitch, -0.05, z + 3 * R], [i * pitch, ly + 0.05, z + 3 * R]]
            ),
            R,
        )
        for i in range(nx)
    ]
    return out  # fmt: skip


@pytest.fixture(scope="module")
def st1000() -> Cage:
    return generate_from_config("st1000_stl", 0)


# --------------------------------------------------------------------------- #
# Grid
# --------------------------------------------------------------------------- #
def test_grid_of_a_single_mat() -> None:
    cage = _cage(_mat(5, 4))
    index = index_crossings(cage)
    assert len(index) == 20
    g = list(index.values())
    assert {x.label for x in g} == {"top"}
    assert {(x.n_i, x.n_j) for x in g} == {(5, 4)}
    assert sorted((x.i, x.j) for x in g) == [
        (i, j) for i in range(1, 6) for j in range(1, 5)
    ]
    assert sum(x.edge for x in g) == 2 * 5 + 2 * 4 - 4
    # i grows along cage x
    by_i = {x.i: cage.crossings[cid].point[0] for cid, x in index.items() if x.j == 1}
    assert [by_i[i] for i in sorted(by_i)] == sorted(by_i.values())


def test_grid_of_st1000_matches_challenge_doc(st1000: Cage) -> None:
    index = index_crossings(st1000)
    faces = {}
    for g in index.values():
        faces.setdefault(g.label, []).append(g)
    assert sorted(faces) == ["bottom", "top"]
    for gs in faces.values():
        assert len(gs) == 187
        assert {(g.n_i, g.n_j) for g in gs} == {(17, 11)}
        assert sum(g.edge for g in gs) == 52
        assert sum(g.edge and g.even for g in gs) == 26
        assert sum(not g.edge and g.even for g in gs) == 68
    top = index[next(cid for cid, g in index.items() if g.label == "top")]
    assert top.face == 0


def test_two_perpendicular_faces_are_separate() -> None:
    flat = _mat(4, 3, z=0.4)  # top face
    # Vertical mat in the plane y = -0.06 (outside the flat one), bars along x and z.
    wall = [
        (np.array([[-0.05, -0.06 - R, z], [0.35, -0.06 - R, z]]), R)
        for z in (0.1, 0.2, 0.3)
    ]
    wall += [(np.array([[x, -0.06 - 3 * R, 0.05], [x, -0.06 - 3 * R, 0.35]]), R)
             for x in (0.0, 0.1, 0.2, 0.3)]  # fmt: skip
    index = index_crossings(_cage(flat + wall))
    labels = sorted({g.label for g in index.values()})
    assert len(labels) == 2 and "top" in labels
    side = [g for g in index.values() if g.label != "top"]
    assert len(side) == 12 and {(g.n_i, g.n_j) for g in side} == {(4, 3)}


# --------------------------------------------------------------------------- #
# Split
# --------------------------------------------------------------------------- #
@pytest.mark.parametrize(
    ("scenario", "tie", "weld"),
    [("A", 104, 136), ("B", 104, 270), ("C", 52, 322), ("D", 52, 188)],
)
def test_st1000_scenarios(st1000: Cage, scenario: str, tie: int, weld: int) -> None:
    params = JobParams.load("default")
    roles = plan_split(index_crossings(st1000), params.rule(scenario))
    vals = list(roles.values())
    assert vals.count(Role.TIE_HAND) == tie
    assert vals.count(Role.ROBOT_WELD) == weld


def test_split_limited_to_top_face(st1000: Cage) -> None:
    index = index_crossings(st1000)
    roles = plan_split(index, SplitRule(("edge",), ("inner_even",)), faces=("top",))
    assert sum(r is Role.ROBOT_WELD for r in roles.values()) == 68
    assert all(
        roles[c] is Role.UNTOUCHED for c, g in index.items() if g.label == "bottom"
    )
    with pytest.raises(ValueError, match="unknown faces"):
        plan_split(index, SplitRule(("edge",), ()), faces=("side",))


def test_split_rule_validation() -> None:
    with pytest.raises(ValueError, match="same crossings"):
        SplitRule(("edge",), ("edge_odd",))
    with pytest.raises(ValueError, match="unknown crossing group"):
        SplitRule(("corners",), ())
    SplitRule(("edge_even",), ("edge_odd", "inner"))  # disjoint


def test_params_load_and_reject_unknown_keys() -> None:
    p = JobParams.load("default")
    assert p.scenario == "A" and set(p.scenarios) == {"A", "B", "C", "D"}
    assert p.search_radius == pytest.approx(0.05)
    with pytest.raises(ValueError, match="unknown keys"):
        JobParams.from_dict({"scenario": "A", "speed": 1})
    with pytest.raises(KeyError):
        JobParams.from_dict({"scenario": "Z"})


# --------------------------------------------------------------------------- #
# Job file and states
# --------------------------------------------------------------------------- #
def _job(cage: Cage, **kw) -> Job:
    return Job.plan(cage, JobParams.load("default"), name="t", t=100.0, **kw)


def test_plan_states(st1000: Cage) -> None:
    job = _job(st1000)
    rep = job.report()
    assert rep["status"]["planned"] == 136
    assert rep["status"]["tie_hand"] == 104
    assert rep["status"]["untouched"] == 134
    c = job.crossings[job.in_status(Status.TIE_HAND)[0]]
    assert c.reason is Reason.PLAN and c.role is Role.TIE_HAND
    assert job.source["sha256"] == st1000.meta["source_sha256"]


def test_transitions(st1000: Cage) -> None:
    job = _job(st1000)
    planned = job.in_status(Status.PLANNED)
    hand = job.in_status(Status.TIE_HAND)
    untouched = job.in_status(Status.UNTOUCHED)
    a, b, c = planned[:3]
    job.mark_welded(a, t=110.0)
    job.mark_skipped(b, "gap", t=120.0, note="2.4 mm")
    assert job.crossings[b].status is Status.TIE_HAND
    assert job.crossings[b].reason is Reason.GAP
    job.mark_tied(b, t=130.0)
    job.mark_tied(hand[0], t=131.0)
    job.mark_tied(c, t=132.0)  # a worker may tie a planned one
    with pytest.raises(JobStateError):
        job.mark_welded(a)  # already welded
    with pytest.raises(JobStateError):
        job.mark_welded(b)  # tied
    with pytest.raises(JobStateError):
        job.mark_skipped(hand[1], "gap")  # not planned
    with pytest.raises(JobStateError):
        job.mark_tied(untouched[0])
    with pytest.raises(JobStateError):
        job.mark_skipped(planned[3], Reason.PLAN)  # not a robot reason
    with pytest.raises(KeyError):
        job.mark_welded(99999)
    assert [e["status"] for e in job.crossings[b].events] == [
        "planned",
        "tie_hand",
        "tied",
    ]
    rep = job.report()
    assert rep["skip_reasons"]["gap"] == 1
    assert rep["status"]["welded"] == 1 and rep["status"]["tied"] == 3


def test_demo_mode_disables_already_tied(st1000: Cage) -> None:
    p = JobParams.load("default")
    p.demo_mode = True
    job = Job.plan(st1000, p, name="demo", t=0.0)
    cid = job.in_status(Status.PLANNED)[0]
    with pytest.raises(JobStateError, match="demo mode"):
        job.mark_skipped(cid, Reason.ALREADY_TIED)
    job.mark_skipped(cid, Reason.UNREACHABLE)


def test_robot_seconds_per_crossing(st1000: Cage) -> None:
    job = _job(st1000)
    for k, cid in enumerate(job.in_status(Status.PLANNED)[:5]):
        job.mark_welded(cid, t=1000.0 + 12.0 * k)
    assert job.report()["robot_s_per_crossing"] == pytest.approx(12.0)


def test_save_load_round_trip(tmp_path, st1000: Cage) -> None:
    job = _job(st1000)
    cid = job.in_status(Status.PLANNED)[0]
    job.mark_welded(cid, t=5.0)
    job.set_pose(np.eye(4), t=6.0, note="localize")
    path = job.save(tmp_path / "jobs" / "t.json")
    assert [p.name for p in path.parent.iterdir()] == ["t.json"]  # no temp files left
    back = Job.load(path, cage=st1000)
    assert back.to_dict() == job.to_dict()
    assert back.crossings[cid].status is Status.WELDED
    assert back.T_world_cage == np.eye(4).tolist()


def test_load_refuses_another_model(tmp_path, st1000: Cage) -> None:
    job = _job(st1000)
    path = job.save(tmp_path / "t.json")
    other = copy.deepcopy(st1000)
    other.meta["source_sha256"] = "0" * 64
    with pytest.raises(JobSourceError, match="changed"):
        Job.load(path, cage=other)
    moved = copy.deepcopy(st1000)
    moved.crossings[7].point = moved.crossings[7].point + [0.01, 0.0, 0.0]
    with pytest.raises(JobSourceError, match="moved"):
        Job.load(path, cage=moved)
    d = json.loads(path.read_text())
    d["version"] = 99
    path.write_text(json.dumps(d))
    with pytest.raises(ValueError, match="version"):
        Job.load(path)


def test_cli_plan_and_report(tmp_path, capsys) -> None:
    out = tmp_path / "j.json"
    assert (
        job_cli(["plan", "--cage", "st1000_stl", "--faces", "top", "--out", str(out)])
        == 0
    )
    text = capsys.readouterr().out
    assert "52 tie by hand, 68 robot welds" in text
    assert job_cli(["report", str(out)]) == 0
    assert '"planned": 68' in capsys.readouterr().out
