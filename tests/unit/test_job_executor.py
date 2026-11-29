"""Job executor state machine with a FakeCell (no threads: run_pending)."""

import numpy as np
import pytest
from ctrl_weld.cage.generator import generate_from_config
from ctrl_weld.cage.model import Cage
from ctrl_weld.job import Job, JobParams, Status
from ctrl_weld.job.executor import ALLOWED, CommandRejected, Executor, FakeCell, State


@pytest.fixture(scope="module")
def cage() -> Cage:
    return generate_from_config("st1000_stl", 0)


def _ex(cage: Cage, tmp_path, **cell_kw) -> Executor:
    T = np.asarray(cage.T_world_cage)
    ex = Executor(FakeCell(T, **cell_kw), clock=lambda: 0.0)
    job = Job.plan(cage, JobParams.load("default"), name="t", faces=("top",), t=0.0)
    ex.submit("load", job=job, cage=cage, path=tmp_path / "t.json")
    ex.run_pending()
    return ex


def test_happy_path(cage: Cage, tmp_path) -> None:
    ex = _ex(cage, tmp_path)
    assert ex.state is State.PLANNED
    with pytest.raises(CommandRejected):
        ex.submit("start")  # not localized yet
    ex.submit("localize")
    ex.run_pending()
    assert ex.state is State.READY and ex.job.T_world_cage is not None
    ex.submit("start")
    ex.run_pending()
    assert ex.state is State.DONE
    rep = ex.job.report()
    assert rep["status"]["welded"] == 68 and rep["status"]["planned"] == 0
    back = Job.load(tmp_path / "t.json")  # saved after every crossing
    assert back.report()["status"]["welded"] == 68


def test_out_of_reach_goes_to_move_robot_and_hand_over(cage: Cage, tmp_path) -> None:
    ex = _ex(cage, tmp_path, reach=1.25)
    ex.submit("localize")
    ex.run_pending()
    ex.submit("start")
    ex.run_pending()
    assert ex.state is State.MOVE_ROBOT
    n = len(ex.out_of_reach)
    assert 0 < n < 68
    assert ex.job.report()["status"]["planned"] == n  # not skipped, still planned
    assert "hand_over" in ALLOWED[State.MOVE_ROBOT]
    ex.submit("hand_over")
    ex.run_pending()
    assert ex.state is State.DONE
    assert ex.job.report()["skip_reasons"]["unreachable"] == n


def test_reach_check_after_localize_marks_out_of_reach_before_start(
    cage: Cage, tmp_path
) -> None:
    ex = _ex(cage, tmp_path, reach=1.25)
    states = []
    ex.on_change = lambda snap: states.append(snap.state)
    ex.submit("localize")
    ex.run_pending()
    assert State.CHECKING in states and ex.state is State.READY
    far = set(ex.out_of_reach)
    assert 0 < len(far) < 68  # known before Start
    assert ex.reach == {"checked": 68, "total": 68, "done": True, "far": len(far)}
    assert ex.snapshot().to_dict()["reach"]["done"]
    ex.submit("start")
    ex.run_pending()
    assert ex.state is State.MOVE_ROBOT
    assert set(ex.out_of_reach) == far  # the run agrees with the check
    assert ex.job.report()["status"]["welded"] == 68 - len(far)


def test_stop_ends_the_reach_check_early(cage: Cage, tmp_path) -> None:
    ex = _ex(cage, tmp_path)
    real = ex.cell.check_reach
    calls = []

    def check(t, seed):
        calls.append(t.id)
        if len(calls) == 5:
            ex.submit("stop")  # allowed while checking
        return real(t, seed)

    ex.cell.check_reach = check
    ex.submit("localize")
    ex.run_pending()
    assert ex.state is State.READY
    assert len(calls) == 5 and not ex.reach["done"]
    ex.submit("start")  # unchecked crossings are tried in the run
    ex.run_pending()
    assert ex.state is State.DONE


def test_contact_skips_unreachable(cage: Cage, tmp_path) -> None:
    ex = _ex(cage, tmp_path, contact_every=10)
    ex.submit("localize")
    ex.run_pending()
    ex.submit("start")
    ex.run_pending()
    rep = ex.job.report()
    assert rep["skip_reasons"]["unreachable"] == 6
    assert rep["status"]["welded"] == 62
    c = ex.job.crossings[ex.job.in_status(Status.TIE_HAND)[-1]]
    assert c.events[-1].get("note") in ("contact", None)


def test_pause_then_resume(cage: Cage, tmp_path) -> None:
    ex = _ex(cage, tmp_path)
    ex.submit("localize")
    ex.run_pending()
    calls = {"n": 0}
    orig = ex.cell.execute

    def execute(plan, dwell):
        calls["n"] += 1
        if calls["n"] == 3:
            ex.submit("pause")  # pressed while the robot welds crossing 3
        return orig(plan, dwell)

    ex.cell.execute = execute
    ex.submit("start")
    ex.run_pending()
    assert ex.state is State.PAUSED
    assert ex.job.report()["status"]["welded"] == 3
    ex.submit("start")
    ex.run_pending()
    assert ex.state is State.DONE


def test_mark_tied_while_planned_is_not_welded(cage: Cage, tmp_path) -> None:
    ex = _ex(cage, tmp_path)
    cid = ex.job.in_status(Status.PLANNED)[0]
    ex.submit("mark_tied", crossing_id=cid)
    assert ex.job.crossings[cid].status is Status.TIED
    with pytest.raises(CommandRejected):
        ex.submit("mark_tied", crossing_id=cid)  # already tied
    ex.submit("localize")
    ex.run_pending()
    ex.submit("start")
    ex.run_pending()
    assert ex.job.crossings[cid].status is Status.TIED
    assert ex.job.report()["status"]["welded"] == 67


def test_mark_all_tied_ties_every_tie_hand_crossing_only(cage: Cage, tmp_path) -> None:
    ex = _ex(cage, tmp_path)
    tie = ex.job.in_status(Status.TIE_HAND)
    planned = ex.job.in_status(Status.PLANNED)
    assert tie and planned
    views = []
    ex.on_change = views.append
    ex.submit("mark_all_tied")
    assert ex.job.in_status(Status.TIED) == tie  # the robot's crossings stay planned
    assert ex.job.in_status(Status.PLANNED) == planned
    assert len(views) == 1  # one view update for the whole batch
    assert Job.load(tmp_path / "t.json").in_status(Status.TIED) == tie
    ex.submit("mark_all_tied")  # nothing left: a no-op, not an error
    assert ex.job.in_status(Status.TIED) == tie


def test_errors_land_in_error_state(cage: Cage, tmp_path) -> None:
    ex = _ex(cage, tmp_path)

    def boom():
        raise RuntimeError("no cage pose")

    ex.cell.localize = boom
    ex.submit("localize")
    ex.run_pending()
    assert ex.state is State.ERROR and "no cage pose" in ex.message


def test_threaded_stop_cancels_motion(cage: Cage, tmp_path) -> None:
    import time

    ex = _ex(cage, tmp_path, move_time=0.5)
    ex.submit("localize")
    ex.run_pending()
    ex.start_thread()
    ex.submit("start")
    time.sleep(0.2)
    ex.submit("stop")
    for _ in range(50):
        if ex.state is State.PAUSED:
            break
        time.sleep(0.05)
    ex.shutdown()
    assert ex.state is State.PAUSED
    assert ex.job.report()["status"]["welded"] == 0


def test_motion_cell_on_fake_io(cage: Cage, tmp_path) -> None:
    """Executor + MotionCell + real IK, robot I/O faked (joint state follows the goal)."""
    from ctrl_weld.cell import place_cage
    from ctrl_weld.config import load_config
    from ctrl_weld.description import build_cell_urdf
    from ctrl_weld.hardware import load_cell_config
    from ctrl_weld.job.executor import ExecResult
    from ctrl_weld.job.motion_cell import MotionCell
    from ctrl_weld.planning.weld_motion import WeldMotionPlanner
    from ctrl_weld.planning.weld_pose import Arm
    from ctrl_weld.urdf import UrdfModel

    home = load_config("robot", "gofa_crb15000_12_127")["home"]
    gt = place_cage(cage, load_cell_config("test_stand_short"))

    class IO:
        def __init__(self):
            self.q, self.runs = dict(home), []

        def joint_positions(self):
            return dict(self.q)

        def run(self, knots):
            self.runs.append(knots)
            self.q = dict(knots[-1].q)
            return ExecResult(True)

        def cancel(self):
            pass

        def cage_pose(self):
            return np.asarray(gt.T_world_cage)

    io = IO()
    arm = Arm(
        UrdfModel.from_string(build_cell_urdf(cell="test_stand_short")), "weld_tcp"
    )
    p = JobParams.load("default")
    planner = WeldMotionPlanner(arm, velocity_scaling=0.25, **p.motion)
    ex = Executor(MotionCell(io, planner, home), clock=lambda: 0.0)
    job = Job.plan(cage, p, name="t", faces=("top",), t=0.0)
    # Only a handful of crossings near the robot, to keep the IK time down.
    near = sorted(
        job.in_status(Status.PLANNED), key=lambda c: cage.crossings[c].point[0]
    )[:4]
    ex.submit("load", job=job, cage=cage, path=tmp_path / "t.json")
    ex.run_pending()
    for c in job.in_status(Status.PLANNED):  # keep the reach check (IK) short
        if c not in near:
            ex.submit("mark_tied", crossing_id=c)
    ex.submit("localize")
    ex.run_pending()
    np.testing.assert_allclose(ex.job.T_world_cage, gt.T_world_cage)
    assert ex.reach == {"checked": 4, "total": 4, "done": True, "far": 0}
    assert not ex.out_of_reach
    ex.submit("start", region=near)
    ex.run_pending()
    assert ex.state is State.DONE, ex.message
    assert ex.job.report()["status"]["welded"] == 4
    assert all(len(k) == 4 for k in io.runs)  # above, weld, dwell, retract
    T = np.asarray(gt.T_world_cage)
    targets = np.array([T[:3, :3] @ cage.crossings[c].point + T[:3, 3] for c in near])
    for knots in io.runs:  # TCP at the welding knot: 2 r + standoff = 22 mm above
        tcp = arm.fk(knots[1].q)[:3, 3]
        assert np.min(np.linalg.norm(targets - tcp, axis=1)) == pytest.approx(
            0.022, abs=2e-3
        )
