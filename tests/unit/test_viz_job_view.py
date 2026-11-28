"""Job plan view in Rerun (written to an .rrd, no viewer)."""

import rerun as rr
from ctrl_weld.cage.generator import generate_from_config
from ctrl_weld.job import Job, JobParams, Status
from ctrl_weld.viz import scene, session
from ctrl_weld.viz.job_view import log_job, main


def _paths(rrd) -> set[str]:
    rec = rr.dataframe.load_recording(str(rrd))
    return {c.entity_path for c in rec.schema().component_columns()}


def test_log_job_groups_crossings_by_status(tmp_path) -> None:
    cage = generate_from_config("st1000_stl", 0)
    job = Job.plan(cage, JobParams.load("default"), name="t", faces=("top",), t=0.0)
    job.mark_welded(job.in_status(Status.PLANNED)[0], t=1.0)
    rrd = tmp_path / "job.rrd"
    rec = session.start("t", f"save:{rrd}", make_default=False)
    counts = log_job(cage, job, recording=rec)
    session.finish(rec, f"save:{rrd}")
    assert counts == {
        "planned": 67,
        "welded": 1,
        "tie_hand": 52,
        "tied": 0,
        "untouched": 254,
    }
    paths = _paths(rrd)
    for status in ("planned", "welded", "tie_hand", "untouched"):
        assert f"/{scene.JOB}/{status}" in paths
    assert f"/{scene.JOB}/planned/normals" in paths
    assert f"/{scene.CAGE}/bars" in paths


def test_cli_from_job_file(tmp_path) -> None:
    cage = generate_from_config("st1000_stl", 0)
    job = Job.plan(cage, JobParams.load("default"), name="t", t=0.0)
    path = job.save(tmp_path / "t.json")
    rrd = tmp_path / "v.rrd"
    assert main(["--job", str(path), "--mode", f"save:{rrd}"]) == 0
    assert rrd.stat().st_size > 0
