"""Show a worker workflow job in the Rerun twin: the cage, coloured by plan.

    python -m ctrl_weld.viz.job_view --job data/jobs/st1000_demo.json --mode web
    python -m ctrl_weld.viz.job_view --cage st1000_ifc --scenario A --mode web

Crossings are logged per job status under ``world/cage/job/<status>`` (so
each group can be toggled in the viewer), coloured with
:data:`ctrl_weld.viz.scene.JOB_STATUS_COLORS`: red = robot welds, orange =
workers tie, grey = untouched, green = welded, yellow = tied. Robot-weld
crossings also get their normal arrow (the side the torch comes from). Labels
are ``c<id> <face> (i, j)``; skipped crossings add their reason.

The cage is placed with its config placement (world = robot base frame), as
in ``make sim`` and the twin. With ``--job`` the model is re-imported from the
job's cage config and checked against the job (same file, same crossings).
"""

from __future__ import annotations

import argparse
from collections.abc import Sequence

import numpy as np
import rerun as rr

from ctrl_weld.cage.generator import generate_from_config
from ctrl_weld.cage.model import Cage
from ctrl_weld.job import Job, JobParams, Status
from ctrl_weld.viz import scene, session


def log_job(cage: Cage, job: Job, recording: rr.RecordingStream | None = None) -> dict:
    """Log bars and the job's crossings by status. Returns counts by status."""
    scene.log_world(recording=recording)
    scene.log_cage(cage, show_states=False, recording=recording)
    # log_cage draws all crossings in one colour; the job layer replaces them.
    for sub in ("crossings", "crossing_normals"):
        rr.log(f"{scene.CAGE}/{sub}", rr.Clear(recursive=False), recording=recording)
    by_id = {c.id: c for c in cage.crossings}
    counts = {}
    for status in Status:
        ids = job.in_status(status)
        counts[status.value] = len(ids)
        path = f"{scene.JOB}/{status.value}"
        if not ids:
            rr.log(path, rr.Clear(recursive=True), recording=recording)
            continue
        pts = np.array([by_id[i].point for i in ids], dtype=np.float32)
        labels = []
        for i in ids:
            cj = job.crossings[i]
            g = cj.grid
            text = f"c{i} {g.label} ({g.i},{g.j})"
            if cj.reason is not None and cj.reason.value != "plan":
                text += f" {cj.reason.value}"
            labels.append(text)
        color = scene.JOB_STATUS_COLORS[status.value]
        rr.log(
            path,
            rr.Points3D(
                pts,
                radii=scene.CROSSING_RADIUS,
                colors=color,
                labels=labels,
                show_labels=False,
            ),
            recording=recording,
        )
        if status in (Status.PLANNED, Status.WELDED):
            normals = np.array([by_id[i].normal for i in ids], dtype=np.float32)
            rr.log(
                f"{path}/normals",
                rr.Arrows3D(
                    origins=pts,
                    vectors=normals * scene.NORMAL_LENGTH,
                    colors=color,
                    radii=0.002,
                ),
                recording=recording,
            )
    rep = job.report()
    summary = (
        f"## Job {job.name}\n\nScenario **{job.scenario}**: tie {job.rule['tie']}, "
        f"weld {job.rule['weld']}\n\n"
        + "\n".join(f"- {k}: {v}" for k, v in rep["status"].items())
    )
    rr.log(
        "job_summary",
        rr.TextDocument(summary, media_type=rr.MediaType.MARKDOWN),
        static=True,
        recording=recording,
    )
    return counts


def _load(args: argparse.Namespace) -> tuple[Cage, Job]:
    if args.job:
        job = Job.load(args.job)
        config = job.source.get("config")
        if not config:
            raise SystemExit(f"{args.job}: job has no cage config to re-import")
        cage = generate_from_config(config, int(job.source.get("seed") or 0))
        job.check_cage(cage)
        return cage, job
    cage = generate_from_config(args.cage, args.seed)
    faces = tuple(f for f in args.faces.split(",") if f) if args.faces else None
    params = JobParams.load(args.params)
    name = f"{args.cage}_{args.scenario or params.scenario}"
    return cage, Job.plan(cage, params, name=name, scenario=args.scenario, faces=faces)


def main(argv: Sequence[str] | None = None) -> int:
    ap = argparse.ArgumentParser(
        description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter
    )
    ap.add_argument("--job", default=None, help="job file (data/jobs/<name>.json)")
    ap.add_argument("--cage", default="st1000_ifc", help="without --job: cage config")
    ap.add_argument("--scenario", default=None, help="without --job: split scenario")
    ap.add_argument("--faces", default=None, help="without --job: e.g. top")
    ap.add_argument("--params", default="default", help="without --job: job config")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument(
        "--mode", default="web", help="web | spawn | save:<f.rrd> | connect"
    )
    ap.add_argument("--web-port", type=int, default=session.DEFAULT_WEB_PORT)
    ap.add_argument("--ws-port", type=int, default=session.DEFAULT_WS_PORT)
    args = ap.parse_args(argv)

    cage, job = _load(args)
    rec = session.start(
        "ctrl_weld_job", args.mode, web_port=args.web_port, ws_port=args.ws_port
    )
    counts = log_job(cage, job, recording=rec)
    print(
        f"[ctrl_weld.viz] job {job.name}: "
        + ", ".join(f"{k} {v}" for k, v in counts.items())
    )
    session.finish(rec, args.mode)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
