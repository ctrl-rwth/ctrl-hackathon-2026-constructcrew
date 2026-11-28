"""CLI: plan a job from a cage config, or print a job's report.

python -m ctrl_weld.job plan --cage st1000_ifc [--scenario A] [--faces top]
                             [--name NAME] [--out PATH] [--params default]
python -m ctrl_weld.job report data/jobs/<name>.json
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from ctrl_weld.config import REPO_ROOT
from ctrl_weld.job.job import Job, Status, default_path
from ctrl_weld.job.params import JobParams


def _shown(p: Path) -> str:
    try:
        return str(p.resolve().relative_to(REPO_ROOT))
    except ValueError:
        return str(p)


def _table(job: Job) -> str:
    rep = job.report()
    cols = [s.value for s in Status]
    lines = [f"{'face':<8}" + "".join(f"{c:>11}" for c in cols)]
    for label, counts in rep["faces"].items():
        lines.append(f"{label:<8}" + "".join(f"{counts[c]:>11}" for c in cols))
    lines.append(f"{'total':<8}" + "".join(f"{rep['status'][c]:>11}" for c in cols))
    return "\n".join(lines)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Worker workflow jobs.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("plan", help="plan a job from a cage config")
    p.add_argument(
        "--cage", required=True, help="cage config name or YAML (e.g. st1000_ifc)"
    )
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--params", default="default", help="job config name or YAML")
    p.add_argument("--scenario", default=None, help="split scenario (default: config)")
    p.add_argument(
        "--faces", default=None, help="comma-separated face labels, e.g. top"
    )
    p.add_argument("--name", default=None, help="job name (default: <cage>_<scenario>)")
    p.add_argument("--out", type=Path, default=None, help="job file path")
    r = sub.add_parser("report", help="print the report of a job file")
    r.add_argument("job", type=Path)
    args = ap.parse_args(argv)

    if args.cmd == "report":
        job = Job.load(args.job)
        print(_table(job))
        print(json.dumps(job.report(), indent=1))
        return 0

    from ctrl_weld.cage.generator import generate_from_config

    params = JobParams.load(args.params)
    cage = generate_from_config(args.cage, args.seed)
    scenario = args.scenario or params.scenario
    faces = (
        tuple(f for f in args.faces.split(",") if f) if args.faces is not None else None
    )
    name = args.name or f"{Path(args.cage).stem}_{scenario}"
    job = Job.plan(cage, params, name=name, scenario=scenario, faces=faces)
    out = job.save(args.out or default_path(name, params))
    rep = job.report()
    print(
        f"job {name}: scenario {scenario} {job.rule}, {rep['crossings']} crossings: "
        f"{rep['role']['tie_hand']} tie by hand, {rep['role']['robot_weld']} robot welds, "
        f"{rep['role']['untouched']} untouched -> {_shown(out)}"
    )
    print(_table(job))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
