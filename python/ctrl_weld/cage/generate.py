"""CLI: generate a seeded cage and write its ground-truth JSON.

    python -m ctrl_weld.cage.generate --config beam --seed 0 [--out PATH] [--stl PATH]

``--config`` is a name in ``configs/cage/`` or a path to a YAML file
(``type: model`` configs such as ``st1000`` import a real cage model). The
default output is ``data/cages/<config>_s<seed>.json`` in the repo.
"""

from __future__ import annotations

import argparse
from pathlib import Path

from ctrl_weld.cage.generator import generate_from_config
from ctrl_weld.cage.model import Cage, CrossingState
from ctrl_weld.config import REPO_ROOT


def summary(cage: Cage) -> str:
    """One-line description: bars, crossings by state, ties and beads."""
    by_state = ", ".join(
        f"{len(cage.crossings_in(s))} {s.value}" for s in CrossingState
    )
    return (
        f"{cage.meta.get('type', '?')} seed={cage.meta.get('seed', '?')}: "
        f"{len(cage.bars)} bars, {len(cage.crossings)} crossings ({by_state}), "
        f"{len(cage.tie_wires)} tie wires, {len(cage.weld_beads)} weld beads"
    )


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--config", default="beam", help="cage config name or YAML path")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--out", type=Path, default=None, help="output JSON path")
    ap.add_argument("--stl", type=Path, default=None, help="also export a debug mesh")
    args = ap.parse_args(argv)

    cage = generate_from_config(args.config, args.seed)
    out = (
        args.out
        or REPO_ROOT / "data" / "cages" / f"{Path(args.config).stem}_s{args.seed}.json"
    )
    out.parent.mkdir(parents=True, exist_ok=True)
    cage.save(out)
    if args.stl is not None:
        from ctrl_weld.cage.mesh import cage_mesh

        args.stl.parent.mkdir(parents=True, exist_ok=True)
        cage_mesh(cage).export(args.stl)
    try:
        shown = out.resolve().relative_to(REPO_ROOT)
    except ValueError:
        shown = out
    print(f"{summary(cage)} -> {shown}")
    report = cage.meta.get("import")
    if report:  # imported model: validation numbers
        print(
            f"  import: {report['n_segments']} model segments -> {report['n_bars']} bars "
            f"(diameters mm: {report['diameters_mm']}), {report['n_crossings']} "
            f"crossings; bars extent {report['bars_extent_m']} m, outline "
            f"{report['outline_extent_m']} m; max crossing gap "
            f"{report['max_crossing_gap_m'] * 1e3:.3f} mm, max offset to model "
            f"point {report['max_point_offset_m'] * 1e3:.3f} mm"
        )
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
