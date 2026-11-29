"""Read a rebar cage from an IFC file (STEP, IFC4) without ifcopenshell.

Supported: ``IfcReinforcingBar`` products whose body is a tessellated mesh
(``IfcPolygonalFaceSet`` or ``IfcTriangulatedFaceSet``), in any number of
products, with ``IfcLocalPlacement`` chains and the project length unit. The
mesh is a set of disjoint straight tubes, one per bar leg or bend chord (the
same as the organizers' GLB), so the GLB importer does the rest:

1. every connected mesh component -> an axis segment (:func:`tube_axis`),
2. segments are chained into bars (:func:`chain_segments`),
3. crossings: an IFC file has no crossing points, so every place where two
   bars touch (centreline distance = sum of the radii within ``crossing_tol``,
   not parallel) is one; the point is the middle of the two closest
   centreline points,
4. :func:`build_model_cage` gives bars, crossings and the cage frame.

Crossing IDs follow the computed crossing order (sorted by z, x, y), so they
differ from a GLB import of the same cage; the labels (``grid_indices``) are
the same. Anything else (swept disk solids, mapped items, B-reps) raises a
clear error.

Units: the file's length unit (for example mm) is converted to m.
"""

from __future__ import annotations

import hashlib
import re
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import numpy as np
from numpy.typing import NDArray

from ctrl_weld.cage.importer import (
    AxisSegment,
    GlbModel,
    ModelCageConfig,
    cage_from_model,
    chain_segments,
    tube_axis,
)
from ctrl_weld.cage.model import Cage
from ctrl_weld.geometry import closest_points_segments

# --------------------------------------------------------------------------- #
# STEP parsing
# --------------------------------------------------------------------------- #
_ENTITY = re.compile(r"#(\d+)\s*=\s*([A-Z0-9_]+)\s*\((.*)\)\s*;\s*$", re.DOTALL)


@dataclass(frozen=True)
class Ref:
    id: int


def _parse_args(s: str) -> list[Any]:
    """STEP argument list -> nested Python lists (Ref, str, float, int, None)."""
    out: list[Any] = []
    stack = [out]
    i, n = 0, len(s)
    while i < n:
        c = s[i]
        if c in " \t\r\n,":
            i += 1
        elif c == "(":
            new: list[Any] = []
            stack[-1].append(new)
            stack.append(new)
            i += 1
        elif c == ")":
            stack.pop()
            i += 1
        elif c == "'":
            j = i + 1
            buf = []
            while j < n:
                if s[j] == "'":
                    if j + 1 < n and s[j + 1] == "'":
                        buf.append("'")
                        j += 2
                        continue
                    break
                buf.append(s[j])
                j += 1
            stack[-1].append("".join(buf))
            i = j + 1
        elif c == "#":
            j = i + 1
            while j < n and s[j].isdigit():
                j += 1
            stack[-1].append(Ref(int(s[i + 1 : j])))
            i = j
        elif c in "$*":
            stack[-1].append(None)
            i += 1
        elif c == ".":  # enumeration .NAME.
            j = s.index(".", i + 1)
            stack[-1].append(s[i : j + 1])
            i = j + 1
        elif c.isalpha():  # typed value, e.g. IFCLENGTHMEASURE(1.)
            j = i
            while j < n and (s[j].isalnum() or s[j] == "_"):
                j += 1
            stack[-1].append(("typed", s[i:j]))
            i = j
        else:
            j = i
            while j < n and s[j] not in ",)":
                j += 1
            tok = s[i:j].strip()
            try:
                stack[-1].append(int(tok))
            except ValueError:
                stack[-1].append(float(tok))
            i = j
    return out


def parse_step(text: str) -> dict[int, tuple[str, list[Any]]]:
    """``{id: (TYPE, args)}`` of the DATA section of a STEP file."""
    data = text.split("DATA;", 1)[-1].split("ENDSEC;", 1)[0]
    out: dict[int, tuple[str, list[Any]]] = {}
    for stmt in data.split(";\n"):
        m = _ENTITY.match(stmt.strip() + ";")
        if m:
            out[int(m.group(1))] = (m.group(2), _parse_args(m.group(3)))
    return out


# --------------------------------------------------------------------------- #
# IFC geometry
# --------------------------------------------------------------------------- #
_PREFIX = {"MILLI": 1e-3, "CENTI": 1e-2, "DECI": 1e-1, None: 1.0, "KILO": 1e3}


class IfcModel:
    def __init__(self, ents: dict[int, tuple[str, list[Any]]]) -> None:
        self.e = ents

    def get(self, ref: Ref, *types: str) -> list[Any]:
        t, a = self.e[ref.id]
        if types and t not in types:
            raise ValueError(f"#{ref.id} is {t}, expected {' or '.join(types)}")
        return a

    def of_type(self, t: str) -> list[int]:
        return [k for k, (tt, _) in self.e.items() if tt == t]

    def length_scale(self) -> float:
        for k in self.of_type("IFCSIUNIT"):
            a = self.e[k][1]
            if a[1] == ".LENGTHUNIT.":
                prefix = a[2].strip(".") if a[2] else None
                return _PREFIX[prefix]
        return 1.0

    def axis2(self, ref: Ref | None) -> NDArray[np.float64]:
        T = np.eye(4)
        if ref is None:
            return T
        loc, z, x = self.get(ref, "IFCAXIS2PLACEMENT3D")
        T[:3, 3] = self.get(loc, "IFCCARTESIANPOINT")[0]
        zv = np.array(self.get(z, "IFCDIRECTION")[0] if z else [0, 0, 1.0], float)
        xv = np.array(self.get(x, "IFCDIRECTION")[0] if x else [1.0, 0, 0], float)
        zv /= np.linalg.norm(zv)
        xv = xv - (xv @ zv) * zv
        xv /= np.linalg.norm(xv)
        T[:3, :3] = np.column_stack([xv, np.cross(zv, xv), zv])
        return T

    def placement(self, ref: Ref | None) -> NDArray[np.float64]:
        if ref is None:
            return np.eye(4)
        rel, axis = self.get(ref, "IFCLOCALPLACEMENT")[:2]
        return self.placement(rel) @ self.axis2(axis)

    def mesh(self, ref: Ref) -> tuple[NDArray[np.float64], NDArray[np.int64]]:
        t, a = self.e[ref.id]
        if t == "IFCPOLYGONALFACESET":
            pts = np.array(self.get(a[0], "IFCCARTESIANPOINTLIST3D")[0], float)
            faces = []
            for f in a[2]:
                idx = self.get(f, "IFCINDEXEDPOLYGONALFACE")[0]
                faces += [(idx[0], idx[k], idx[k + 1]) for k in range(1, len(idx) - 1)]
            return pts, np.array(faces, np.int64) - 1
        if t == "IFCTRIANGULATEDFACESET":
            pts = np.array(self.get(a[0], "IFCCARTESIANPOINTLIST3D")[0], float)
            return pts, np.array(a[3], np.int64) - 1
        raise ValueError(
            f"rebar body #{ref.id} is {t}: only tessellated meshes "
            "(IfcPolygonalFaceSet, IfcTriangulatedFaceSet) are supported"
        )


def read_ifc_segments(
    path: str | Path,
) -> tuple[list[AxisSegment], NDArray[np.float64] | None, dict[str, Any]]:
    """Axis segments of all ``IfcReinforcingBar`` bodies and the crossing points.

    Bodies: ``IfcSweptDiskSolid`` on an ``IfcPolyline`` centre line (one axis
    segment per polyline leg), or a tessellated tube mesh (one segment per
    connected component). Crossings: ``IfcAnnotation`` products with
    ``ObjectType`` ``CROSSING`` (as :func:`write_ifc` writes them), in file
    order; None if the file has none. All in m, IFC world frame.
    """
    text = Path(path).read_text(errors="replace")
    m = IfcModel(parse_step(text))
    scale = m.length_scale()
    bars = m.of_type("IFCREINFORCINGBAR")
    if not bars:
        raise ValueError(f"{path}: no IfcReinforcingBar")
    segments: list[AxisSegment] = []
    kinds: set[str] = set()
    for k in bars:
        a = m.e[k][1]
        T = m.placement(a[5])
        for rep in m.get(a[6], "IFCPRODUCTDEFINITIONSHAPE")[2]:
            for item in m.get(rep, "IFCSHAPEREPRESENTATION")[3]:
                kind = m.e[item.id][0]
                kinds.add(kind)
                if kind == "IFCSWEPTDISKSOLID":
                    segments += _swept_disk(m, item, T, scale)
                else:
                    segments += _mesh_tubes(m, item, T, scale)
    points = []
    for k in m.of_type("IFCANNOTATION"):
        a = m.e[k][1]
        if str(a[4]).upper() == "CROSSING":
            points.append(m.placement(a[5])[:3, 3] * scale)
    info = {
        "products": len(bars),
        "segments": len(segments),
        "bodies": sorted(kinds),
        "length_scale": scale,
        "crossings_in_file": len(points),
    }
    return segments, (np.array(points) if points else None), info


def _swept_disk(m: IfcModel, item: Ref, T: NDArray, scale: float) -> list[AxisSegment]:
    directrix, radius = m.get(item, "IFCSWEPTDISKSOLID")[:2]
    pts = [m.get(r, "IFCCARTESIANPOINT")[0] for r in m.get(directrix, "IFCPOLYLINE")[0]]
    P = (np.array(pts, float) @ T[:3, :3].T + T[:3, 3]) * scale
    r = float(radius) * scale
    return [AxisSegment(P[i], P[i + 1], r) for i in range(len(P) - 1)]


def _mesh_tubes(m: IfcModel, item: Ref, T: NDArray, scale: float) -> list[AxisSegment]:
    import trimesh

    pts, faces = m.mesh(item)
    P = (pts @ T[:3, :3].T + T[:3, 3]) * scale
    mesh = trimesh.Trimesh(P, faces, process=True)
    return [tube_axis(c.vertices) for c in mesh.split(only_watertight=False)]


def contact_points(
    chains: list[tuple[NDArray[np.float64], float]], tol: float, dedupe: float = 0.03
) -> NDArray[np.float64]:
    """Points where two bars touch (sorted by z, x, y) [m]."""
    segs = []
    for b, (P, r) in enumerate(chains):
        for i in range(len(P) - 1):
            segs.append((b, P[i], P[i + 1], r))
    lo = np.array([np.minimum(p0, p1) - r for _, p0, p1, r in segs])
    hi = np.array([np.maximum(p0, p1) + r for _, p0, p1, r in segs])
    # (bar pair, point, |gap error|); one contact per pair within `dedupe`
    # (a bend touches the other bar on two neighbouring chords).
    found: list[tuple[tuple[int, int], NDArray[np.float64], tuple]] = []
    for i, (bi, a0, a1, ra) in enumerate(segs):
        for j in range(i + 1, len(segs)):
            bj, b0, b1, rb = segs[j]
            if bi == bj or np.any(lo[j] > hi[i] + tol) or np.any(hi[j] < lo[i] - tol):
                continue
            da, db = a1 - a0, b1 - b0
            la, lb = np.linalg.norm(da), np.linalg.norm(db)
            if la < 1e-9 or lb < 1e-9 or abs(da @ db) / (la * lb) > 0.9:
                continue  # parallel: lap, not a crossing
            c = closest_points_segments(a0, a1, b0, b1)
            pa, pb = np.asarray(c.p), np.asarray(c.q)
            gap = abs(np.linalg.norm(pb - pa) - (ra + rb))
            if gap > tol:
                continue
            # Prefer contacts inside both segments over ones at a segment end
            # (a bend chord grazing the other bar), then the longer segments:
            # a stirrup's hook lies beside its first leg and touches the same
            # bar ~12 mm away; the crossing is the one on the leg.
            edge = min(c.s, 1 - c.s) < 1e-3 or min(c.t, 1 - c.t) < 1e-3
            err = (float(edge), -min(la, lb), gap)
            p = pa + (pb - pa) * ra / (ra + rb)
            pair = (min(bi, bj), max(bi, bj))
            for k, (pk, q, ek) in enumerate(found):
                if pk == pair and np.linalg.norm(p - q) <= dedupe:
                    if err < ek:
                        found[k] = (pair, p, err)
                    break
            else:
                found.append((pair, p, err))
    if not found:
        return np.zeros((0, 3))
    pts = np.array([q for _, q, _ in found])
    order = np.lexsort((pts[:, 1].round(4), pts[:, 0].round(4), -pts[:, 2].round(4)))
    return pts[order]


# --------------------------------------------------------------------------- #
# Writer
# --------------------------------------------------------------------------- #
_B64 = "0123456789ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz_$"


def ifc_guid(name: str) -> str:
    """Deterministic 22-character IFC GlobalId from a name (uuid5)."""
    import uuid

    n = uuid.uuid5(uuid.NAMESPACE_URL, "ctrl_weld/" + name).int
    out = []
    for _ in range(22):
        out.append(_B64[n % 64])
        n //= 64
    return "".join(reversed(out))


def _f(x: float) -> str:
    s = f"{x:.4f}".rstrip("0")
    return s + "0" if s.endswith(".") else s


def write_ifc(cage: Cage, path: str | Path, name: str = "cage") -> None:
    """IFC4 file of ``cage``: one ``IfcReinforcingBar`` per bar (swept disk on
    the centre line), one ``IfcAnnotation`` (``ObjectType`` ``CROSSING``) per
    crossing at its contact point, in crossing-id order. Cage frame, mm.
    """
    lines: list[str] = []

    def add(s: str) -> int:
        lines.append(s)
        return len(lines)

    def point(p: NDArray) -> int:
        return add("IFCCARTESIANPOINT((" + ",".join(_f(v * 1e3) for v in p) + "))")

    proj = add(
        f"IFCPROJECT('{ifc_guid(name + '/project')}',$,'{name}',$,$,$,$,(#CTX),#UA)"
    )
    u_len = add("IFCSIUNIT(*,.LENGTHUNIT.,.MILLI.,.METRE.)")
    u_ang = add("IFCSIUNIT(*,.PLANEANGLEUNIT.,$,.RADIAN.)")
    ua = add(f"IFCUNITASSIGNMENT((#{u_len},#{u_ang}))")
    o = point(np.zeros(3))
    wcs = add(f"IFCAXIS2PLACEMENT3D(#{o},$,$)")
    ctx = add(f"IFCGEOMETRICREPRESENTATIONCONTEXT($,'Model',3,1.E-05,#{wcs},$)")
    body = add(
        f"IFCGEOMETRICREPRESENTATIONSUBCONTEXT('Body','Model',*,*,*,*,#{ctx},$,.MODEL_VIEW.,$)"
    )
    lines[proj - 1] = (
        lines[proj - 1].replace("#CTX", f"#{ctx}").replace("#UA", f"#{ua}")
    )
    site = add(
        f"IFCSITE('{ifc_guid(name + '/site')}',$,'Site',$,$,$,$,$,.ELEMENT.,$,$,$,$,$)"
    )
    bldg = add(
        f"IFCBUILDING('{ifc_guid(name + '/building')}',$,'Building',$,$,$,$,$,.ELEMENT.,$,$,$)"
    )
    storey = add(
        f"IFCBUILDINGSTOREY('{ifc_guid(name + '/storey')}',$,'Cage',$,$,$,$,$,.ELEMENT.,$)"
    )
    add(f"IFCRELAGGREGATES('{ifc_guid(name + '/agg1')}',$,$,$,#{proj},(#{site}))")
    add(f"IFCRELAGGREGATES('{ifc_guid(name + '/agg2')}',$,$,$,#{site},(#{bldg}))")
    add(f"IFCRELAGGREGATES('{ifc_guid(name + '/agg3')}',$,$,$,#{bldg},(#{storey}))")
    origin = add(f"IFCLOCALPLACEMENT($,#{wcs})")
    products = []
    for b in cage.bars:
        pts = [point(p) for p in b.points]
        poly = add("IFCPOLYLINE((" + ",".join(f"#{k}" for k in pts) + "))")
        solid = add(f"IFCSWEPTDISKSOLID(#{poly},{_f(b.radius * 1e3)},$,$,$)")
        rep = add(
            f"IFCSHAPEREPRESENTATION(#{body},'Body','AdvancedSweptSolid',(#{solid}))"
        )
        shape = add(f"IFCPRODUCTDEFINITIONSHAPE($,$,(#{rep}))")
        products.append(
            add(
                f"IFCREINFORCINGBAR('{ifc_guid(f'{name}/bar/{b.id}')}',$,'Bar {b.id}',"
                f"'{b.role}',$,#{origin},#{shape},$,$,{_f(2 * b.radius * 1e3)},"
                f"$,{_f(b.length * 1e3)},.MAIN.,$)"
            )
        )
    for c in cage.crossings:
        loc = point(np.asarray(c.point))
        ax = add(f"IFCAXIS2PLACEMENT3D(#{loc},$,$)")
        pl = add(f"IFCLOCALPLACEMENT($,#{ax})")
        a, b = c.bar_ids
        products.append(
            add(
                f"IFCANNOTATION('{ifc_guid(f'{name}/crossing/{c.id}')}',$,"
                f"'Crossing {c.id}','bars {a} {b}','CROSSING',#{pl},$)"
            )
        )
    add(
        f"IFCRELCONTAINEDINSPATIALSTRUCTURE('{ifc_guid(name + '/contains')}',$,$,$,("
        + ",".join(f"#{k}" for k in products)
        + f"),#{storey})"
    )
    head = (
        "ISO-10303-21;\nHEADER;\n"
        "FILE_DESCRIPTION(('ViewDefinition [ReferenceView]'),'2;1');\n"
        f"FILE_NAME('{Path(path).name}','',(''),(''),'ctrl_weld','ctrl_weld','');\n"
        "FILE_SCHEMA(('IFC4'));\nENDSEC;\nDATA;\n"
    )
    body_txt = "".join(f"#{k + 1}={s};\n" for k, s in enumerate(lines))
    Path(path).write_text(head + body_txt + "ENDSEC;\nEND-ISO-10303-21;\n")


def cage_from_ifc(
    path: str | Path, config: str = "st1000", seed: int = 0
) -> tuple[Cage, dict[str, Any]]:
    """Cage from an IFC file; tolerances and crossing states from ``config``."""
    from ctrl_weld.config import load_config

    cfg = ModelCageConfig.from_dict(load_config("cage", config))
    segments, points, info = read_ifc_segments(path)
    if points is None:  # no crossing annotations: where the bars touch
        chains = chain_segments(segments, cfg.model.chain_tol)
        points = contact_points(chains, cfg.model.crossing_tol)
        info["crossing_source"] = "computed from bar contacts"
    else:
        info["crossing_source"] = "from the file"
    cage, report = cage_from_model(GlbModel(segments, points, None), cfg, seed)
    sha = hashlib.sha256(Path(path).read_bytes()).hexdigest()
    cage.meta.update({"source": str(path), "ifc_sha256": sha, "ifc": info})
    summary = {
        "file": Path(path).name,
        "sha256": sha,
        "bars": report.n_bars,
        "crossings": report.n_crossings,
        "diameters_mm": report.diameters_mm,
        "extent_m": report.bars_extent_m,
        **info,
    }
    return cage, summary


__all__ = [
    "IfcModel",
    "cage_from_ifc",
    "contact_points",
    "ifc_guid",
    "parse_step",
    "read_ifc_segments",
    "write_ifc",
]


def main(argv: list[str] | None = None) -> int:
    """``python -m ctrl_weld.cage.ifc export <cage config> <out.ifc>`` or
    ``... show <file.ifc>``."""
    import argparse

    from ctrl_weld.cage.generator import generate_from_config

    ap = argparse.ArgumentParser(description="IFC export / import of rebar cages")
    sub = ap.add_subparsers(dest="cmd", required=True)
    ex = sub.add_parser("export", help="write a cage config (e.g. st1000) as IFC")
    ex.add_argument("config")
    ex.add_argument("out")
    sh = sub.add_parser("show", help="import an IFC file and print a summary")
    sh.add_argument("path")
    a = ap.parse_args(argv)
    if a.cmd == "export":
        cage = generate_from_config(a.config, 0)
        write_ifc(cage, a.out, name=Path(a.out).stem)
        print(f"{a.out}: {len(cage.bars)} bars, {len(cage.crossings)} crossings")
    else:
        _, summary = cage_from_ifc(a.path)
        print(summary)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
