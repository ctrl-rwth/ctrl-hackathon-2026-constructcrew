# ADR-009: IFC rebar input (ifcopenshell) and inferred crossings

## Status
Accepted — 2026-11-28

## Context
The worker workflow (`docs/worker_workflow.md`, Phase 8) starts from an IFC file of the cage. nesseler does not supply IFC, so we write our own (ST1000 and later an L-shaped cage). A first `ST1000_bars_mm.ifc` on the `ifc_upload` branch wraps the whole bar mesh in one `IfcReinforcingBar` with an `IfcPolygonalFaceSet` (and a 16 mm nominal diameter for Ø12 bars). That has no centre lines, so it cannot be read as rebar.

IFC also has no crossing entity. The GLB importer took crossings from the organizers' marker spheres, so an IFC (or a bar-only STL) needs the crossings computed from the bars.

## Decision
- **Library:** `ifcopenshell==0.9.0.post1` in the venv (cp312 wheel; it imports with numpy 1.26.4, ADR-002). Only the entity API, `util.unit` and `util.placement` are used, not the geometry kernel.
- **Supported representation** (`ctrl_weld.cage.ifc.read_ifc`): every `IfcReinforcingBar` with a `Body` `IfcSweptDiskSolid` (directly or via `IfcMappedItem`), or an `Axis` curve plus `NominalDiameter`. Directrix: `IfcPolyline`, `IfcIndexedPolyCurve` (line + arc segments), `IfcCompositeCurve`, `IfcTrimmedCurve` of `IfcLine`/`IfcCircle`. Placements and the project length unit are applied. Anything else, for example a mesh-only bar, is an `IfcFormatError` naming the bar.
- **Writer** (`write_ifc`): IFC4 in mm, one `IfcReinforcingBar` per `Bar` with an `IfcSweptDiskSolid` on an `IfcIndexedPolyCurve` and an `Axis` representation. GlobalIds and the header time stamp are derived from the content, so the same bars give the same file.
- **Crossings from bars** (`ctrl_weld.cage.contacts_from_bars`): two centrelines within `r_a + r_b + crossing_tol` at an angle of at least `min_crossing_angle_deg` (30°). Hits of one bar pair are clustered in space (4 · (r_a + r_b)), which gives one crossing per layer for a C-shaped bar and merges the double contact at a stirrup's hook lap. The result goes through the same crossing-frame code as the GLB spheres.
- **ST1000 sources:** the bar-only STL (`assets/cages/ST1000_bars_mm.stl`, the same file as on the `sim` branch) is imported with inferred crossings (`configs/cage/st1000_stl.yaml`) and exported to `assets/cages/ST1000.ifc` (`make ifc`). `configs/cage/st1000_ifc.yaml` reads it back. The GLB config `st1000.yaml` stays as it is.
- Every import stores `meta.source_sha256`, so a job file can refuse a changed model.

## Consequences
- STL, IFC and GLB imports all check the same `expect:` block: 28 bars Ø12, 374 crossings (187 per layer), bar lengths 4.312 m × 11 and 3.069 m × 17. With the STL the inferred crossings are on the 100 mm grid, max gap 0.035 mm.
- New image dependency: rebuild with `make setup`. The doctor import check includes `ifcopenshell`.
- The `ifc_upload` mesh file is not used as input. It is a known-bad example: the reader must reject it.
- The `sim` branch's `read_stl` keeps only one crossing per bar pair, which drops half of ST1000's crossings (a C bar crosses each transverse bar in both layers). When the branches merge, `CAGE=stl1000` should use `configs/cage/st1000_stl.yaml`.
