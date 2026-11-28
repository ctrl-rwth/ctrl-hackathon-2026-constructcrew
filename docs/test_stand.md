# Test stand and the real ST1000 cage

The lab cell is a GoFa CRB 15000-12/1.27 on a movable stand and nesseler's ST1000 cage lying on two wooden sawhorses. This page explains how the sim, RViz, MoveIt and the twin model that cell.

## Run it
```bash
# Once per checkout: copy the gitignored challenge data (organizers' model)
mkdir -p data/hackathon/challenges
cp -r <main checkout>/data/hackathon/challenges/weld-the-cage data/hackathon/challenges/

make cage CONFIG=st1000                          # import -> data/cages/st1000_s0.json (prints validation)
make sim CAGE=st1000 CELL=test_stand_short       # robot at the short side (as in the lab photo)
make sim CAGE=st1000 CELL=test_stand_long SIM_ARGS="rviz:=true twin:=true"   # robot at the long side
make sim-smoke CAGE=st1000 CELL=test_stand_short # headless check
make urdf CELL=test_stand_long                   # cell URDF -> data/urdf/cell.urdf
```
`CELL` selects `configs/cell/<name>.yaml`. The default is `default`: the same stand, but no sawhorses, so a cage stays at its own `placement`. `st1000` is a cage config like `beam` / `mat` (it goes through `generate_from_config`), so tools that take a generator config name accept it too (not separately tested for `make eval` / `make viz-demo`).

## The real cage (`configs/cage/st1000.yaml`, `ctrl_weld.cage.importer`)
The importer reads `cage-model/ST1000.glb`. It does not need PXML or Rhino:

1. The `rebar` mesh is 308 disjoint 12-gon tubes, one per straight leg and one per bend chord. Each tube becomes an axis segment: the end-cap centroids give the ends, and the mean distance of the vertices from the axis gives the radius.
2. Segments whose ends meet (within 1.5 mm) are chained into one polyline per bar.
3. Each sphere in the `crossings` node is assigned to its two nearest bars. The crossing frame follows the generator convention: `bar_ids = (inner, outer)`, `normal` points outward, and `point` is the touching point of the two bar surfaces.

The importer checks the result against the `expect:` block and fails if a value does not match.

| Check | Result |
|---|---|
| bars | 28 (11 longitudinal loops + 17 transverse loops), all Ø12 |
| crossings | 374 (187 top layer with normal +z, 187 bottom with normal −z); bar pair gap ≤ 0.035 mm; model point to contact point ≤ 0.024 mm |
| concrete outline | 1.804 × 1.204 × 0.404 m (1.80 × 1.20 × 0.40 plus line width) |
| bar extent | 1.74 × 1.14 × 0.34 m (30 mm cover on each side) |
| bar lengths | 11 × 4.312 m and 17 × 3.069 m along the centreline. The README's 4.47 m / 3.22 m are cut lengths, the sum of the outer leg dimensions in PXML (4472 / 3222 mm). |

Cage frame: x runs along the 1.80 m side, and the origin is the footprint centre at the underside of the bottom bars, which is the support plane. Crossing states are unknown on the real cage, so they are seeded like the generator (`states`, `ties`). The default is 10 % tied, `corners` pattern. Each tie wire costs about 80 MuJoCo capsules, and render time grows with the geom count. At 30 % tied, the sim camera drops to about 6 Hz wall time; at 10 % it runs at about 12 Hz. For an all-open cage, set both fractions to 0.

## Cell layout (`configs/cell/*.yaml`, `ctrl_weld.cell`)
| Section | What | Notes |
|---|---|---|
| `table` | stand column 0.24 × 0.24 × 0.83 m; top at world z = 0, floor at z = −0.83 | unchanged; URDF link `table` |
| `floor` | 4 × 4 m slab | URDF only; MuJoCo also draws its own plane |
| `stand` | plywood top plate 0.30 × 0.30 × 0.025; blue base feet with an 80 × 80 profile (+x 0.60, −x 0.35, ±y 0.55 m from the axis) 0.13 m above the floor; diagonal braces; casters Ø0.10 | estimated from the photo |
| `cage_support` | `xyz` [m] + `yaw` [rad] of the support frame, which is also the cage frame; `sawhorse`: positions along the cage x, beam 1.00 × 0.09 × 0.07, legs 0.07 × 0.045, splay 0.17 / 0.06 m | estimated; the legs reach down to the floor automatically |

Presets:

| Preset | `cage_support.xyz` | `yaw` | Meaning |
|---|---|---|---|
| `test_stand_short` | [1.17, 0.30, −0.38] | 0 | Near cage end about 0.30 m in front of the column axis. The robot is about 0.27 m in from the −y long edge. Sawhorses are 0.45 m tall, so the cage top is at z = −0.04, just below the robot base. |
| `test_stand_long` | [0.87, 0.00, −0.38] | 1.5708 | Cage turned 90°. The near long side is about 0.30 m in front of the column axis, and the robot is centred on that side. |

To move the cage, edit `cage_support.xyz` / `yaw`, or copy a preset under a new name. Cage and sawhorses move together. With a `cage_support` section, **any** cage loaded by the sim (`beam`, `mat`, `st1000`, a JSON file) is put on the sawhorses (`ctrl_weld.cell.place_cage`), and `/sim/gt/cage` and the `world -> cage` TF carry that pose.

## Where the geometry appears
- **URDF / RViz / Rerun twin:** `build_cell_urdf()` adds the floor, stand details and sawhorses as visual and collision primitives on the static link `table` (`add_cell_parts`). The twin draws them from `robot_description` and draws the cage from `/sim/gt/cage`.
- **MoveIt:** the sawhorses, stand and floor are collision geometry of the robot model, so the planning scene sees them with no extra node. They are on the existing link `table`, so the generated SRDF stays valid: `table` is only disabled against `base_link` and `link_1`. **The cage bars are not in the URDF.** They must be added to the planning scene as collision objects at run time, from `/sim/gt/cage` in the sim or from perception on the real cage. That is planner work (P6). A static cage in the URDF would block every weld approach, and it would duplicate the MuJoCo cage geoms.
- **MuJoCo:** the URDF import brings the same primitives in as `table` geoms, keeping their URDF colours. The robot collides with them; they are static, like the cage.

The dimensions are estimates from one photo. Measure the stand, the sawhorses and the cage position on site, then update the YAML.
