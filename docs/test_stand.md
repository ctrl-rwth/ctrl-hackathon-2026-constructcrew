# Test stand and the real ST1000 cage

The lab cell is a GoFa CRB 15000-12/1.27 on a movable stand and nesseler's ST1000 cage lying on two wooden sawhorses. This page explains how the sim, RViz, MoveIt and the twin model that cell.

## Run it
```bash
# Once per checkout: copy the gitignored challenge data (organizers' model)
mkdir -p data/hackathon/challenges
cp -r <main checkout>/data/hackathon/challenges/weld-the-cage data/hackathon/challenges/

make cage CONFIG=st1000                          # import -> data/cages/st1000_s0.json (prints validation)
make sim CAGE=st1000 CELL=test_stand_short       # robot at the short side (as in the lab photo)
make sim CAGE=stl1000 CELL=test_stand_short SIM_ARGS="viewer:=true" # ABB + bundled STL in MuJoCo window
make sim CAGE=stl1000 CELL=test_stand_short SIM_ARGS="viewer:=true moveit:=true" # MoveIt Plan/Execute drives MuJoCo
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

The bundled `assets/cages/ST1000_bars_mm.stl` is supported as `CAGE=stl1000`
(or by passing its `.stl` path). It contains only disconnected bar tube segments and
has no crossing markers, so the importer scales millimetres to metres, chains
the segments into bars, then infers crossings from touching bar centrelines.
Tie/weld states and placement use the `st1000` YAML settings and the supplied
seed. The GLB remains the validated option because it includes explicit crossing
markers.

With `moveit:=true`, MoveIt reads the same joint states as the sim and sends its
`FollowJointTrajectory` execution goals to the MuJoCo controller. In RViz's
MotionPlanning panel, use **Plan** then **Execute**; the MuJoCo viewer mirrors
the resulting motion. MoveIt currently plans against the robot and stand model;
the cage STL is visible in MuJoCo but is not yet part of MoveIt's collision scene.
The physical robot uses the same generated MoveIt/controller configuration via
`make real REAL_ARGS="moveit:=true"`; that launch keeps wall time and applies the
real velocity and acceleration caps from the robot YAML. Follow the staged
checks in [real_robot.md](real_robot.md) before starting that launch.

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
| `stand` | `height` 0.83 m (floor → robot base mounting face); square `column` 0.24 × 0.24 m from the top of the H base up to the plywood `top_plate` (0.30 × 0.30 × 0.025, top at world z = 0); H-shaped `base`: two rails along x at y = ±0.35 (`rails.spacing` 0.70), from x = −0.40 to +0.40 (`rails.back` / `front`), one crossbar along y joining them under the column, profile 0.08 × 0.08, rail underside 0.11 m above the floor; optional diagonal `brace`s from the column faces (±y) onto the crossbar (run 0.15, rise 0.25, 0.04 section); a caster Ø0.075 under each rail end | height and column measured; the rest estimated from the photo |
| `cage_support` | `xyz` [m] + `yaw` [rad] of the support frame, which is also the cage frame; `sawhorse`: positions along the cage x, beam 1.00 × 0.09 × 0.07, legs 0.07 × 0.045, splay 0.17 / 0.06 m | estimated; the legs reach down to the floor automatically |

Presets:

| Preset | `cage_support.xyz` | `yaw` | Meaning |
|---|---|---|---|
| `test_stand_short` | [1.17, 0.30, −0.38] | 0 | Near cage end about 0.30 m in front of the column axis. The robot is about 0.27 m in from the −y long edge. Sawhorses are 0.45 m tall, so the cage top is at z = −0.04, just below the robot base. |
| `test_stand_long` | [0.87, 0.00, −0.38] | 1.5708 | Cage turned 90°. The near long side is about 0.30 m in front of the column axis, and the robot is centred on that side. |

To move the cage, edit `cage_support.xyz` / `yaw`, or copy a preset under a new name. Cage and sawhorses move together. With a `cage_support` section, **any** cage loaded by the sim (`beam`, `mat`, `st1000`, a JSON file) is put on the sawhorses (`ctrl_weld.cell.place_cage`), and `/sim/gt/cage` and the `world -> cage` TF carry that pose.

## Where the geometry appears
Frames: `world` stays on the robot base mounting face (top of the stand) under the robot base, so robot, calibration, MoveIt and real-robot poses do not depend on the stand. The static URDF link `stand` has its origin on the floor directly below (`world-stand` joint at (0, 0, −`stand.height`)); the stand and sawhorse primitives are expressed in it. There is no floor geometry in the URDF: the floor is the `stand` origin, and the sawhorse legs reach down to it.

- **URDF / RViz / Rerun twin:** `build_cell_urdf()` adds the stand (column, top plate, H base, braces, casters) and the sawhorses as visual and collision primitives on the static link `stand` (`add_cell_parts`). The twin draws them from `robot_description` and draws the cage from `/sim/gt/cage`.
- **MoveIt:** the sawhorses and the stand are collision geometry of the robot model, so the planning scene sees them with no extra node. `stand` is only disabled against `base_link` and `link_1` in the SRDF (`make moveit-config`). **The cage bars are not in the URDF.** They must be added to the planning scene as collision objects at run time, from `/sim/gt/cage` in the sim or from perception on the real cage. That is planner work (P6). A static cage in the URDF would block every weld approach, and it would duplicate the MuJoCo cage geoms.
- **MuJoCo:** the URDF import brings the same primitives in as `stand` geoms, keeping their URDF colours. The robot collides with them; they are static, like the cage. The sim also draws a visual-only floor plane (no collision) at the stand origin for rendering.

The dimensions are estimates from one photo. Measure the stand, the sawhorses and the cage position on site, then update the YAML.
