# Cage localization on the real robot: one session

How the localization works and the operator procedure for the demo: [`localization.md`](localization.md).

Robot time is shared, so this runbook does milestones M0, M3 and M5 of [`cage_localization_plan.md`](cage_localization_plan.md) in one visit of about 60–90 minutes. Everything before step 3 runs without the robot. Units: mm and degrees in the text, m in the commands.

What happens: the robot scans the cage from above (about 11 stops). The program finds the cage pose and measures the crossings of the weld checkerboard (top layer). Then the torch tip hovers 10 mm above the top bar at a few crossings, top-down, so you can measure the miss. Nothing touches the cage.

## 0. Before you go to the cell (laptop only)
```
make build && make test
make egm-safety-test        # must pass on this image (ADR-008)
make loc-smoke              # sim: survey + pose + hover, PASS expected
```
Take a tape measure, a steel ruler, a feeler gauge or 10 mm block, and a straightedge (or tape marks on the floor) for the move test.

## 1. Tell the program where the cage is (5 min, no robot motion)
The program needs a rough prior: within ±200 mm and ±20° in the plane, and the **cage top height within ±50 mm**.

1. Choose the preset that matches the setup: `test_stand_short` (robot at the short side of the cage) or `test_stand_long`.
2. Measure from the robot base centre (the column axis), with the robot's x axis pointing into the work area:
   - the distance to the centre of the cage footprint along x and y;
   - the cage yaw (0 = cage long side along the robot x axis);
   - the **height of the cage top above the robot base mounting face** (stand top). For ST1000 the top bars are 340 mm above the underside, so `cage_support.xyz[2]` = top height − 0.34.
3. Edit `cage_support.xyz` and `yaw` in `configs/cell/<preset>.yaml`. Keep the sawhorse sizes as they are unless they are clearly wrong.

## 2. Start the real stack (robot connected, nothing moves yet)
Follow [`real_robot.md`](real_robot.md) §3 to start `CtrlWeldEGM` on the controller. Then on the laptop:
```
make real REAL_ARGS="cell:=test_stand_short"
```
Check in RViz that the robot pose matches the real robot and that the sawhorses are in the right place.

## 3. Survey only, from higher up (M0 + M3; about 2 min of motion)
The first survey keeps the torch well above the cage: camera 420 mm above the prior top, collision box 60 mm above it. In a second terminal:
```
make loc-node CELL=test_stand_short LOC_NODE_ARGS="-p visit:=false -p survey_standoff:=0.42 -p envelope_clearance:=0.06 -p save_dir:=/ws/data/scans/session1"
```
In a third terminal, **with a hand on the e-stop**:
```
make localize
```
The robot visits about 11 survey poses (oblique corner views first, then a raster), stops at each, and returns to the start pose. The response is a JSON report. Look for:
- `"global": {"status": "OK", ...}`. With AMBIGUOUS the program stops and does nothing; fix the prior (step 1) or check that a cage corner is in view.
- `counts`: how many of the planned crossings are OK / REVIEW / SKIP. Crossings out of reach are SKIP "not seen".

Each run is saved to `data/scans/session1/run_<time>/`. Offline, `make loc-replay SESSION=data/scans/session1/run_<time>` re-runs it.

**Repeatability:** run `make localize` two more times without touching anything. The cage pose should agree to within 0.5 mm.

**Move test:** slide the cage about 50 mm along the straightedge (and/or turn it a few degrees), then run `make localize` again. The pose change in the report should match what you moved to within 2 mm.

## 4. Hover (M5; about 5 min of motion)
Stop the node (Ctrl-C) and restart it with visits on, still from higher up, at first only 3 crossings:
```
make loc-node CELL=test_stand_short LOC_NODE_ARGS="-p max_visits:=3 -p survey_standoff:=0.42 -p envelope_clearance:=0.06 -p save_dir:=/ws/data/scans/session1"
make localize
```
Per crossing the robot travels 120 mm above it, goes straight down to 10 mm above the top bar, waits 1 s (`dwell`) and goes back up. During the wait, measure:
- **height:** the gap between the wire tip and the top of the upper bar (10 mm expected);
- **in-plane miss:** with the ruler, how far the wire tip is from the centre of the crossing, along both bars.

If all three are within 3 mm, run again with `-p max_visits:=10`, and with the normal survey height (drop `survey_standoff` and `envelope_clearance`).

## 4a. Click-assisted scan (when the scan says AMBIGUOUS)

The cage is a regular grid, so the scan alone can mix it up with the same grid shifted by one bar (10 cm). One click fixes that.

1. Start the localize node with `-p assist:=true` (in `LOC_NODE_ARGS`).
2. Run `make localize`. After the 3 scan views the node waits up to 60 s and logs `assist: click corner crossing <label>`.
3. In RViz (it starts with `make real`), the scan cloud shows in cyan, and a magenta ball marks where the preset expects that crossing. It is the corner crossing of the top layer nearest the robot.
4. Pick the **Publish Point** tool in the RViz toolbar and click that corner crossing **in the cyan cloud** (not on the ball). Within 3-4 cm is enough.
5. The fit then searches only within 4 cm of your click and sets the exact pose from all points. `make loc-go` (or waiting 60 s) skips the click and runs the normal search.

The click decides which crossing is which: a click on the wrong crossing gives a pose one bar off. Offline: `make loc-replay SESSION=... LOC_ARGS="--click x,y"`.

## 5. Optional, if there is time
- Depth on rebar: `make camera-snap` with the camera 300, 350 and 450 mm above the cage (jog on the pendant), for the noise model.
- Closure test ([`cage_localization_plan.md`](cage_localization_plan.md) §5): jog the wire tip onto 4 checkerboard corners and compare with the camera.

## 6. After the session
Copy `data/scans/session1/` off the laptop and write the numbers into `data/runs/RUNS.md`: global status, repeatability, move delta, hover height and in-plane miss per crossing, and the survey and visit times from `timings_s` in the report.

## Safety
- Someone stands at the e-stop for every `make localize`. Stay outside the robot's reach while it moves.
- Speeds are the robot YAML scaling and the RAPID speed cap; nothing here raises them (AGENTS.md rule 4).
- MoveIt keeps the robot clear of the stand, the sawhorses, the cage envelope during the survey and the measured bars during the hover. That only works if the prior is right: if RViz shows the sawhorses in the wrong place, stop and fix the cell config first.
