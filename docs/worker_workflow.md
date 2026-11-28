# Worker workflow and demo plan

Status: plan (agreed 2026-11-28). Done: steps 3.1 (IFC reader/writer, `assets/cages/ST1000.ifc`, ADR-009) and 3.2 (tie/weld planner and job file, `ctrl_weld.job`, `make job`) of §8; the rest is not implemented yet. Phase 8 in [`PLAN.md`](../PLAN.md). Background: [`challenge.md`](challenge.md) (the industrial problem, ST1000 counts) and [`cage_localization_plan.md`](cage_localization_plan.md) (how the robot finds the cage). Units: mm and s in prose, m and s in code and config.

## 1. The idea in one paragraph
Workers load the cage's IFC file in a web UI. The program splits the crossings: workers tie the ones that hold the shape, the robot welds the others. After the workers tie, they roll the robot in front of the cage. The robot finds the cage, goes to each crossing it has to weld, finds the real crossing near where the model says it is, and welds it (in the demo: moves to the welding pose, waits, retracts). Crossings it cannot weld are shown in the UI with a reason, and the workers tie them by hand. The UI shows the robot, the camera and the progress the whole time.

## 2. Workflow
1. **Load the job.** The worker opens the UI (browser on a computer or a tablet) and loads an IFC file. The program reads the rebar and computes all crossings (`Cage` model, `ctrl_weld.cage.model`).
2. **Plan the split** (tie/weld planner, config):
   - Workers tie **all edge crossings**.
   - The robot welds the **inner checkerboard** (every other inner crossing, *i* + *j* even, so it lines up with the corners).
   - The other inner crossings stay untouched.
   - For ST1000: 104 tied by hand, 136 welded, both layers (scenario A in `challenge.md`). The split rule is a config value, so scenarios B–D can be selected later.
   - The UI shows the plan in its 3D view: crossings coloured by "tie by hand", "robot welds", "untouched". There is no printed sheet for now.
3. **Workers tie** the edge crossings.
4. **Place the robot.** The workers roll the robot stand in front of the cage and press **Localize**. The robot scans and estimates the cage pose (global pose step of the localization plan).
5. **Weld.** For each planned crossing that is reachable from here:
   - **Look:** the robot stops 15–25 cm from the crossing (where the D405 is most accurate) and finds the real crossing within a search radius of the model position (config, default 50 mm). The model is only a starting guess: the bars are placed by hand and are seldom within 3 mm of the model.
   - **Approach:** the torch moves to the welding pose at the measured crossing: tilted 30–45° from the cage normal, in the plane that bisects the two bars (the cone sampler picks a reachable, collision-free tilt). Not top-down.
   - **Dwell** (config, default 1 s), then **retract**. The crossing is marked *welded*.
6. **Report what the robot cannot weld.** A planned crossing becomes *tie by hand* with one of these reasons:
   - **not found:** no crossing within the search radius;
   - **gap:** the gap between the bars is larger than `gap_limit` (config);
   - **unreachable:** no reachable, collision-free welding pose;
   - **already tied:** there is wire on it (switched off in demo mode, see §5).
7. **Workers tie the rest.** The worker ties each *tie by hand* crossing and taps it as tied in the UI. The robot does not check the workers' ties.
8. **Bottom layer.** Only the top layer is reachable. The cage is turned over and the process repeats from step 4 for the other layer.

## 3. The cage pose is a living estimate
There are no fixed "stations". The robot can be moved on purpose or bumped by accident; one mechanism covers both.
- Every crossing found in step 5 corrects the cage pose estimate.
- If the found crossings show a consistent shift (threshold in config, about 10 mm), the robot pauses and localizes again by itself.
- Reachability is always computed against the current pose. When nothing reachable is left, the UI says "move the robot to cover the remaining N crossings" and highlights them. The worker moves the robot anywhere and presses **Localize**.
- Progress is kept across moves and restarts (§4).

## 4. Job file
One JSON file per job under `data/jobs/` (gitignored): the IFC path and hash, the tie/weld plan, and the state of each crossing (planned, welded, tie by hand + reason, tied by worker), with timestamps. A crash or a robot move resumes where it stopped. The report (counts, reasons, time per crossing) is computed from it.

## 5. UI
Detailed plan (architecture, screens, API, ROS interfaces, milestones UI0–UI5): [`web_ui.md`](web_ui.md).

- **Web app** served from the container, usable in a browser on a computer and on a tablet (layout adapts to the screen). Small server (FastAPI) and plain HTML; the Rerun web viewer is embedded for the 3D twin.
- **Shows:** robot state (connection, mode, joints, current action), the live D405 feed, the 3D cage with crossings coloured by state, and progress (counts and a list of crossings with their state and reason).
- **Buttons:** load IFC, localize, start / pause / stop welding, select a region to weld, mark a crossing as tied by hand.
- **Language:** English by default, German switchable; all labels in one translation file.
- **Safety:** the pause and stop buttons are conveniences, not safety functions. Safety relies on the robot controller: the pendant e-stop, the GoFa collaborative limits and reduced speed. Workers stay out of reach while the robot moves.

## 6. IFC
- We write the IFC files ourselves (nesseler does not supply them): one for **ST1000** (from the organizers' PXML/GLB) and one for the **L-shaped cage**.
- Reader and writer support the standard rebar representation: `IfcReinforcingBar` with a centre line (straight or bent) and a diameter (`IfcSweptDiskSolid`), with placements and units, any number of layers and faces. Anything else (for example a rebar as a surface mesh) gives a clear error.
- Library: ifcopenshell (new pinned dependency: Dockerfile, `docs/VERSIONS.md`, ADR).
- The GLB/PXML importers stay as fallbacks behind the same interface.

## 7. Demo
**Real: ST1000 on the test stand.**
- The demo loads `ST1000.ifc` in the UI.
- **Demo mode:** the cage is already fully wired, and we do not remove wire. So "already tied" is switched off and the robot treats its planned crossings as open.
- Top layer only: 68 crossings. The bottom layer is shown in the UI as "turn the cage over", not performed.
- 68 crossings at about 10–15 s each is 11–17 min, so the UI can select a **region** (about 15 crossings) for the live run. The default is the whole plan.

**Sim: L-shaped cage.**
- A second IFC file, made by our writer: an L-shaped cage (two faces at 90° and a corner). It shows that the same process works on a shape that is not flat.
- One robot position cannot reach both faces. In demo mode, when the UI says "move the robot", the sim moves the robot base to a second preset pose from the cell config; the operator still presses **Localize**. The sim does not pass the true cage pose to the pipeline (rule 3).

## 8. Order of work
1. **Cage localization** (`cage_localization_plan.md`, M0–M6). For this step the robot moves top-down to each crossing it finds.
2. **Weld pose planner** (finish Phase 6: cone sampler, tilted welding pose, sequencing).
3. **Worker workflow** (Phase 8):
   1. IFC reader/writer and `ST1000.ifc`. **Done:** `ctrl_weld.cage.ifc`, crossings inferred from the bars (`cage/contacts_from_bars.py`), `configs/cage/st1000_ifc.yaml`.
   2. Tie/weld planner and job file. **Done:** `ctrl_weld.job` (`grid`: face, i, j, edge; `split`: scenarios A–D in `configs/job/default.yaml`; `job`: states, skip reasons, atomic save, model check, report). Executor (3) and UI (4) use `Job.mark_welded / mark_skipped / mark_tied / set_pose`.
   3. Look-and-refine at each crossing and the living pose (§3).
   4. Web UI.
   5. L-shaped cage IFC and the sim robot move.
   6. Demo script and rehearsal.
