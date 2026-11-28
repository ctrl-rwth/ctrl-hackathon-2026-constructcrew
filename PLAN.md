# ctrl_weld — Prep plan (before the hackathon base repo arrives)

## Context
nesseler's challenge: a 6-axis ABB cobot with a wrist-mounted 3D camera and a dummy weld head has to find every **open** crossing on a partly tied rebar cage and reach each one at a good torch angle without collisions. The jury scores four things: open crossings found, accuracy at the crossing, safe motion, and time per crossing.

The hardware is an ABB GoFa CRB 15000-12/1.27 (OmniCore) on a stand, an Intel RealSense D405 wrist camera and a dummy MIG torch on the flange. We don't know the base repo yet. So the goal now is a **Docker-first ROS 2 Jazzy repo** with two properties:
1. It runs the **whole pipeline in simulation**: scan, find crossings, classify them, plan, execute, and measure the result.
2. It has a **live digital twin view** for the pitch.

Everything robot- and camera-specific sits behind YAML config and standard ROS interfaces. Merging into the base repo then means config and remapping, not rewrites.

Structure, Docker pattern and conventions are copied from the sibling repo `../ctrl_insulation`: `docker/ros2.Dockerfile`, compose, Makefile, `docker/doctor.sh`, `docs/VERSIONS.md`, ADRs, and pure-Python core plus thin ROS nodes. That pattern is already proven on this machine: Ubuntu 24.04, RTX 5070, Docker 29, `gpus: all`, X11 forwarding.

## Design decisions
| Topic | Decision | Why |
|---|---|---|
| Robot | `configs/robot/gofa_crb15000_12_127.yaml` selects the description package, xacro args, joint names, controller names and TCP for the **GoFa CRB 15000-12/1.27**, from `ros-industrial/abb` (`ros2` branch, `abb_crb15000_support`). | A description already exists; the YAML keeps robot details out of code. |
| Camera | `configs/camera/d405.yaml` holds resolution, intrinsics, depth range, noise model and mount offset of the **RealSense D405** (best at 7–50 cm). | The sim renders with these values. Topic names follow `realsense2_camera` conventions (`/camera/color/image_raw`, `/camera/depth/image_rect_raw`, `/camera/camera_info`) and can be remapped. |
| Weld head | `ctrl_weld_description/urdf/weld_head.xacro`, built from cylinders and boxes with all sizes as parameters, attached to `tool0`, with a `weld_tcp` link and a `camera_link`. | Plan section 7b. Real measurements go in on day 1. |
| Sim | **MuJoCo 4.0.1** (same pin as the sibling). The scene is built with `MjSpec`: robot (URDF → MJCF), weld head, wrist camera, stand, generated cage. | Light and headless (EGL), with fast depth rendering. Isaac Sim is too heavy for the payoff. |
| Robot control boundary | Sim and real expose the **same interface**: `/joint_states` plus the `FollowJointTrajectory` action on `/joint_trajectory_controller/follow_joint_trajectory`. | `abb_ros2` uses `joint_trajectory_controller` through ros2_control, so MoveIt and the executor don't care which side they talk to. |
| Motion planning | **MoveIt 2** (apt `ros-jazzy-moveit`), with `pick_ik` for IK and Pilz for straight approach/retreat moves. The MoveIt config is generated per robot YAML. | Standard tooling, and the base repo will likely use it too. |
| Twin / visualization | **Rerun 0.22.1** (ADR-002) in a `ctrl_weld_viz` node, with our own URDF logger (`ctrl_weld.viz`). It shows the URDF with live joints, the camera frustum, depth clouds, the fused cloud, fitted bars, crossings colored by state, the planned path and clearance. It serves the **web viewer**, so you open a browser on the host and need no GUI in the container. RViz2 in the container (X11) is the fallback. | Looks good on a projector, records `.rrd` files for replay and the demo video. |
| Real robot | **EGM** through `abb_ros2` (`docs/real_robot.md`, ADR-008). | It has run on the robot. The earlier RAPID exporter fallback is dropped. |
| Perception libs | Open3D 0.20 (cp312 wheels exist), numpy, scipy, scikit-image. | — |

All pins go into `docs/VERSIONS.md`. The ROS venv keeps `numpy==1.26.4` to match Jazzy's apt numpy (lesson from the sibling repo). Checked: Open3D 0.20 works with numpy 1.26. Rerun 0.23+ needs numpy 2, so Rerun is pinned to 0.22.1 with pyarrow 21 (ADR-002).

## Repo layout
```
docker/            ros2.Dockerfile, docker-compose.yml, doctor.sh
Makefile           setup doctor sim viz scan detect demo eval test shell
configs/           robot/  camera/  cage/  weld/  scan/   (YAML, units + frames commented)
python/ctrl_weld/  pure Python, no ROS imports, unit-tested
  cage/            procedural cage generator + ground-truth crossings
  sim/             MjSpec scene builder, depth noise model, renderer
  perception/      fusion, bar fitting, crossing extraction, open/tied classification
  planning/        weld-pose sampler, sequencing (NN + 2-opt), scan viewpoints
  robot/           ros2_control generation, fake EGM controller
  eval/            recall/precision, position error, timing report
  viz/             Rerun logging helpers (shared by the node and offline scripts)
ros2_ws/src/
  ctrl_weld_interfaces   msg: Crossing, CrossingArray (pose, bar dirs, state, confidence)
  ctrl_weld_description  weld_head.xacro, cell.xacro (robot + head + stand), robot YAML → xacro args
  ctrl_weld_moveit_config generated for the robot config; regeneration documented
  ctrl_weld_sim          MuJoCo node: joint_states, FJT action, RGB-D + camera_info, /sim/gt/*
  ctrl_weld_perception   scan → crossings node (wraps python/ctrl_weld/perception)
  ctrl_weld_planner      crossings → weld poses → MoveIt plans → execute, per-crossing timing
  ctrl_weld_viz          Rerun twin node
  ctrl_weld_bringup      launch: sim.launch.py, demo.launch.py, real.launch.py (stub, needs robot:=real)
third_party/       abb.repos (vcs import of ros-industrial/abb@ros2, pinned commit)
tests/unit         pytest on python/ctrl_weld
docs/              VERSIONS.md, decisions/, hackathon/ (pitch, one-pager, dataset card stubs)
data/              gitignored: scans, bags, .rrd recordings
```
Hard rules taken over from `ctrl_insulation/AGENTS.md`:
- Config over code. Topic names come from config or launch files, never hardcoded.
- Sim ground truth (`/sim/gt/*`) is only for metrics and debugging, never input to perception.
- No code path drives a real robot without an explicit `robot:=real` launch argument and reduced speed.
- Every run is seeded and logged.

## Phases (each one is one commit-sized chunk for review)

**P1 – Scaffold and Docker**
- Dockerfile: Jazzy, MoveIt 2, ros2_control and `joint_trajectory_controller`, xacro, `pick_ik`, rviz2, rosbag2-mcap, CycloneDDS. Venv: mujoco, open3d, rerun-sdk, scipy, scikit-image, pytest, ruff.
- Compose service `ros2` (host network, GPU, X11), Makefile, `doctor.sh`, `.gitignore` (including `.worktrees/`), README, AGENTS.md, VERSIONS.md.
- Done when: `make setup && make doctor` is green.

**P2 – Cage generator**
- Seeded, YAML-driven. Cage types: `beam` (longitudinal bars plus closed stirrups with bent corners) and `mat` (two grids plus spacers, partly 3D).
- Parameters: diameters, spacing, placement jitter, and the share of crossings that are tied, welded or open.
- Outputs: a list of bars (as polylines with radius), ground-truth crossings (point, bar ids, normal, state) and tie-wire geometry.
- Done when: unit tests pass for crossing count and uniqueness, and an offline Rerun script shows a generated cage.

**P3 – MuJoCo cell and sim node**
- `MjSpec` scene: the CRB 15000 converted from xacro → URDF → MJCF, plus the weld head, wrist camera, stand and cage. Bars are capsules; tie wires are small twisted capsule loops.
- Lab test stand (`configs/cell/test_stand_{short,long}.yaml`, `docs/test_stand.md`): movable stand (H base on casters) and two sawhorses in the cell URDF (link `stand`, origin on the floor) (RViz, MoveIt, MuJoCo, twin); the real ST1000 cage is imported from the organizers' GLB (`make cage CONFIG=st1000`: 28 bars Ø12, 374 crossings) and placed on the sawhorses at a configurable xyz + yaw.
- Depth noise model from the camera YAML: axial σ(z), edge dropout, flying pixels, dropout on thin structures.
- The sim node publishes `/joint_states`, RGB-D and `camera_info`, provides the FJT action server and `/sim/gt/crossings`, and publishes tf for the camera.
- Done when: `make sim` runs headless at real-time factor ≥ 1, and a smoke test sends a trajectory and receives a depth frame.

**P4 – Rerun digital twin**
- The `ctrl_weld_viz` node logs the URDF, live joints, camera frustum and image, the depth cloud and, once they exist, crossings and plans.
- `make viz` prints the web viewer URL. Every session also records a `.rrd` file.
- Done when: the robot moves in the sim and the browser twin mirrors it with the live depth cloud.

**P5 – Scan and perception v0**
- Scan viewpoints are sampled around the cage bounding box and checked for reachability.
- Steps: fusion in the base frame, then sequential RANSAC lines, cylinder refinement, segment–segment closest points to get crossings, and the geometric residual to tell open from tied.
- `make eval` reports recall, precision and position error (mm) against ground truth over N seeded cages.
- Done when: the eval numbers are logged in PLAN.md.

**P6 – Weld poses, planning and execution**
- Use the cone sampler around the nominal torch axis. For each crossing, check IK and collisions against the planning scene (fitted cylinders inflated by a margin).
- Order the crossings by joint-space distance with nearest-neighbour plus 2-opt.
- Motion per crossing: MoveIt free-space moves, a Pilz LIN approach, dwell, then retreat.
- Add a close-up re-scan refinement step that can be switched on and off.
- Done when: `make demo` visits every detected open crossing in sim with zero collisions and reports time per crossing.

**P7 – Real-robot readiness and data**
- `real.launch.py` stub wired to `abb_ros2` (`abb_hardware_interface`, EGM + RWS) with the robot YAML.
- Recorder (MCAP) plus a converter to the HF dataset layout: per view, RGB PNG, 16-bit depth PNG, intrinsics, `T_base_cam` and joints; per cage, labels.
- Draft the dataset card.

**P8 – Worker workflow** ([`docs/worker_workflow.md`](docs/worker_workflow.md))
- After cage localization (M0–M6) and P6. Web UI (local browser on the cell PC, demo only; English, German switchable) with robot state, live D405 feed, 3D twin and progress; plan in [`docs/web_ui.md`](docs/web_ui.md) (UI0–UI2 need nothing else and can start now).
- IFC reader/writer (ifcopenshell; `ST1000.ifc` and an L-shaped cage made by us); tie/weld planner (workers tie the edges, the robot welds the inner checkerboard); job file in `data/jobs/`.
- Per crossing: look, find the real crossing near the model position, welding pose, dwell 1 s, retract; otherwise "tie by hand" with a reason (not found, gap, unreachable, already tied). The cage pose is a living estimate: automatic re-localization after a bump, "move the robot" when nothing reachable is left.
- Done when: the demo runs on the real ST1000 (top layer, demo mode) and on the L cage in sim with the same UI.

P1–P4 deliver the "visual" and the sim the team develops against. P5–P6 deliver the pipeline. P7 is real-robot readiness and data.

Background and plans: [`docs/challenge.md`](docs/challenge.md) (nesseler's problem, ST1000 counts, metrics) and [`docs/cage_localization_plan.md`](docs/cage_localization_plan.md) (cage pose detection for the demo, milestones M0–M6) and [`docs/worker_workflow.md`](docs/worker_workflow.md) (worker UI, IFC, tie/weld split, demo).

## Progress (2026-11-26)
- P1–P4 merged. Sim: RTF 1.0 with the D405 at 30 Hz full res, FJT tracking error ≤ 0.3 mrad (see `data/runs/RUNS.md`).
- P5 perception v0 merged (synthetic raycast scans, 8 views, held-out seeds 0–19): open-crossing recall on seen crossings 0.97 (beam) / 0.98 (mat), open precision 0.83 / 0.86, median position error 0.25 mm, detect ≈ 4–5 s/scene. Gaps: ~20% of beam crossings are never seen (bottom/far face); weld beads are a weak geometric signal (≈55% called open); perception still runs on the Open3D synthetic camera, not yet on MuJoCo frames via ROS.
- Known issue: the robot's home pose puts the torch inside the 0.4 m beam cage; the sim lifts the start pose 0.30 m. P5/P6 need a proper scan start pose / beam placement.

## Progress (2026-11-27, at the hackathon)
- Robot: **CRB 15000-12/1.27** (ADR-006). The home pose was re-solved by IK so the camera has the same view as before.
- Real-robot path: `abb_ros2`'s `abb_hardware_interface` (EGM only, `configure_via_rws=false`) built into the image; `real.launch.py` (ros2_control, joint trajectory controller, `robot:=real` interlock, `hardware:=mock`); RAPID module `CtrlWeldEGM.mod`; `jog_joint`; fake EGM controller. Tested end to end against the fake controller: about 250 Hz EGM, jog of 5 deg reached to 0.001 deg. Runbook: `docs/real_robot.md`.
- Camera: **RealSense D405**. librealsense 2.59.1, realsense2_camera 4.59.1 and pyrealsense2 are in the image, with USB passthrough. `make camera-snap` / `camera-view` (pyrealsense2) and `make camera` (ROS, the same topics as the sim); `camera_snapshot` was tested against the sim. Not yet run on the real camera (none attached). Runbook: `docs/camera.md` (ADR-007).
- Organizer README (`data/hackathon/challenges/weld-the-cage/`): control is via RobotStudio/RAPID, "ROS 2 control of the arm is not available"; control strategy deferred. Example cage ST1000 (1.80 x 1.20 x 0.40 m, 28 bars Ø12, 374 crossings) with PXML, STL and GLB.
- Hand-eye calibration (`ctrl_weld.calib`, `make calib-capture` / `calib-solve`): checkerboard detection, FlexPendant pose input (robtarget and/or joints), corner-order flip resolution, closed-form + joint reprojection refinement, mount written to `configs/camera/d405.yaml`. Synthetic test: < 1 mm / 0.1 deg at 0.2 px noise. Board: 7 x 8 squares of 30 mm (6 x 7 inner corners).
- Next on the robot: EGM option + Transmission Protocol on the controller, then a read-only joint check, then jog.
- The paused Phase 6 worktrees still reference the 5/0.95; switch them to the 12/1.27 when resuming.

## Progress (2026-11-28)
- First EGM test on the GoFa: EGM option 3124-1, UDP device `ROB_1` and `CtrlWeldEGM` were all present. **Incident:** the unpatched driver drove the robot to all-zero joints on activation. Root cause found and reproduced offline. Fixed with a driver patch, the hold-measured setting, an RWS activation gate and session/divergence guards (ADR-008). `make egm-safety-test` passes 4/4. EGM has since run on the robot.
- Hand-eye calibration s1 applied; s2 (board moved) agrees within 3.6 mm / 0.34 deg.
- P8 steps 1–2 (branch `feature/ifc-job`): IFC rebar reader/writer (ifcopenshell 0.9.0.post1, ADR-009) and `assets/cages/ST1000.ifc` from the bar STL; crossings inferred from bar centrelines give 374 (187 per layer, max gap 0.035 mm). Tie/weld planner and job file (`ctrl_weld.job`, `make job`): scenario A gives 104 tie by hand / 136 robot welds (B 104/270, C 52/322, D 52/188), top layer only 52/68, all as in `docs/challenge.md`.
- P8 UI test setup (`make ui-sim`, `docs/web_ui.md` §13): executor + web UI on the sim with ground-truth localization and a no-collision-check IK stand-in. ST1000 top, scenario A, `test_stand_short`: 48 of 68 welded at 5.5 s/crossing, 20 out of reach (move_robot), 0 contact aborts.
- Open work on P8 (localize, look/refine, MoveIt motion, move robot) and the `Cell` plug-in points: [`docs/development_status.md`](docs/development_status.md).

## Open items (verify)
- The `abb_crb15000_support` xacro is ROS 1 era. Check that it processes cleanly under Jazzy xacro and that its joint limits match ABB's datasheet.
- MuJoCo URDF import of STL meshes: check mesh path handling and contype/conaffinity for self-collision.
- ~~Rerun API~~ resolved: 0.22.1 has no URDF loader (we ship our own); web viewer at `http://localhost:9090/?url=ws://localhost:9877` (see `docs/twin.md`).

## Verification
- `make doctor` shows versions and passes a DDS loopback test.
- `make test` runs pytest (generator, perception, sampler, sequencing) and colcon tests.
- `make sim` + `make viz` show the twin in a host browser, mirroring the robot in the sim.
- `make eval SEEDS=20` reports perception recall, precision and mm error.
- `make demo` runs the full sim run with per-crossing timing, zero collisions, and a `.rrd` recording saved under `data/`.
