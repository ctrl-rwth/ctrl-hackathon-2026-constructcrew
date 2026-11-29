# AGENTS.md — ctrl_weld

Instructions for coding agents (and humans) working in this repo. The roadmap is [`PLAN.md`](PLAN.md); read it before starting a task.

## What this is
Hackathon prep for the nesseler challenge. An ABB 6-axis cobot with a wrist-mounted 3D camera and a dummy weld head has to find every **open** crossing on a partly tied rebar cage and reach each one at a good torch angle, without collisions. The robot is an ABB GoFa **CRB 15000-12/1.27** on a stand (ADR-006); the camera is a RealSense **D405** (ADR-007). The hackathon base repo is still **unknown**, so everything hardware-specific is config (`configs/robot`, `configs/camera`) behind standard ROS interfaces. Simulation is MuJoCo; the digital twin is Rerun.

## Repo map
| Path | Contents |
|---|---|
| `python/ctrl_weld/` | Pure Python, **no ROS imports**, unit-tested: `config`, `cage` (model + generator + GLB importer + as-built perturbation), `cell` (stand, sawhorses), `sim`, `perception`, `localization` (cage pose from a survey scan), `planning`, `robot` (ros2_control generation, fake EGM controller), `camera` (RealSense tools, image helpers), `calib` (checkerboard hand-eye calibration), `eval`, `viz` |
| `ros2_ws/src/ctrl_weld_*` | Thin ROS 2 nodes and packages: `interfaces`, `description`, `moveit_config`, `sim`, `localization`, `perception`, `planner`, `viz`, `bringup` |
| `configs/` | `topics.yaml` (all ROS names), `robot/`, `camera/`, `cage/`, ... YAML with units and frames commented |
| `docker/` | `ros2.Dockerfile` (deps only), `docker-compose.yml`, `doctor.sh`, `entrypoint.sh` |
| `tests/unit/` | pytest for `python/ctrl_weld` |
| `docs/` | `VERSIONS.md` (all pins), `decisions/` (ADRs), `hackathon/` (pitch, one-pager, dataset card) |
| `data/` | gitignored scans, bags, `.rrd` recordings; `data/runs/RUNS.md` is tracked |

## Commands (Docker only; never use a host ROS install)
`make setup` (image) · `make build` (colcon) · `make doctor` · `make test` / `test-py` / `test-ros` · `make lint` / `format` · `make shell` · `make up` / `down`. `make cage CONFIG=beam|mat|st1000 SEED=n` (ground-truth cage JSON in `data/cages/`; `st1000` imports the real cage model) · `make viz-demo MODE=web|save:<f.rrd> CAGE=beam|mat SEED=n` (offline twin; web viewer at http://localhost:9090/?url=ws://localhost:9877, see `docs/twin.md`). `make viz` (live twin node, `VIZ_ARGS=...`) · `make viz-fake` (twin fed by fake sources, no sim needed). `make sim CAGE=beam|mat|st1000 SEED=n [CELL=default|test_stand_short|test_stand_long] [SIM_ARGS="twin:=true rviz:=true"]` (MuJoCo cell with the real robot boundary; `CAGE=st1000` = real cage imported from the organizers' GLB, `CELL=test_stand_*` = lab stand + sawhorses, see `docs/test_stand.md`) · `make sim-smoke` (headless end-to-end check). `make eval CAGE=beam|mat SEEDS=0-9` (perception v0 metrics on synthetic scans, see `data/runs/RUNS.md`). `make eval-loc CAGE=st1000 CELL=test_stand_short SEEDS=0-19 [LOC_ARGS=...]` (cage localization metrics on perturbed cages, `docs/cage_localization_plan.md`). `make loc-sim [LOC_ARGS=...]` (sim + move_group + localize node; `as_built:=` moves the sim cage, ground truth only) · `make localize` (trigger: survey, cage pose, measured crossings, top-down hover) · `make loc-smoke` (headless, vs sim ground truth) · `make loc-node CELL= LOC_NODE_ARGS=` (localize node on the real stack) · `make ui UI_ARGS=` (operator web UI at http://localhost:8090: IFC upload, twin, Localize / Stop, crossing list) · `python3 -m ctrl_weld.cage.ifc export st1000 docs/ST1000_ctrl_weld.ifc` / `show <f.ifc>` (IFC writer / reader, no ifcopenshell) · `make loc-replay SESSION=` (offline re-run of a saved survey), see `docs/localization.md` (how it works + operator procedure). `make real` / `real-mock` (REAL ROBOT over EGM / mock hardware; `real.launch.py` requires `robot:=real`) · `make egm-fake` (fake ABB controller for testing `make real`) · `make jog JOINT= DELTA= CONFIRM=1` (one small joint move and back) · `make egm-safety-test` (offline EGM safety scenarios; must pass before any real-robot run, ADR-008), see `docs/real_robot.md`. `make camera-udev` (HOST, sudo, once) · `make camera-list` / `camera-snap` / `camera-view` (pyrealsense2) · `make camera` (ROS 2 D405 driver) · `make camera-ros-snap` (one frame from the ROS topics), see `docs/camera.md`. `make calib-capture SESSION=` / `calib-solve SESSION= [APPLY=1]` / `calib-detect IMAGE=` (hand-eye calibration of the wrist camera, board in `configs/calib/`), see `docs/calibration.md`. The phase target `demo` prints "not implemented yet" until its phase lands.

- The image holds dependencies only; the repo is bind-mounted at `/ws` and colcon builds into `ros2_ws/{build,install,log}` of the current checkout. A new apt/pip dependency means editing `docker/ros2.Dockerfile` + `docs/VERSIONS.md` and rebuilding with `make setup`.
- The container runs as your host UID, `HOME=/tmp/home`.
- **Worktrees:** create them under `.worktrees/<branch with / replaced by ->` (for example `.worktrees/feature-cage-generator` for `feature/cage-generator`). `make` works unchanged inside a worktree. When running ROS nodes in several worktrees at once, give each a different `ROS_DOMAIN_ID=<n> make ...` (host networking is shared).

## Rules
1. **Config over code.** ROS names come from `configs/topics.yaml` or launch remaps. Robot, camera, cage and weld parameters come from YAML. Comment units (m, rad) and frames on every parameter.
2. **Pure core, thin nodes.** Logic goes in `python/ctrl_weld/` with unit tests; ROS nodes only convert messages and call it.
3. **Sim ground truth is never a perception input.** `/sim/gt/*` and generator ground truth are for metrics, debugging and labels only.
4. **Real robot:** no code path moves real hardware unless launched with an explicit `robot:=real`, at reduced speed. Never weaken collision margins, limits or speed caps to make a demo pass.
5. **Seeded and logged.** Anything random takes `--seed`. Measured numbers (recall, mm error, s/crossing, RTF) go into `data/runs/RUNS.md` and PLAN.md.
6. **Pin versions.** Changing a pin needs an ADR in `docs/decisions/` and a green `make doctor && make test`.
7. **Shared data model.** `ctrl_weld.cage.model` (`Bar`, `Crossing`, `Cage`, `TieWire`) is the contract between generator, sim, perception and viz. Change it deliberately and update all users and tests.

## Code style
Python 3.12, type hints, `ruff format` with the default config, `ruff check`, pytest. Small synthetic fixtures in tests. Commit messages: Conventional Commits (`feat(cage): ...`), no AI attribution lines.

## Definition of done
`make lint`, `make test` (and `make doctor` after Docker changes) pass; new logic has unit tests; README/AGENTS/PLAN updated if commands or design changed. If code and PLAN.md disagree, don't guess: write the assumption into an ADR.

## ament_python executables
Packages whose nodes import venv packages (rerun, mujoco, open3d) must install plain `#!/usr/bin/env python3` scripts via `data_files`, not `console_scripts`: colcon writes a `/usr/bin/python3` shebang that bypasses `/opt/venv`. See `ros2_ws/src/ctrl_weld_viz`.
