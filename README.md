# ctrl_weld

Find every open crossing on a partly tied rebar cage and reach each one with an ABB cobot's weld head at a good angle, without collisions. Hackathon prep for the nesseler reinforcement challenge.

**Status:** P1–P4 done: scaffold, cage generator, robot cell description, MuJoCo sim node and live Rerun twin. Perception v0 (P5) runs on synthetic scans (`make eval`). Real robot (CRB 15000-12/1.27) connects over EGM with `make real` (runbook: [`docs/real_robot.md`](docs/real_robot.md)); the D405 camera SDK and ROS driver are in the image ([`docs/camera.md`](docs/camera.md)); next: perception ROS node on sim frames, then weld poses + planning (P6). See [`PLAN.md`](PLAN.md) for the roadmap and [`AGENTS.md`](AGENTS.md) for conventions.

## Pipeline
```
 wrist RGB-D ─► scan fusion ─► bar fitting ─► crossings ─► open/tied/welded ─► weld poses ─► MoveIt ─► FollowJointTrajectory
 (sim or real)   (base frame)    (cylinders)     (pairs)        classification       (cone sampling)   (collision-free)   (sim or ABB)
                                                                                                                         │
                                         Rerun digital twin: robot, clouds, bars, crossings, plans ◄─────────────────────┘
```

## Quickstart (Docker only)
Requires Docker with Compose and the NVIDIA Container Toolkit. No host ROS install is used.
```bash
make setup    # build the image (ROS 2 Jazzy, MoveIt 2, MuJoCo, Open3D, Rerun)
make doctor   # versions, ABB xacro, MuJoCo EGL render, DDS loopback
make build    # colcon build of ros2_ws into this checkout
make test     # pytest + colcon test
make help     # all targets

make cage CONFIG=beam SEED=0           # ground-truth cage -> data/cages/beam_s0.json
make cage CONFIG=st1000                # real ST1000 cage imported from the organizers' GLB (docs/test_stand.md)
make cage CONFIG=st1000_ifc            # ST1000 from our IFC (assets/cages/ST1000.ifc, crossings inferred, ADR-009)
make job CAGE=st1000_ifc FACES=top     # tie/weld plan: 52 tie by hand, 68 robot welds -> data/jobs/st1000_ifc_A.json
make job-view JOB=data/jobs/st1000_ifc_A.json  # the plan in the web viewer: red robot welds, orange tie by hand, grey untouched
make ui-sim                            # worker workflow UI on the sim: http://localhost:8080 (load, localize, weld, tie); VIEWER=1 MuJoCo window, TWIN=1 Rerun
make ui-fake                           # same UI with a fake robot, no ROS
make urdf                              # cell URDF (robot + weld head + camera + stand) -> data/urdf/cell.urdf
make viz-demo MODE=web CAGE=beam       # offline twin, open http://localhost:9090/?url=ws://localhost:9877
make viz-fake                          # live twin node fed by fake ROS sources (same URL)
make sim CAGE=beam SIM_ARGS="twin:=true"  # MuJoCo sim + live twin (same URL)
make sim-smoke                         # headless sim check: joint states, camera, trajectory, ground truth
make sim CAGE=st1000 CELL=test_stand_short  # lab test stand: real cage on sawhorses, robot at the short side (or test_stand_long)

# Real robot over EGM (docs/real_robot.md)
make real-mock                         # real stack with mock hardware (no robot)
make egm-fake  &  make real            # real driver against a fake ABB controller
make real REAL_ARGS="twin:=true"       # REAL ROBOT (start CtrlWeldEGM.mod on the controller)
make jog JOINT=joint_6 DELTA=5 CONFIRM=1  # first-motion test: one joint, 5 deg and back, 5 deg/s

# RealSense D405 (docs/camera.md)
make camera-udev                       # HOST, once: udev rules, then re-plug
make camera-snap                       # RGB + depth PNGs + intrinsics check -> data/camera/
make camera-view                       # live RGB / depth / cloud in the Rerun web viewer
make camera                            # ROS 2 driver on /camera/... (same topics as the sim)

# Hand-eye calibration of the wrist camera (docs/calibration.md)
make calib-capture SESSION=s1          # live board detection + capture views with FlexPendant poses
make calib-solve SESSION=s1 APPLY=1    # tool0 -> camera, written into configs/camera/d405.yaml
```

## Hardware
| Thing | Model | Config |
|---|---|---|
| Robot | ABB GoFa CRB 15000-12/1.27 (OmniCore, RobotWare 7.21.6; `ros-industrial/abb` description, `abb_ros2` EGM driver) | `configs/robot/gofa_crb15000_12_127.yaml` |
| Camera | Intel RealSense D405 (librealsense 2.59.1, `realsense2_camera`) | `configs/camera/d405.yaml` |
| Weld head | parametric primitives on `tool0` | `ctrl_weld_description` |
| ROS names | `configs/topics.yaml` | remap at launch |

The industrial problem and metrics: [`docs/challenge.md`](docs/challenge.md). How the demo finds the cage pose: [`docs/cage_localization_plan.md`](docs/cage_localization_plan.md). Lab test stand in the sim: [`docs/test_stand.md`](docs/test_stand.md). Worker UI and demo plan: [`docs/worker_workflow.md`](docs/worker_workflow.md).

Pinned versions: [`docs/VERSIONS.md`](docs/VERSIONS.md). Decisions: [`docs/decisions/`](docs/decisions/).
