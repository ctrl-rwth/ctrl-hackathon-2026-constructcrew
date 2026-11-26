# ctrl_weld

Find every open crossing on a partly tied rebar cage and reach each one with an ABB cobot's weld head at a good angle, without collisions. Hackathon prep for the nesseler reinforcement challenge.

**Status:** P1–P4 done: scaffold, cage generator, robot cell description, MuJoCo sim node and live Rerun twin. Perception v0 (P5) runs on synthetic scans (`make eval`); next: perception ROS node on sim frames, then weld poses + planning (P6). See [`PLAN.md`](PLAN.md) for the roadmap and [`AGENTS.md`](AGENTS.md) for conventions.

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
make urdf ROBOT=gofa_crb15000_5_95     # cell URDF (robot + weld head + camera + table) -> data/urdf/cell.urdf
make viz-demo MODE=web CAGE=beam       # offline twin, open http://localhost:9090/?url=ws://localhost:9877
make viz-fake                          # live twin node fed by fake ROS sources (same URL)
make sim CAGE=beam SIM_ARGS="twin:=true"  # MuJoCo sim + live twin (same URL)
make sim-smoke                         # headless sim check: joint states, camera, trajectory, ground truth
```

## Hardware assumptions (all configurable)
| Thing | Default | Where to change |
|---|---|---|
| Robot | ABB GoFa CRB 15000-5/0.95 (`ros-industrial/abb`) | `configs/robot/*.yaml` |
| Camera | Intel RealSense D405 | `configs/camera/*.yaml` |
| Weld head | parametric primitives on `tool0` | `ctrl_weld_description` |
| ROS names | `configs/topics.yaml` | remap at launch |

Pinned versions: [`docs/VERSIONS.md`](docs/VERSIONS.md). Decisions: [`docs/decisions/`](docs/decisions/).
