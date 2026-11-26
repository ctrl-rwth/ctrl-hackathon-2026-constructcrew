# Digital twin (Rerun 0.22.1)

The twin is a Rerun recording: the robot from its URDF with live joints, the cage, crossings coloured by state, the wrist camera (frustum, RGB, depth), point clouds, planned TCP paths, clearance and metrics. The logging library is `python/ctrl_weld/viz/` (pure Python, no ROS). The ROS 2 node (Phase 4) only converts messages and calls it.

We are on **rerun-sdk 0.22.1** because of numpy 1.26 ([ADR-002](decisions/ADR-002-numpy1-and-rerun-0-22.md)). The viewer must match: 0.22.1. The `rerun` CLI in the container is 0.22.1. A different viewer version may refuse the `.rrd` or show it wrong.

## Run the offline demo
```bash
make viz-demo                                # writes data/twin_demo.rrd (about 15 MB, 2 s)
make viz-demo MODE=save:data/other.rrd
make viz-demo MODE=web                       # serve the web viewer, Ctrl-C to stop
```
The demo is synthetic. It uses the ABB GoFa CRB 15000-5/0.95 (xacro from `abb_crb15000_support`) with a stand-in weld head and camera made of URDF primitives. It shows 10 s of a smooth joint sweep (no IK), a two-layer grid cage with 32 crossings, open crossings turning green (welded) near the torch, and a fake wrist camera. The camera's depth image, RGB image and point cloud come from projecting points sampled on the bar surfaces. Options: `python -m ctrl_weld.viz.demo --help` (`--duration`, `--fps`, `--camera-fps`, `--seed`, `--description <urdf|xacro>`, `--web-port`, `--ws-port`).

## Open the twin
The container uses host networking, so ports in the container are ports on the host.

| Mode (`session.start(app_id, mode)`) | What happens | Open it with |
|---|---|---|
| `web` | `rr.serve_web` in the logging process: HTTP web viewer on **9090**, WebSocket data on **9877** | Host browser: **`http://localhost:9090/?url=ws://localhost:9877`** (printed at start). The `?url=` part is required. |
| `save:<file.rrd>` | Writes a file | `rerun data/twin_demo.rrd` (native viewer 0.22.1, needs a display), or inside the container `rerun --web-viewer --web-viewer-port 9090 --ws-server-port 9877 data/twin_demo.rrd` and then the browser URL above |
| `spawn` | Starts the native viewer (`rr.spawn`) | Needs X11: run `xhost +local:` on the host. Compose already mounts `/tmp/.X11-unix` and sets `DISPLAY`. |
| `connect[:host:port]` | Streams over TCP to a running viewer (default `127.0.0.1:9876`) | Start `rerun` (native) or `rerun --serve-web` (web proxy: TCP 9876 in, web viewer 9090 and WebSocket 9877 out) first |

Notes:
- The web viewer lives only while the logging process runs. Late browsers get the buffered data (`server_memory_limit`, default 2 GB in `session.start`).
- Rerun 0.22 has **one sink per recording stream**, so `web` does not also write an `.rrd`. To get both, run the producer twice, or use `connect` to a `rerun --serve-web` proxy plus a separate `save:` run.
- When the host browser opens the viewer, it downloads about 29 MB of wasm once. If WebGPU fails, add `&renderer=webgl` to the URL.
- When several worktrees serve at the same time, give each its own `--web-port/--ws-port`.
- The first `rerun` CLI start prints an analytics notice. Run `rerun analytics disable` to opt out (the container `HOME` is `/tmp/home`, so the setting does not persist).

## Entity path layout
Defined once in `ctrl_weld.viz.scene` (constants `WORLD`, `ROBOT`, `CAGE`, ...). Timeline: `time` (seconds, sim/ROS time).

```
world                          ViewCoordinates RIGHT_HAND_Z_UP (world = robot base frame)
world/robot/<root>/<child>/... one entity per link, nested like the kinematic tree
    .../<link>                 Transform3D T_parent_link (static for fixed joints, per update for movable ones)
    .../<link>/visual_<i>      static Transform3D (visual origin) + Mesh3D (STL/OBJ/primitive)
    .../<link>/axes            optional static axis triad (RobotLogger(axes_links=...))
world/plan_ghost/...           second RobotLogger: planned pose, tinted blue, alpha 0.35
world/cage                     Transform3D T_world_cage; children in the cage frame
world/cage/bars                Capsules3D, one capsule per bar polyline segment
world/cage/tie_wires           LineStrips3D
world/cage/crossings           Points3D coloured by state, label "c<id> <state>"
world/cage/crossing_normals    Arrows3D, 5 cm approach normals
world/camera                   Transform3D T_world_cam (optical frame: x right, y down, z forward)
world/camera/image             Pinhole (K, resolution); origin of the 2D view
world/camera/image/rgb         Image
world/camera/image/depth       DepthImage (meter=1000 for 16UC1 mm); the 3D view back-projects it
world/cloud                    Points3D, live camera cloud (world frame)
world/scan_cloud               Points3D, fused scan cloud (world frame)
world/plan/<name>              LineStrips3D + <name>/waypoints Points3D (TCP paths, default "tcp")
world/clearance                closest-point segment, orange below the threshold
metrics/<name>                 Scalar series: found, total, s_per_crossing, clearance_m, crossings/{open,tied,welded}
```

The default blueprint (`session.default_blueprint()`) shows the 3D view of `world` on the left (3/4 width). On the right, it shows the 2D view of `world/camera/image` above the time-series view of `metrics`.

## Colours (`scene.STATE_COLORS` and `COLOR_*`)
| Thing | RGB |
|---|---|
| Crossing **open** (needs a weld) | red `(230, 40, 40)` |
| Crossing **tied** | yellow `(245, 200, 20)` |
| Crossing **welded** (done) | green `(40, 200, 70)` |
| Bars | rusty steel `(150, 105, 80)` |
| Tie wire | dark grey `(70, 70, 75)` |
| Point clouds (default) | light blue `(120, 170, 230)` |
| Planned path / ghost robot | blue `(40, 140, 255)` / `(60, 150, 255)` |
| Clearance OK / low | green / orange `(255, 120, 0)` |

## Library use (sketch for the ROS node)
```python
from ctrl_weld.viz import scene, session
from ctrl_weld.viz.robot import RobotLogger
from ctrl_weld.viz.urdf import UrdfModel

rec = session.start("ctrl_weld_twin", "web")  # once
scene.log_world(rec)
robot = RobotLogger(UrdfModel.from_string(robot_description_xml), recording=rec)
robot.log_static()  # meshes, once
# per /joint_states:
robot.log_joint_state(dict(zip(msg.name, msg.position)), time=t)
# per camera frame:
scene.log_camera(
    scene.CAMERA,
    K,
    w,
    h,
    T_world_cam_optical,
    rgb=rgb,
    depth=depth_mm,
    time=t,
    recording=rec,
)
# per CrossingArray:
scene.log_crossing_states(cage, time=t, recording=rec)
```
