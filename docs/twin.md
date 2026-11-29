# Digital twin (Rerun 0.22.1)

The twin is a Rerun recording: the robot from its URDF with live joints, the cage, crossings coloured by state, the wrist camera (frustum, RGB, depth), point clouds, planned TCP paths, clearance and metrics. The logging library is `python/ctrl_weld/viz/` (pure Python, no ROS). The ROS 2 node `ctrl_weld_viz/twin_node` (see "Live twin") only converts messages and calls it.

We are on **rerun-sdk 0.22.1** because of numpy 1.26 ([ADR-002](decisions/ADR-002-numpy1-and-rerun-0-22.md)). The viewer must match: 0.22.1. The `rerun` CLI in the container is 0.22.1. A different viewer version may refuse the `.rrd` or show it wrong.

## Run the offline demo
```bash
make viz-demo                                # writes data/twin_demo.rrd (about 15 MB, 2 s)
make viz-demo MODE=save:data/other.rrd
make viz-demo MODE=web                       # serve the web viewer, Ctrl-C to stop
```
The demo is synthetic. It uses the ABB GoFa CRB 15000-12/1.27 (xacro from `abb_crb15000_support`) with a stand-in weld head and camera made of URDF primitives. It shows 10 s of a smooth joint sweep (no IK), a two-layer grid cage with 32 crossings, open crossings turning green (welded) near the torch, and a fake wrist camera. The camera's depth image, RGB image and point cloud come from projecting points sampled on the bar surfaces. Options: `python -m ctrl_weld.viz.demo --help` (`--duration`, `--fps`, `--camera-fps`, `--seed`, `--description <urdf|xacro>`, `--web-port`, `--ws-port`).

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

## Live twin (ROS 2 node `ctrl_weld_viz/twin_node`)
The node subscribes to the robot, camera, sim ground truth, perception and planner topics and logs them with `ctrl_weld.viz` (converters: `ctrl_weld.viz.ros_convert`, helpers: `ctrl_weld.viz.live`). Every entity is logged on the `time` timeline at the message header stamp [s], so sim time and wall time both work.

```bash
make viz-fake                                     # no sim: fake sources + robot_state_publisher + twin, web mode
make viz-fake VIZ_ARGS="web_port:=9190 ws_port:=9977"
make viz                                          # twin only, on whatever graph is running (sim or real)
make viz VIZ_ARGS="mode:=save:data/twin.rrd"      # record instead of serving
make viz VIZ_ARGS="record:=data/twin_live.rrd"    # web viewer AND a second node that records
ros2 launch ctrl_weld_viz twin.launch.py use_sim_time:=true   # inside the sim bringup (twin:=true)
```
`make viz`/`viz-fake` print `http://localhost:<web_port>/?url=ws://localhost:<ws_port>` (default `http://localhost:9090/?url=ws://localhost:9877`).

- **Sim:** `ctrl_weld_bringup/launch/sim.launch.py twin:=true` includes `ctrl_weld_viz/launch/twin.launch.py` with `mode web_port ws_port use_sim_time robot camera weld_head cell`.
- **Fake:** `twin_fake.launch.py` (args as above plus `cage`, `seed`, `fake_perception`) runs `twin_fake_sources`: a joint sweep, a generated cage on `/sim/gt/cage`, splat-rendered RGB + 16UC1 depth, contacts and (fake = ground truth + noise) crossings, cage model, scan cloud and a planned path. It is a test harness only.
- **Real:** run `make viz` next to the robot driver, `robot_state_publisher` and the RealSense driver. Ground-truth topics simply stay silent.

### Launch args (`twin.launch.py`)
| Arg | Default | Meaning |
|---|---|---|
| `mode` | `web` | `web` \| `save:<file.rrd>` \| `connect[:host:port]` \| `spawn` |
| `web_port` / `ws_port` | `9090` / `9877` | web viewer HTTP / WebSocket ports |
| `use_sim_time` | `false` | node clock from `/clock` |
| `robot` `camera` `weld_head` `cell` | `gofa_crb15000_12_127` `d405` `dummy_torch` `default` | configs for the URDF fallback |
| `urdf_source` | `auto` | `auto` (`/robot_description`, else configs after 3 s) \| `topic` \| `config` |
| `show_ground_truth` | `true` | log `/sim/gt/*` under `world/gt` |
| `record` | empty | also record to this `.rrd` with a second node (`twin_recorder`) |
| `log_level` | `info` | `debug` logs callback costs every 10 s |

### Node parameters (`twin_node`)
`mode`, `web_port`, `ws_port`, `server_memory_limit` (`300MB`, web buffer for late browsers), `static_refresh_period` (10 s, re-sends the blueprint, robot model and last cage so a late browser gets them; 0 = off), `urdf_source`, `robot_description_timeout` (3.0 s), `robot`, `camera`, `weld_head`, `cell`, `world_frame` (`world` = URDF root), `camera_frame` (`camera_color_optical_frame`, if `header.frame_id` is empty), `tcp_frame` (`weld_tcp`), `show_ground_truth` (settable at runtime: `ros2 param set /twin show_ground_truth false` clears `world/gt`), `show_depth_cloud`, rate limits in Hz of message time (`joint_state_hz` 30, `camera_hz` 5, `cloud_hz` 5, `scan_cloud_hz` 1, `contacts_hz` 10), `depth_stride` (4 px), `depth_min`/`depth_max` (0.05 / 1.5 m), `cloud_max_points` (20000), `scan_cloud_max_points` (200000), `jpeg_quality` (80, 0 = raw RGB), `camera_rot90` (0; n = wrist-camera images turned n x 90° counter-clockwise for display, settable at runtime; K and the 3D frustum turn with them), `stats_period` (10 s).

### Subscriptions (names from `configs/topics.yaml`)
| Key | Topic | Type | QoS | Logged to |
|---|---|---|---|---|
| `robot.robot_description` | `/robot_description` | std_msgs/String | reliable, transient local | `world/robot` meshes (once) |
| `robot.joint_states` | `/joint_states` | sensor_msgs/JointState | best effort | `world/robot` link transforms |
| `camera.color_image` / `color_info` | `/camera/color/image_raw` / `camera_info` | Image (rgb8, bgr8, rgba8, mono8) / CameraInfo | best effort | `world/camera`, `.../image` Pinhole, `.../image/rgb` |
| `camera.depth_image` / `depth_info` | `/camera/aligned_depth_to_color/image_raw` / `camera_info` | Image (16UC1 mm or 32FC1 m, 0 = invalid) / CameraInfo | best effort | `.../image/depth`, `world/cloud` |
| `sim_gt.cage` | `/sim/gt/cage` | std_msgs/String (`Cage.to_dict()` JSON) | reliable, transient local | `world/gt/cage/...`, `metrics/gt/crossings/*` |
| `sim_gt.contacts` | `/sim/gt/contacts` | std_msgs/String (JSON, below) | reliable | `world/gt/contacts`, `world/gt/contact_links`, `metrics/contacts` |
| `pipeline.cage_model` | `/ctrl_weld/cage_model` | ctrl_weld_interfaces/CageModel | reliable, transient local | `world/cage/...` |
| `pipeline.crossings` | `/ctrl_weld/crossings` | ctrl_weld_interfaces/CrossingArray | reliable | `world/cage/crossings*`, `metrics/crossings/*` |
| `pipeline.scan_cloud` | `/ctrl_weld/scan_cloud` | sensor_msgs/PointCloud2 (x, y, z, optional packed rgb) | best effort | `world/scan_cloud` |
| `pipeline.planned_path` | `/display_planned_path` | moveit_msgs/DisplayTrajectory | reliable | `world/plan_ghost` (final pose), `world/plan/tcp`, `metrics/plan_duration_s` |

Poses: the camera pose is the TF `world <- header.frame_id` at the image stamp, else the latest TF, else URDF forward kinematics from the latest joint state. Perception messages are transformed from their `header.frame_id` the same way. Crossing state `STATE_UNKNOWN` is drawn as open plus a purple ring.

Contacts JSON: a list, or `{"contacts": [...]}`; each entry has `pos` (or `position`/`point`, world, m), `body1`/`body2` (or `geom1`/`geom2`, or `bodies: [a, b]`), optional `dist` [m] and `force` (scalar or vector, N). Bodies that are URDF link names are also marked at the link origin.

Callback cost (fake sources, 424x240 camera, laptop CPU, mean CPU per call): joint state 0.5 ms, colour 1.0 ms (incl. JPEG), depth 0.9 ms, depth cloud 0.9 ms, crossings 3.5 ms, cage model 2.6 ms, scan cloud 3.3 ms, planned path ~15 ms (FK of 21 waypoints; first one 140 ms for the ghost meshes), robot meshes once ~220 ms.

Limits: Rerun 0.22 has one sink per recording, so web mode cannot also save (use `record:=`); the web server keeps at most `server_memory_limit` and then drops the oldest data (raw depth at 5 Hz is the bulk; the live twin grows about 7 MB/s), static data included. Without the twin's periodic re-send, a browser opened after the buffer filled showed no robot, or the welcome page and "waiting for data" (2 GB backlog).

## Entity path layout
Defined once in `ctrl_weld.viz.scene` (constants `WORLD`, `ROBOT`, `CAGE`, ...). Timeline: `time` (seconds, sim/ROS time).

```
world                          ViewCoordinates RIGHT_HAND_Z_UP (world = robot base frame)
world/robot/<root>/<child>/... one entity per link, nested like the kinematic tree
    .../<link>                 Transform3D T_parent_link (static for fixed joints, per update for movable ones)
    .../<link>/visual_<i>      static Transform3D (visual origin) + Mesh3D (STL/OBJ/primitive)
    .../<link>/axes            optional static axis triad (RobotLogger(axes_links=...))
world/plan_ghost/...           second RobotLogger: planned pose, tinted blue, alpha 0.35 (not in the default view: streams panel, right-click, "Add to view")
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
world/cage/crossings_unknown   Points3D, purple rings on crossings with state UNKNOWN (live twin)
world/clearance                closest-point segment, orange below the threshold
world/gt/cage/...             sim ground-truth cage, same layout as world/cage (toggle: show_ground_truth)
world/gt/contacts              Points3D, sim contacts (magenta, label "body1|body2")
world/gt/contact_links         Points3D at the origins of robot links in contact
metrics/<name>                 Scalar series: found, total, s_per_crossing, clearance_m, crossings/{open,tied,welded}, crossings/unknown, gt/crossings/*, contacts, plan_duration_s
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
| Crossing state unknown (ring) | purple `(170, 80, 220)` |
| Sim contact | magenta `(255, 0, 200)` |

## Library use (what the ROS node does)
```python
from ctrl_weld.viz import scene, session
from ctrl_weld.viz.robot import RobotLogger
from ctrl_weld.urdf import UrdfModel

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
