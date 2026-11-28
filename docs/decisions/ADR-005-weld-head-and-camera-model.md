# ADR-005: Weld head and wrist camera model (frames, primitives, inertias)

## Status
Accepted — 2026-11-26

## Context
The robot, camera and weld head are unknown until the hackathon (ADR-003). Planning,
the MuJoCo sim and the Rerun twin still need one consistent cell model now: a TCP,
a camera optical frame, collision geometry with a safety margin, and inertials
(the ABB description has none, and MuJoCo needs them). On day 1 the nominal
values must be replaceable with measured ones by editing YAML only.

## Decision

### One cell model, generated from YAML
- `configs/robot/*.yaml`, `configs/camera/*.yaml`, `configs/weld_head/*.yaml` and
  `configs/cell/*.yaml` are loaded and validated by `ctrl_weld.hardware`.
- `ctrl_weld.description.build_cell_urdf()` turns them into xacro args for
  `ctrl_weld_description/urdf/cell.urdf.xacro` and runs xacro. The robot comes from
  the robot YAML (`description.package` + `xacro_file` + `macro`, called with
  `xacro:call`), so a new arm is one YAML file plus its description package.
- The ABB macro defines its links, so robot inertials cannot be added in xacro.
  `build_cell_urdf()` inserts them afterwards from `robot.sim.inertials`. Use
  `build_cell_urdf()` (or `make urdf`, or `view.launch.py`), not bare xacro, when
  you need dynamics. The xacro arg defaults equal the default configs (unit test).
- Frame `world`: on the table top, directly under the robot base centre, z up,
  x into the work area. The robot `mount` pose is given in `world`.

### Frames
| Frame | Convention |
|---|---|
| `tool0` (tool mount) | ROS-I / ABB tool0: origin on the flange face, +z out of the flange. The weld head and camera attach here. (`flange` is the same point with +x out.) |
| `weld_tcp` | Origin at the wire tip (contact point). **+z along the nozzle axis, pointing out of the nozzle toward the workpiece.** +x in the plane of the neck bend, perpendicular to z, on the side the neck bends toward. y = z × x (= tool0 y). |
| `camera_link` | realsense2_description body frame: x forward (optical axis), y left, z up. Its pose in `tool0` is the camera YAML `mount`. |
| `camera_color_frame` | `camera_link` + `optical.color_xyz` (colour sensor offset). |
| `camera_color_optical_frame` | REP-103 optical: z forward, x right, y down (rpy −π/2, 0, −π/2 from `camera_color_frame`). Colour and aligned depth images are in this frame; `CameraConfig.K` is its intrinsics. |
| MuJoCo `wrist_camera` | Attached to `camera_color_optical_frame` rotated 180° about x (MuJoCo cameras look along −z with +y up), `fovy` = colour vertical FOV. |

The weld head chain is `tool0 → weld_adapter → torch_body → torch_neck (lead, arc
of neck.bend_radius bending by the nozzle angle about y, straight part) →
torch_nozzle → weld_tcp`, plus `torch_cable_box` (+ hose stub), `torch_bracket`
(clamp bracket) and `camera_bracket` fixed to `tool0`. With a `tcp:` block (the
robot's tooldata) the TCP is authoritative and the torch body offset / length are
derived from it. `WeldHeadConfig.tcp_in_mount()` gives `tool0 → weld_tcp`
analytically; a test checks it against the URDF.

### Geometry: primitives with an inflation margin
- Visual = nominal cylinders and boxes (no meshes). Collision = the same primitives
  inflated by `collision.margin` (default 10 mm) on every radius / half-size,
  including the camera body.
- Exception: the nozzle collision cylinder is inflated toward the torch but only by
  `collision.nozzle_tip_margin` (default 0) past the nozzle tip, so the wire tip
  can reach a crossing. Planners must still allow nozzle contact with the target
  crossing during the final approach (MoveIt ACM / allowed-collision for that object).
- Margins are a safety feature: never reduce them to make a plan succeed (AGENTS.md rule 4).

### Inertia estimates
- Robot: total mass from ABB's nominal weight (28 kg for 5/0.95, 48 kg for 12/1.27),
  split over the links by judgement. COM = centre of each visual mesh bounding box;
  inertia = solid box of that bounding box. Good enough for a position-servoed sim
  with gravity compensation, not for torque control or payload identification.
- Weld head: solid cylinders / boxes with the YAML masses (computed in xacro from the
  nominal dimensions). Camera: solid box with the datasheet mass.
- MuJoCo: `balanceinertia` on, joint armature/damping and position servo gains
  (`kp`, `kv`) from the robot YAML, gravity compensation on all moving bodies
  (the real controller compensates gravity too).

### Camera models
Presets `d405` (default), `d435i`, `zivid2_plus_m60`, from datasheets (cited in each
YAML). Intrinsics default to square pixels from the horizontal FOV with a centred
principal point; explicit `fx, fy, cx, cy` override them. Axial depth noise is
`sigma(z) = a + b z^2`; for stereo cameras `b = subpixel / (fx * baseline)` with
subpixel ≈ 0.08 px (Intel depth-tuning white paper). Edge (dropout, flying pixels),
random and thin-structure dropout parameters are assumptions to tune against real
captures. The Zivid precision value is an assumption (datasheet not checked).

## Day-1 procedure (replace nominal with measured)
1. **Weld head dimensions**: measure adapter, body, neck angle/length, nozzle,
   stick-out, cable box; copy `configs/weld_head/dummy_torch.yaml` to
   `configs/weld_head/<real>.yaml` and edit. Weigh the head; put the masses in.
2. **TCP**: teach the TCP on the FlexPendant with the 4-point method (plus TCP&Z for
   the torch axis). Compare the result with `WeldHeadConfig.tcp_in_mount()`
   (`python -c "from ctrl_weld.hardware import load_weld_head_config as l; print(l('<real>').tcp_in_mount())"`).
   If they differ by more than ~1 mm / 1°, adjust `neck.angle_deg`, `neck.length`
   and `wire_stickout` until they match (the angle follows from the TCP x offset).
   Also set the controller's tooldata/load from the measured mass and COM.
3. **Hand-eye**: calibrate the camera (eye-in-hand). The result is
   `tool0 → camera_color_optical_frame`; convert it with
   `ctrl_weld.hardware.camera_link_pose_from_optical(T, color_offset)` and write
   `mount.xyz` / `mount.rpy` into the camera YAML.
4. **Intrinsics**: copy `fx, fy, cx, cy` from the driver's `camera_info` into the
   camera YAML (`color:`), at the resolution you stream.
5. **Noise**: capture a flat plate at 3–4 distances, fit `a` and `b` of sigma(z).

## What to verify
- Description kinematics vs the real robot: same joint values → same tool0 pose on
  the FlexPendant and in our FK (the CRB 15000-5/0.95 description is an early CAD
  conversion). Joint limits vs the ABB datasheet.
- Home pose is collision-free with the real head and camera, and the camera sees the
  work area at a depth inside its optimal range.
- The camera bracket in the weld-head YAML fits the chosen camera mount (it is sized
  for the D405).
- Payload: weld head + camera mass and COM are within the robot's load diagram.

## Consequences
- All consumers (MoveIt, sim, twin, RAPID export) share one TCP and one optical-frame
  convention, generated from YAML.
- Dynamics in the sim are approximate; position tracking is good because servos and
  gravity compensation dominate. Do not use the sim to judge torque limits.
