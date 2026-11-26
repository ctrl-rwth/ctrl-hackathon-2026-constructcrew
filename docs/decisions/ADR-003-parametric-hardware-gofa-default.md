# ADR-003: Parametric robot and camera; GoFa CRB 15000 + RealSense D405 as defaults

## Status
Accepted — 2026-11-26

## Context
The challenge names an "ABB 6DOF cobot" and a "wrist mounted 3D camera" without models. ABB's 6-axis cobots are the GoFa CRB 15000 family (5/0.95, 10/1.52, 12/1.27) and the SWIFTI CRB 1100/1300. `ros-industrial/abb` (ros2 branch) has a CRB 15000 description (5/0.95 and 12/1.27), but as catkin packages. `abb_ros2` (ros2_control driver over EGM + RWS) ships robot-specific configs only for the IRB 1200.

## Decision
- `configs/robot/<name>.yaml` selects description package, xacro file/args, joint names, base/flange/TCP frames and controller names. Default: `gofa_crb15000_5_95`.
- The ros-industrial description is cloned at a pinned commit in the image and wrapped as ament data packages (`docker/ament_wrap.sh`), so `$(find abb_resources)` and `package://abb_crb15000_support/...` resolve.
- `configs/camera/<name>.yaml` holds resolution, intrinsics, depth range, noise model and mount offset. Presets: `d405` (default, 7–50 cm), `d435i`, `zivid2_plus_m60`.
- The weld head is our own parametric xacro attached to the flange.

## Consequences
- A different arm is one new robot YAML plus its description package. A different camera is one YAML.
- The CRB 15000-5/0.95 description is an early CAD conversion; kinematics must be checked against the real robot on day 1.
