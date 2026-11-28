# ADR-003: Robot and camera as config: GoFa CRB 15000-12/1.27 + RealSense D405

## Status
Accepted — 2026-11-26

## Context
The challenge names an "ABB 6DOF cobot" and a "wrist mounted 3D camera". The cell has an ABB GoFa CRB 15000-12/1.27 and an Intel RealSense D405. `ros-industrial/abb` (ros2 branch) has a CRB 15000-12/1.27 description, but as catkin packages. `abb_ros2` (ros2_control driver over EGM + RWS) ships robot-specific configs only for the IRB 1200.

## Decision
- `configs/robot/<name>.yaml` selects description package, xacro file/args, joint names, base/flange/TCP frames and controller names: `gofa_crb15000_12_127` (ADR-006).
- The ros-industrial description is cloned at a pinned commit in the image and wrapped as ament data packages (`docker/ament_wrap.sh`), so `$(find abb_resources)` and `package://abb_crb15000_support/...` resolve.
- `configs/camera/d405.yaml` holds resolution, intrinsics, depth range (7–50 cm), noise model and mount offset of the D405.
- The weld head is our own parametric xacro attached to the flange.

## Consequences
- Robot and camera details live in YAML, not in code.
- The description kinematics must be checked against the real robot on day 1.
