# ADR-006: Real robot is the CRB 15000-12/1.27, driven by abb_ros2 over EGM only

## Status
Accepted — 2026-11-27

## Context
On site the robot was confirmed as an ABB GoFa **CRB 15000-12/1.27** (OmniCore controller). ADR-003 defaulted to the 5/0.95 and kept both configs. We need ROS 2 + MoveIt control of the real arm through the boundary from ADR-004.

`PickNikRobotics/abb_ros2` provides `abb_hardware_interface`, a ros2_control system plugin built on `abb_libegm` (EGM: UDP + protobuf joint streaming) and `abb_librws` (RWS). By default it asks the controller over RWS which axes it has. `abb_librws` targets RWS 1.0 (IRC5), while OmniCore runs RWS 2.0 (HTTPS). The plugin also has `configure_via_rws=false`, which builds the axis description from the joints in the `<ros2_control>` block and uses EGM only. It is not released for Jazzy, but builds on Jazzy from the pinned sources (deprecation warning only). Its sample RAPID module moves the robot to a fixed home pose at v200 before EGM starts.

## Decision
- Only `configs/robot/gofa_crb15000_12_127.yaml` is kept; it is the default everywhere. The 5/0.95 config is deleted (git history keeps it). A `real:` section holds the EGM port, RWS address and controller rate.
- The image builds `abb_libegm`, `abb_librws`, `abb_egm_rws_managers` and `abb_hardware_interface` (only that package from abb_ros2) from pinned commits into `/opt/abb_ws` (`docs/VERSIONS.md`).
- `real.launch.py` (requires `robot:=real`) runs `ros2_control_node` with the cell URDF plus a generated `<ros2_control>` block (`ctrl_weld.robot.ros2_control`, `configure_via_rws=false`), `joint_state_broadcaster`, `joint_trajectory_controller` and `robot_state_publisher`. `hardware:=mock` swaps in `mock_components/GenericSystem`.
- Our own RAPID module `ctrl_weld_bringup/rapid/CtrlWeldEGM.mod`: no home move, `\MaxSpeedDeviation` 20 deg/s, restart on communication loss.
- `ctrl_weld.robot.egm_fake` (pure Python, vendored `egm.proto`, Python protobuf 4.21.12) plays the controller side, so the full real stack is testable without the robot.
- RAPID program export stays the fallback if EGM is not available.

## Consequences
- The real robot needs the RobotWare option "Externally Guided Motion" and a Transmission Protocol entry `ROB_1` (UDPUC, remote = ROS PC, port 6511). RobotStudio or the FlexPendant is needed once to set this up and load the RAPID module; nothing at run time.
- RWS is not used for streaming. Starting RAPID / motors on is done on the FlexPendant (or later via RWS 2.0 if needed).
- Speed limits: MoveIt scaling, `jog_joint` caps, the RAPID `\MaxSpeedDeviation` and the GoFa safety controller. `joint_trajectory_controller` aborts goals on > 0.1 rad tracking error.
- Paused Phase 6 branches that reference `gofa_crb15000_5_95` must switch to the 12/1.27 when merged; cage placement was tuned for 0.95 m reach and should be rechecked.
