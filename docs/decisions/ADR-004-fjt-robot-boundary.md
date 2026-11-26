# ADR-004: Sim and real share one robot boundary (joint_states + FollowJointTrajectory)

## Status
Accepted — 2026-11-26

## Context
We will develop against MuJoCo before we have the robot, and the base repo may bring its own driver. `abb_ros2` exposes the arm through ros2_control's `joint_trajectory_controller`.

## Decision
The robot boundary is `/joint_states` (`sensor_msgs/JointState`) plus the `control_msgs/action/FollowJointTrajectory` action at `/joint_trajectory_controller/follow_joint_trajectory` (names in `configs/topics.yaml`). The MuJoCo sim node implements exactly this. MoveIt and our executor only ever talk to this boundary. A RAPID-export fallback (Phase 7) consumes the same planned trajectories offline.

## Consequences
- Switching sim ↔ real is a launch argument and a remap, not a code change.
- Camera topics likewise follow `realsense2_camera` names in both sim and real.
