"""MuJoCo simulation helpers (no ROS imports).

- ``robot_mjcf``: cell URDF -> MuJoCo spec/model with servos, TCP/camera sites
  and the wrist camera.
- ``scene``: full cell scene (lights, materials, exact-K wrist camera, static
  cage geoms with ground-truth labels).
- ``camera``: RGB + aligned 16UC1 depth [mm] render with the camera noise model.
- ``trajectory``: FollowJointTrajectory goal validation and interpolation.
- ``runner``: stepping, trajectory execution, contact monitor, poses.
"""
