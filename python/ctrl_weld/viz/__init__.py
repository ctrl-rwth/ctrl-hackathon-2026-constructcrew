"""Rerun 0.22 digital twin: URDF robot, cage, crossings, camera, plans, metrics.

- ``urdf``: URDF parser + forward kinematics (no ROS imports).
- ``robot``: ``RobotLogger`` (static meshes once, per-link transforms per update).
- ``scene``: entity paths, colour palette and logging helpers for everything else.
- ``session``: recording start (web / spawn / save / connect) + default blueprint.
- ``demo``: offline demo, ``python -m ctrl_weld.viz.demo --mode save:data/x.rrd``.

See ``docs/twin.md``.
"""
