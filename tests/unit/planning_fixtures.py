"""Small synthetic 6R arm with a primitive tool for planning tests (no ROS/xacro)."""

from __future__ import annotations

import numpy as np
from ctrl_weld.cage.model import Bar, Crossing, CrossingState

JOINTS = ("j1", "j2", "j3", "j4", "j5", "j6")

# Elbow arm: shoulder 0.3 m up, 0.4 m upper arm and forearm (along x at q = 0),
# spherical wrist, tool0 z along the forearm. The tool: a nozzle cylinder
# (r 0.01 m) from tool0 to 0.1 m, TCP at 0.12 m, plus a side box (camera).
ARM_URDF = """<?xml version="1.0"?>
<robot name="arm">
  <link name="world"/>
  <link name="base_link"/>
  <link name="l1"/><link name="l2"/><link name="l3"/>
  <link name="l4"/><link name="l5"/><link name="l6"/>
  <link name="tool0"/>
  <link name="nozzle">
    <collision><origin xyz="0 0 0.05" rpy="0 0 0"/>
      <geometry><cylinder radius="0.01" length="0.1"/></geometry></collision>
  </link>
  <link name="cam">
    <collision><geometry><box size="0.02 0.04 0.02"/></geometry></collision>
  </link>
  <link name="weld_tcp"/>
  <joint name="mount" type="fixed"><parent link="world"/><child link="base_link"/></joint>
  <joint name="j1" type="revolute"><parent link="base_link"/><child link="l1"/>
    <origin xyz="0 0 0.3"/><axis xyz="0 0 1"/>
    <limit lower="-3.1" upper="3.1" velocity="2.0" effort="1"/></joint>
  <joint name="j2" type="revolute"><parent link="l1"/><child link="l2"/>
    <axis xyz="0 1 0"/><limit lower="-2.5" upper="2.5" velocity="2.0" effort="1"/></joint>
  <joint name="j3" type="revolute"><parent link="l2"/><child link="l3"/>
    <origin xyz="0.4 0 0"/><axis xyz="0 1 0"/>
    <limit lower="-2.8" upper="2.8" velocity="2.0" effort="1"/></joint>
  <joint name="j4" type="revolute"><parent link="l3"/><child link="l4"/>
    <origin xyz="0.4 0 0"/><axis xyz="1 0 0"/>
    <limit lower="-3.1" upper="3.1" velocity="4.0" effort="1"/></joint>
  <joint name="j5" type="revolute"><parent link="l4"/><child link="l5"/>
    <axis xyz="0 1 0"/><limit lower="-2.2" upper="2.2" velocity="4.0" effort="1"/></joint>
  <joint name="j6" type="revolute"><parent link="l5"/><child link="l6"/>
    <axis xyz="1 0 0"/><limit lower="-3.1" upper="3.1" velocity="4.0" effort="1"/></joint>
  <joint name="flange" type="fixed"><parent link="l6"/><child link="tool0"/>
    <origin xyz="0.05 0 0" rpy="0 1.5707963267948966 0"/></joint>
  <joint name="nozzle_joint" type="fixed"><parent link="tool0"/><child link="nozzle"/></joint>
  <joint name="cam_joint" type="fixed"><parent link="tool0"/><child link="cam"/>
    <origin xyz="0 0.04 0.02"/></joint>
  <joint name="tcp_joint" type="fixed"><parent link="nozzle"/><child link="weld_tcp"/>
    <origin xyz="0 0 0.12"/></joint>
</robot>
"""

# Elbow-up seed with the tool pointing about straight down.
Q_HOME = np.array([0.0, -0.5, 1.6, 0.0, 0.47, 0.0])


def flat_cross(
    center=(0.55, 0.0, 0.10), r: float = 0.005, state=CrossingState.OPEN, cid: int = 0
) -> tuple[list[Bar], Crossing]:
    """Two bars crossing at ``center`` (bar a on top, along x; bar b along y)."""
    c = np.asarray(center, dtype=float)
    a = Bar(2 * cid, [c + [-0.15, 0, r], c + [0.15, 0, r]], r)
    b = Bar(2 * cid + 1, [c + [0, -0.15, -r], c + [0, 0.15, -r]], r)
    x = Crossing(cid, (a.id, b.id), c, [1, 0, 0], [0, 1, 0], [0, 0, 1], state)
    return [a, b], x
