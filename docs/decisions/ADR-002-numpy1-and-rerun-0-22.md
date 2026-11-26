# ADR-002: Keep numpy 1.26.4; pin Rerun 0.22.1

## Status
Accepted — 2026-11-26

## Context
ROS 2 Jazzy ships numpy 1.26.4 (apt). Generated ROS message C extensions are compiled against numpy 1.x and fail to import under numpy 2 (lesson from `ctrl_insulation`). Rerun SDK 0.23 and later require `numpy>=2`; 0.22.1 (2025-02) is the last release accepting numpy 1.23+. Rerun's built-in URDF loader arrived after 0.22.

## Decision
- The single venv keeps `numpy==1.26.4`. All other Python pins must be compatible (e.g. OpenCV 4.10, not 4.12).
- Use `rerun-sdk==0.22.1`. The robot model is logged by our own small URDF → mesh + forward-kinematics logger in `ctrl_weld.viz` (STL meshes via `Asset3D`/`Mesh3D`, per-link `Transform3D`).

## Alternatives considered
- Separate numpy-2 venv for the viz node: its ROS message imports would hit the same ABI problem.
- A Rust bridge (Rewire) streaming ROS topics to a newer Rerun: avoids Python, but our custom entities (bars, crossings, plans) still need SDK logging. Revisit if 0.22 becomes limiting.

## Consequences
- Rerun API usage must target 0.22 (check docs for that version; names changed later).
- When the base repo moves to a numpy-2 ROS distro, revisit both pins together.
