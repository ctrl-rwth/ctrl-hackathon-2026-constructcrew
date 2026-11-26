# ADR-001: Docker image holds dependencies only; code is built at runtime

## Status
Accepted — 2026-11-26

## Context
The team works Docker-only (no host ROS). Several agents and people will work in parallel git worktrees under `.worktrees/`. Baking the colcon workspace into the image (the `ctrl_insulation` pattern) ties the image to one checkout and forces rebuilds for every code change.

## Decision
- `docker/ros2.Dockerfile` installs apt/pip dependencies and the ABB description underlay only. No repo code is copied in.
- The checkout is bind-mounted at `/ws`; `make build` runs colcon into `ros2_ws/{build,install,log}` of that checkout. The entrypoint sources it if present.
- The container runs as the host UID (`HOST_UID`/`HOST_GID` from the Makefile) so build output is not root-owned.
- `COMPOSE_PROJECT_NAME` is derived from the checkout directory, and `ROS_DOMAIN_ID` is overridable, so worktrees can run side by side on host networking.

## Consequences
- One image (`ctrl-weld/ros2:jazzy`) serves every worktree; only dependency changes need `make setup`.
- A fresh checkout must run `make build` before ROS launch targets.
