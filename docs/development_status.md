# Worker workflow: what is real, what is a stand-in, where to plug in

Status: 2026-11-28, branch `feature/ifc-job`. For developers picking up a piece of the worker workflow (Phase 8). Background: [`worker_workflow.md`](worker_workflow.md) (the process), [`web_ui.md`](web_ui.md) (the UI), [`cage_localization_plan.md`](cage_localization_plan.md) (localization M0–M6), [`PLAN.md`](../PLAN.md) P6 (weld poses and MoveIt).

`make ui-sim` runs the whole flow on the MuJoCo sim today: load IFC → plan → Localize → Start → weld each crossing → hand over → mark tied. Three steps in it are **stand-ins** that only work in the sim. They are marked as such in the code and in the logs. This page lists them, the interface each real module has to implement, and what is still missing.

## 1. Overview

| Step | Today (stand-in) | Real module (to develop) | Plug-in point |
|---|---|---|---|
| **Localize** the cage | Sim ground truth (`/sim/gt/cage`), node parameter `localizer: sim_gt`. Refused unless `/clock` is published. Exception to AGENTS.md rule 3, test only | Cage localization M1–M4: survey scan → registration to the IFC model → `T_world_cage` | `Cell.localize()` → `RobotIO.cage_pose()`; node parameter `localizer` |
| **Look** at each crossing (refine) | Returns the model point moved by the pose. No camera, so `not_found` and `gap` never happen | Move to a look pose, capture, fit the two bars, measure the crossing point and the gap | `Cell.refine(Target) -> Refined \| None` |
| **Plan** the weld motion | `WeldMotionPlanner`: torch 30° tilted, numerical IK, 4 joint-space knots (above → weld → dwell → above). **No collision checking** | MoveIt: free-space move to the approach pose, Pilz LIN approach and retract, collision checked against the cage | `Cell.plan(Target, point) -> plan \| None` |
| **Execute** | `FollowJointTrajectory` goal with the knots; the sim's contact abort is the only guard | Execute the MoveIt trajectory (same FJT action on sim and real) | `Cell.execute(plan, dwell) -> ExecResult` |
| **Recover** after a contact | Joint move back to the last approach pose, else home | MoveIt retreat (LIN back along the torch axis, then a free-space move) | `Cell.recover() -> ExecResult` |
| **Move robot** (nothing reachable from here) | State `move_robot`; the workers move the robot, then press **Localize** again. The sim cannot move the robot base | Sim: move the base to a second preset pose from the cell config (worker_workflow.md §7). Real: same flow | Executor state + `Cell.localize()` |
| **Re-localize after a bump** | Not built | Living pose: detect a consistent shift during refine, state `relocalizing` (worker_workflow.md §3, web_ui.md §6) | Executor (new state) + `Cell.localize()` |
| Reach check before Start | Built: `checking_reach` after every Localize, `Cell.check_reach(target, seed)`; with the stand-in IK about 0.7 s per crossing (46 s for ST1000 top, scenario A) and **reach only, no collisions** | With MoveIt: collision-aware IK of the weld and approach pose against the planning scene; paths are still planned at run time | `Cell.check_reach()` |
| Crossing ordering | Nearest planned crossing to the TCP | P6: joint-space nearest neighbour + 2-opt | `Executor._next_target()` |
| Region selection | API takes `region` ids; no UI for it | Draw a box in the 3D view | `POST /api/start {"region": [...]}` |

Everything outside these rows is real and unit-tested: IFC import/export, the tie/weld split (scenarios A–D), the job file, the executor state machine, the web UI (3D view of the IFC, progress, list, mark tied / mark all tied, EN/DE).

## 2. The interface: `Cell`

The executor (`python/ctrl_weld/job/executor.py`, pure Python, no ROS) talks to the robot, camera and localization only through this protocol:

```python
class Cell(Protocol):
    def localize(self) -> NDArray: ...                    # T_world_cage (4x4), raise on failure
    def refine(self, t: Target) -> Refined | None: ...     # None -> skipped "not_found"; gap > limit -> "gap"
    def plan(self, t: Target, point: NDArray) -> Any | None: ...  # None -> out of reach (stays planned)
    def execute(self, plan: Any, dwell: float) -> ExecResult: ... # approach, dwell, retract
    def recover(self) -> ExecResult: ...                   # back off after contact / failure
    def cancel(self) -> None: ...                          # Stop button, any thread
    def tcp_position(self) -> NDArray: ...                 # [m] world, for ordering
```

- `Target`: crossing id, model point, normal, the two bar directions and the upper bar radius, all in the **world** frame (model moved by the current `T_world_cage`).
- The plan object is opaque to the executor. A MoveIt cell can return a `RobotTrajectory`, a list of segments, or anything else that its own `execute()` understands.
- `ExecResult(ok, cancelled, contact, message)`: `contact` or a failure skips the crossing as `unreachable` and calls `recover()`. If recovery fails, the job goes to `error`.

Implementations today:

| Class | Where | Used by |
|---|---|---|
| `FakeCell` | `ctrl_weld/job/executor.py` | unit tests, `make ui-fake` |
| `MotionCell` | `ctrl_weld/job/motion_cell.py` | `make ui-sim` (with the node as its `RobotIO`) |

`MotionCell` delegates ROS I/O to a small `RobotIO` protocol (`joint_positions`, `run(knots)`, `cancel`, `cage_pose`) that `ctrl_weld_job/job_node` implements. The node is wired to `MotionCell` directly (`node.py`, `self.cell = MotionCell(...)`); the only selectable stand-in is `localizer`, and it accepts only `sim_gt`.

## 3. Localization (M1–M4)

**What the codebase has:** the seam (`Cell.localize`, `RobotIO.cage_pose`, node parameter `localizer`), the job's pose history (`Job.set_pose`, saved in the job file), the UI button and states (`localizing`, `ready`).

**To do:**
1. A localization node or service that returns `T_world_cage` from camera data only (rule 3: never `/sim/gt/*`). The plan is in `cage_localization_plan.md` (M1 registration, M4 `localize_node` and `make loc-smoke`).
2. A new `localizer` value in `job_node` (for example `localizer: vision`) that calls it from `cage_pose()`. Keep `sim_gt` for UI tests only.
3. Refine at each crossing (`Cell.refine`): move to a look pose, capture, fit, return `Refined(point, gap)`. The executor already handles `None` (not found) and `gap > gap_limit` (configs/job/default.yaml).
4. Living pose and `relocalizing`: not in the executor yet.

## 4. Motion planning with MoveIt: is the codebase ready?

**Partly.** The architecture leaves room for it, but nothing calls MoveIt yet.

Ready:
- **Executor seam:** `Cell.plan` / `execute` / `recover` hide the motion completely; the plan object is opaque. A `MoveItCell` can replace `MotionCell` without touching the executor, the UI or the job file.
- **MoveIt config:** `ros2_ws/src/ctrl_weld_moveit_config` (generated by `make moveit-config` from the robot YAML): group `manipulator` = `base → weld_tcp`, pick_ik, OMPL, **Pilz** (LIN for straight approach/retract) with Cartesian limits from the robot YAML, joint limits at the robot's velocity scaling, FJT controller.
- **Packages in the image:** `ros-jazzy-moveit`, `ros-jazzy-moveit-py`, `ros-jazzy-pick-ik` (docs/VERSIONS.md).
- **Launch:** `ctrl_weld_moveit_config/launch/move_group.launch.py` (sim time by default) and `make real REAL_ARGS="moveit:=true"` (move_group + RViz MotionPlanning, joints capped at `real.max_joint_*`).
- **Same robot boundary on sim and real:** `/joint_states` + `FollowJointTrajectory` (PLAN.md design decisions), so a trajectory that MoveIt plans runs unchanged on both.
- **Weld pose:** `ctrl_weld.planning.weld_pose.weld_pose()` builds the torch pose (approach axis, standoff, free yaw); it can be the MoveIt goal as is. `offset_along_axis()` gives the approach pose.

Missing (in order):
1. **The cage is not in the planning scene.** MoveIt today knows the robot, torch, camera and stand only (docs/real_robot.md, step 7), so it would plan straight through the bars. Needed: publish the cage bars as collision objects (cylinders along each bar segment, radius + margin) at the localized pose, from the IFC model (and later the as-built bars, cage_localization_plan.md). The geometry is already in `Cage.bars`; `ui.backend.cage_geometry()` shows how to walk it. Exclude a small zone around the target crossing for the last millimetres of the approach, or plan the LIN with the torch tip allowed to touch.
2. **No MoveIt client anywhere.** Nothing sends a `MoveGroup` goal, a Pilz `MotionSequenceRequest` or calls `GetCartesianPath`. Write it in `ctrl_weld_job` (ROS side) behind a pure-Python `MoveItCell`. Sketch per crossing: (a) free-space plan (OMPL) to the approach pose, trying the yaw candidates as `weld_pose` does; (b) Pilz LIN to the weld pose; (c) Pilz LIN back. Return `None` from `plan()` when no yaw gives a collision-free plan (counts as out of reach).
3. **move_group is not launched with the sim or `ui-sim`.** `sim.launch.py` and `ui_sim.launch.py` have no `moveit` argument; add one (include `move_group.launch.py`, sim time) so the job node can use it.
4. **A switch in the node:** a parameter such as `motion: joint | moveit` choosing `MotionCell` or `MoveItCell`, like `localizer`. Keep the joint stand-in for UI tests.
5. **The MoveIt config is generated for `cell: default`** (`generated.yaml`). `ui-sim` uses `test_stand_short`. Check that the stand and sawhorse links of the test stand appear in the scene (the URDF comes from the launch's `cell` argument) and regenerate the SRDF if its disabled-collision pairs must cover them. `make moveit-config` has no `CELL=` yet.
6. **Recover** must also go through MoveIt (retreat along the torch axis), otherwise it can drive into the cage like the stand-in does (see §5).

Rule 4 applies unchanged: no lowering of collision margins, limits or speed caps to make a crossing reachable. A crossing MoveIt cannot reach safely is reported as out of reach, then handed to the workers.

## 5. Known issues of the stand-ins

- **Contact on approach with the joint-space stand-in.** On 2026-11-28 a `ui-sim` run (ST1000 top, scenario A, `test_stand_short`) touched bar 21 with the torch nozzle on the first crossing; recovery (joint move back) also failed with the nozzle in contact, so the job went to `error`. Earlier runs had 0 contacts. The joint-space knots are not straight lines and nothing checks collisions: this is exactly what §4 replaces.
- `localizer: sim_gt` gives a perfect pose, so the refine and re-localization paths are untested in the sim.
- The sim cannot move the robot base, so `move_robot` ends the demo in the sim: the remaining crossings are handed over to the workers.
- **Faces of a non-cuboid cage** (test cage `assets/cages/STEP.ifc`, `configs/cage/step_ifc.yaml`, `make ifc-step`): the top steps up 0.3 m half way. The UI finds all 385 crossings on four faces: `top` (high, 88), `top#2` (low, 88), `bottom` (176) and the riser `-x` (33). The load dialog's "Top face only" sends `faces=top`, which keeps **only the high top**; the low top and the riser become untouched. Open: should "top" mean every upward face (`top`, `top#2`, …), or should the dialog list the faces to choose from?
- Fixed 2026-11-28: crossing normals were oriented "away from the cage centre", which flips them on concave faces (the riser pointed into the high block, so the torch would have approached from inside). The importer now takes the side with no bars in front of the crossing (`importer.free_side`); ST1000 is unchanged.

## 6. Where each item is documented

| Item | Documented in |
|---|---|
| Stand-ins for localize / look / motion | `web_ui.md` §13 table, this page |
| Localization plan and milestones | `cage_localization_plan.md` (M0–M6) |
| MoveIt motion per crossing (free space + Pilz LIN) | `PLAN.md` P6 (one line), this page §4 |
| Cage missing from the MoveIt planning scene | `real_robot.md` step 7, `cage_localization_plan.md` (collision scene), this page §4 |
| Living pose, `relocalizing`, move robot | `worker_workflow.md` §3 and §7, `web_ui.md` §6 |
| How to plug a MoveIt cell into the executor | this page §2 and §4 (nowhere else) |
