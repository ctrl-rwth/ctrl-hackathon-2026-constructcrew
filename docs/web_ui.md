# Web UI plan (worker workflow, Phase 8 step 4)

Status: plan (2026-11-28); a first version runs in the sim with stand-ins for vision and planning, see **§13** for what is built and where it differs from this plan. Part of [`worker_workflow.md`](worker_workflow.md) §5 and Phase 8 in [`PLAN.md`](../PLAN.md). It builds on the job file (`ctrl_weld.job`) and the job view (`ctrl_weld.viz.job_view`, `make job-view`), which exist. Units: mm and s in prose and on screen, m and s in code and config.

## 1. Purpose and scope
One web page that takes a worker through a job: load the cage's IFC, see the tie/weld split, localize, weld, and tie what the robot could not do. It is a demo UI: it runs **locally on the cell PC**, in a desktop browser (Chrome or Firefox) at `http://localhost:8080`, usually shown on a projector. There is no tablet and no second device. It shows the robot, the camera and the progress the whole time.

In scope: the screens, the server, its API, the ROS interfaces it needs, and the fake backend for development. Out of scope: the executor's logic (W3), localization (`cage_localization_plan.md`) and the weld pose planner (Phase 6). The UI only calls them.

The UI is **not a safety system** (§9). It never moves the robot by itself and never weakens a limit.

## 2. Users and devices
One device: the cell PC, with a mouse and keyboard, a desktop screen of at least 1280 × 800, and often a projector. One person drives it (the operator, who also holds the FlexPendant). In the demo story the same page stands for both roles:

| Role in the story | Uses the page for |
|---|---|
| Operator | Load the job, localize, start / pause / stop, watch robot and camera |
| Worker | See which crossings to tie, mark them tied (clicked by the operator in the demo) |
| Audience | 3D twin and progress, on the projector |

Languages: English by default, German switchable at any time (§8).

## 3. Architecture
```
 Browser on the cell PC (localhost)
   ├── index.html + app.js  ──HTTP/JSON──►  ui server (FastAPI, uvicorn)     port 8080
   │        ▲                 ◄──SSE────   │  python/ctrl_weld/ui  (pure, no ROS)
   │        │ <img> MJPEG     ◄──────────   │      app factory + Backend protocol
   └── view3d.js (canvas) ◄── /api/geometry │
                                            ▼
                         Backend: FakeBackend (UI0–UI2)  |  RosBackend (ctrl_weld_ui node)
                                                              │ rclpy
              ┌───────────────────────────────────────────────┼─────────────────────────────┐
              ▼                       ▼                        ▼                             ▼
        executor node (W3)      twin_node (Rerun)      /camera/color/image_raw      /joint_states, RWS (read-only)
        owns the job file       job layer from         (D405 or sim)                controller + gate state
        services/actions        /ctrl_weld/job_state
```

Design rules:
- **One writer for the job file.** The executor node owns `data/jobs/<name>.json`. The UI never writes the job file itself: it sends commands (load, mark tied, run, …) and shows what the executor publishes. This gives a single source of truth and no races between the UI and the robot loop. Before W3 exists, `FakeBackend` owns the job and simulates the executor.
- **Pure core, thin node** (AGENTS.md rule 2). The FastAPI app, request validation, translations and the fake backend live in `python/ctrl_weld/ui/` and are unit-tested without ROS. The ROS package only implements the `Backend` protocol with rclpy.
- **The UI has its own 3D view of the IFC model** (changed 2026-11-28, was the embedded Rerun twin). `static/view3d.js` draws the loaded cage's bars and crossings from `GET /api/geometry` (cage frame, straight from the import, not from the sim) with a canvas, no library, and colours each crossing by its job status. The Rerun twin still exists for debugging on its own page (`make ui-sim TWIN=1`), but the UI no longer embeds it: the iframe was fragile and the twin shows the sim, not the plan.
- **No build step.** Plain HTML, CSS and one ES module. No npm and no framework, so the Docker image stays as it is apart from two pip packages.

## 4. Repo layout
| Path | Content |
|---|---|
| `python/ctrl_weld/ui/__init__.py` | |
| `python/ctrl_weld/ui/backend.py` | `Backend` protocol (§6) and the data classes sent to the browser: `RobotStatus`, `JobView`, `Event` |
| `python/ctrl_weld/ui/fake.py` | `FakeBackend`: owns a `Job`, simulates localize (2 s), welding (one crossing every `fake_s_per_crossing`, some skipped with a seeded reason), a fake camera frame and a fake robot state |
| `python/ctrl_weld/ui/app.py` | `create_app(backend, cfg) -> FastAPI`: REST routes, SSE stream, MJPEG route, static files, i18n route |
| `python/ctrl_weld/ui/i18n/en.json`, `de.json` | All labels. A test checks that both files have the same keys |
| `python/ctrl_weld/ui/static/index.html`, `app.js`, `style.css` | The page (§5) |
| `python/ctrl_weld/ui/__main__.py` | `python -m ctrl_weld.ui --fake` (no ROS) |
| `ros2_ws/src/ctrl_weld_ui/` | ament_python package: `RosBackend` (rclpy, runs in a background thread) and `ui_node`. Installed as a plain `#!/usr/bin/env python3` script via `data_files` (AGENTS.md, venv packages) |
| `ros2_ws/src/ctrl_weld_bringup/launch/ui.launch.py` | ui_node + twin; included by `sim.launch.py` and `real.launch.py` with `ui:=true` |
| `configs/ui/default.yaml` | Host (`127.0.0.1`) and port (8080), camera frame rate and size, language default, fake-backend timings |
| `configs/topics.yaml` | New `ui:` and `job:` names (§7) |
| `tests/unit/test_ui_*.py` | API, fake backend, i18n, state rules |
| `Makefile` | `make ui-fake` (no ROS), `make ui` (ROS backend, sim or real) |
| `docker/ros2.Dockerfile`, `docs/VERSIONS.md` | `fastapi`, `uvicorn` pinned, in their own layer like ifcopenshell. Needs an ADR (rule 6) |

## 5. Screens
One page, no navigation, laid out for a desktop browser (at least 1280 × 800; it also has to read well on a projector, so text is at least 16 px and the status colours are the twin's).

```
┌────────────────────────────────────────────────────────────────────────────────┐
│ ST1000_demo · scenario A · top      ROBOT ● ready  AUTO 100%  motors on   [EN|DE] │  status bar
├──────────────────────────────────────────────┬─────────────────────────────────┤
│                                              │  Camera (D405 colour, 5 fps)    │
│        3D view of the IFC cage               │  ┌───────────────────────────┐  │
│   cage: red = robot welds, orange = tie,     │  │                           │  │
│   grey = untouched, green = welded           │  └───────────────────────────┘  │
│                                              │  Progress  ███████░░░  41 / 68  │
│                                              │  welded 41 · to tie 55 · …      │
├──────────────────────────────────────────────┴─────────────────────────────────┤
│ [Load IFC] [Localize] [▶ Start] [⏸ Pause] [■ Stop] [Select region]   now: c143 look │  action bar
├────────────────────────────────────────────────────────────────────────────────┤
│ Crossings  [all|to tie|skipped|welded]   c88 top (3,5) gap 2.4 mm  [Mark tied]  │  list
└────────────────────────────────────────────────────────────────────────────────┘
```

**Status bar:** job name, scenario and faces; robot connection (`ready`, `moving`, `paused`, `error`, `offline`); controller mode, speed override and motor state from RWS (read-only); the current action; the language switch.

**3D view:** the cage from the IFC model with every crossing drawn as a dot in its status colour; the current crossing has a double ring, crossings out of reach a dark outline. Drag rotates, right drag (or shift + drag) pans, the wheel zooms, double click or *Reset view* goes back to the default view from the robot side; *Top* looks straight down. Hovering a crossing shows id, face, (i, j), status and reason; clicking it selects it in the list, and clicking a row selects it in 3D. After *Localize*, the robot base is drawn as a square (world origin in the cage frame).

**Camera:** D405 colour image as MJPEG, scaled to 640 px wide, 5 fps by default (`configs/ui/default.yaml`). During "look" at a crossing, the detected crossing is drawn on the frame (UI4).

**Progress:** counts by status (`Job.report()`), a bar for the robot's share, the robot's s/crossing, and the estimated time left (remaining planned × s/crossing).

**Crossing list:** filters *to tie* (default), *skipped* (tie_hand with a robot reason), *welded*, *all*. A row shows id, face, grid position, status and reason (with the measured value, e.g. "gap 2.4 mm"). A row in *to tie* has a **Mark tied** button. Rows sort by face, then j, then i, so a worker can walk along a row of the cage.

**Dialogs:** Load IFC (file upload, scenario A–D with the counts shown before confirming, faces); Select region (rectangle in i/j per face, or a list of ids; the count is shown); Stop (confirm). "Move the robot" (§6) is a banner, not a dialog.

## 6. UI states and buttons
The UI shows the executor's state; it does not run its own state machine. The executor states (W3) the UI needs:

| State | Meaning | Enabled buttons |
|---|---|---|
| `no_job` | Nothing loaded | Load IFC |
| `planned` | Job loaded, cage pose unknown | Load IFC, Localize, Mark tied |
| `localizing` | Survey scan running | Stop |
| `ready` | Pose known, reachable crossings left | Start, Localize, Select region, Mark tied, Load IFC |
| `welding` | Working through the crossings | Pause, Stop, Mark tied |
| `paused` | Between crossings, robot holding | Start (resume), Stop, Localize, Mark tied |
| `relocalizing` | Automatic re-localization after a consistent shift (worker_workflow §3) | Stop |
| `move_robot` | Nothing reachable from here; N planned crossings left (highlighted) | Localize, Mark tied, Load IFC |
| `done` | No planned crossings left | Load IFC, Mark tied |
| `error` | Executor or robot error (text shown) | Stop, Localize |

Pause takes effect after the current crossing's retract. Stop cancels the current FollowJointTrajectory goal (the arm stops on the trajectory), then the executor goes to `paused`. Neither replaces the pendant's emergency stop (§9).

The executor's transition table is `ALLOWED` in `ctrl_weld/job/executor.py`; the page enables its buttons from it (served in `/config.json`), so the two cannot drift apart. Built so far (§13): every state above except `relocalizing`, plus a **Hand over to workers** button in `move_robot` that gives the out-of-reach crossings to the workers (skip reason `unreachable`).

## 7. API and ROS interfaces
**HTTP** (JSON, all under `/api`; errors are `{"error": "<i18n key>", "detail": "..."}` with 4xx):

| Method | Path | Body | Effect |
|---|---|---|---|
| GET | `/api/status` | | `RobotStatus` |
| GET | `/api/job` | | `JobView` or 404 |
| POST | `/api/job` | multipart: `ifc` file, `scenario`, `faces` | Save the IFC to `data/jobs/<name>.ifc`, plan, return `JobView`. Validation errors (mesh-only IFC, no crossings) come back as text for the dialog |
| POST | `/api/job/preview` | same | Counts per scenario without creating a job (for the load dialog) |
| POST | `/api/localize` | | Start the survey |
| POST | `/api/start` | `{"region": [ids] \| null}` | Start or resume |
| POST | `/api/pause`, `/api/stop` | | |
| POST | `/api/crossings/{id}/tied` | | Worker marks a crossing tied |
| GET | `/api/events` | | Server-sent events: `status`, `job`, `crossing`, `banner` |
| GET | `/camera.mjpg` | | MJPEG stream |
| GET | `/i18n/{lang}.json` | | Labels |

**ROS** (new names in `configs/topics.yaml`; the executor side is W3):
```yaml
job:
  state: /ctrl_weld/job_state          # std_msgs/String JSON: JobView (latched); written only by the executor
  load: /ctrl_weld/job/load            # ctrl_weld_interfaces/srv/LoadJob: ifc_path, scenario, faces -> ok, message
  mark_tied: /ctrl_weld/job/mark_tied  # ctrl_weld_interfaces/srv/MarkTied: crossing_id -> ok, message
  run: /ctrl_weld/job/run              # ctrl_weld_interfaces/action/RunJob: region -> per-crossing feedback
  pause: /ctrl_weld/job/pause          # std_srvs/Trigger
  executor_state: /ctrl_weld/job/executor_state  # std_msgs/String: one of the §6 states (latched)
ui:
  camera_image: /camera/color/image_raw  # read; remap for the sim or a compressed topic
```
Already planned and reused: `/ctrl_weld/localize` (`std_srvs/Trigger`) and `/ctrl_weld/cage_pose` from `cage_localization_plan.md` §6. Stop = cancel the `RunJob` goal.

Robot status sources (all read-only):
- `/joint_states`: connected or stale (no message for 0.5 s means `offline`).
- Controller manager: is `joint_trajectory_controller` active (a `list_controllers` call every 2 s).
- Real robot only: RWS panel via `ctrl_weld.robot.rws.RwsClient` (opmode, speed override, motor state), polled every 1 s, never written. The EGM gate result from ADR-008 is shown as text when it reports a mismatch.

## 8. Language
- `i18n/en.json` and `i18n/de.json`, flat keys (`button.localize`, `reason.gap`, `state.move_robot`, …). The page loads both and switches without reloading. The choice is stored in `localStorage`.
- All strings from the backend that reach the user are keys plus values (`{"key": "reason.gap", "values": {"mm": 2.4}}`), never English text, so German works everywhere.
- Numbers use the locale (`2,4 mm` in German).

## 9. Safety and access
- The pause and stop buttons are conveniences. Safety relies on the robot controller: the pendant e-stop, the GoFa collaborative limits, reduced speed and the EGM guards (ADR-008). The page says so in its footer.
- The UI cannot bypass rule 4: the real robot only moves when the stack was launched with `robot:=real`. The UI shows `SIM`, `MOCK` or `REAL` in the status bar, red for `REAL`.
- Start on the real robot needs a confirm dialog ("cell clear, pendant in hand").
- Workers stay out of reach while the robot moves. *Mark tied* is allowed while welding, because the worker ties on the far side of the cage. The executor never sends the robot to a crossing that was just marked tied.
- Network: the server binds to `127.0.0.1` only (`configs/ui/default.yaml`). The container uses host networking, so the browser on the same PC reaches it, and nothing else on the network can. There is no login, since it is a local demo. The Rerun web viewer (ports 9090 / 9877) is started by `rr.serve_web`, which may listen on all interfaces (check at UI1); that is acceptable for a demo, but don't put the cell PC on an open network.

## 10. Milestones
| | Content | Done when |
|---|---|---|
| **UI0** | `ctrl_weld.ui` skeleton, `FakeBackend`, `create_app`, static page with status bar, progress and list; `make ui-fake`; fastapi/uvicorn pinned + ADR | `make ui-fake`, open `http://localhost:8080`: a fake job runs, counts tick, Mark tied works; unit tests green |
| **UI1** | Load IFC dialog with scenario preview; embedded twin with the job layer (twin_node subscribes `job_state` and calls `job_view.log_job`) | Upload `assets/cages/ST1000.ifc`, choose A + top: the dialog shows 52 / 68 before confirming, and the twin colours match |
| **UI2** | i18n en/de complete; projector check | Every visible label switches; the page reads well at 1280 × 800 on the projector |
| **UI3** | `ctrl_weld_ui` ROS package with `RosBackend`; camera MJPEG; robot status (joint_states, controllers, RWS on real) | `make sim … SIM_ARGS="ui:=true"` shows the sim camera and joint state; `make real-mock` shows MOCK |
| **UI4** | Wire to the executor (W3): load, localize, run, pause, stop, mark tied, move-robot banner, crossing overlay on the camera | `make job-smoke` in sim driven from the UI: all planned crossings end welded or tie_hand with a reason |
| **UI5** | Demo hardening: reconnect after a server restart (resume from the job file), long-run test | 30 min sim run without a reload; kill and restart `ui_node` mid-run and the page recovers |

UI0–UI2 need nothing else from the stack and can start now. UI3 needs only the sim. UI4 needs W3.

## 11. Tests
- `test_ui_api.py`: FastAPI `TestClient` against `FakeBackend`. Every route, error mapping, a mesh-only IFC upload gives the `ifc.mesh_only` error, illegal actions per state give 409.
- `test_ui_fake.py`: the fake executor is seeded, finishes a job, produces each skip reason, and respects pause and stop.
- `test_ui_i18n.py`: `en.json` and `de.json` have identical keys; every key used in `app.js` and the backend exists (grep-based).
- ROS side (`ros2_ws/src/ctrl_weld_ui/test`): `RosBackend` against fake publishers and a fake executor service (like `ctrl_weld_viz`'s fake sources).
- Manual checklist per milestone in this file's §10 "Done when".

## 12. Open questions
1. **Region selection:** an i/j rectangle per face is enough for ST1000. For the L cage, is a list of ids from the 3D view needed? Decide at UI4.
2. **Rerun in an iframe:** dropped (2026-11-28); the UI draws its own 3D view of the IFC model.
3. **Beyond the demo** (not planned now): a tablet for the worker at the cage would need a touch layout, LAN access with a login, and a check of the camera bandwidth over Wi-Fi.

## 13. Implementation status and the sim test setup (2026-11-28)
A first version of the whole flow runs on the MuJoCo sim, without the detection stack: `make ui-sim`, then open `http://localhost:8080`. `make ui-fake` runs the same page and executor with a robot-free fake cell (no ROS).

**What runs:** the page guides the worker through five steps (step bar at the top, one panel per step, the 3D view and the crossing list follow the step): **1 Load** an IFC (or the built-in ST1000); the crossings found are shown in 3D, coloured by face, and the worker ticks the faces the robot works on (default: every upward face, so both levels of a stepped cage). **2 Tie**: choose the split scenario (counts per scenario), the job is planned, the workers tie the orange crossings and mark them (one by one or *Mark all tied*). **3 Weld points**: the robot's crossings, per face. **4 Localize**: then the executor checks reach (`checking_reach`, IK for every planned crossing, nearest first, each seeded by the previous solution, as the run does) and marks the out-of-reach ones before Start (outlined in 3D, list filter *Out of reach*). **5 Weld**: Start / Pause / Stop, progress and camera; `move_robot` offers *localize again* or *hand over*; `done` lists what the workers still tie. The page follows the executor (localizing → step 4, welding → step 5) and the worker can step back. English / German.

Measured on 2026-11-28, ST1000 top face, scenario A, `test_stand_short`: 48 of 68 robot crossings welded at 5.5 s each, 20 out of reach from the stand position (`move_robot`), no contact aborts.

**Stand-ins (test setup only, replaced by the real modules later):** what each real module must implement, and what MoveIt still needs, is in [`development_status.md`](development_status.md).

| Step | Test setup | Real module |
|---|---|---|
| Localize | `localizer: sim_gt`: the simulator's ground-truth cage pose (`/sim/gt/cage`). A deliberate, logged exception to AGENTS.md rule 3; the node refuses it unless `/clock` is published (a sim is running) | `cage_localization_plan.md` M1–M4 |
| Look and refine | The model point moved by the pose; `not_found` and `gap` never happen | Perception at each crossing (W3) |
| Welding pose and motion | `ctrl_weld.planning.weld_pose` / `weld_motion`: torch tilted 30° in the bisector plane, 10 mm above the top bar, numerical IK on the cell URDF, joint-space moves at the robot config's 25 % velocity scaling. **No collision checking**: the sim's contact abort is the only guard. Not for the real robot | Phase 6 cone sampler + MoveIt |

**Differences from this plan:**
- **Server:** the Python standard library (`http.server`, server-sent events, MJPEG) instead of FastAPI, so no new pinned dependency and no image rebuild. `python/ctrl_weld/ui/server.py`; the routes are those of §7 (`/api/view` instead of `/api/job` for reading, plus `/api/hand_over`). Switching to FastAPI later changes only that file.
- **One ROS node:** `ctrl_weld_job/job_node` runs the executor, the robot I/O and the UI server in one process, so the ROS services and the `RunJob` action of §7 are not needed yet. The single-writer rule still holds: only the executor writes the job file. The node publishes `job.view` (`/ctrl_weld/job_view`, crossings per status in the world frame) for the twin.
- **Code layout:** `ctrl_weld/job/executor.py` (state machine, per-crossing loop, `FakeCell`), `ctrl_weld/job/motion_cell.py` (the cell on a joint-trajectory robot; the node only implements its `RobotIO`), `ctrl_weld/ui/` (`backend.py`, `server.py`, `static/`, `i18n/`), `configs/ui/default.yaml`, `configs/job/default.yaml` (`motion:`).
- **Not built yet:** `relocalizing` (needs real refinement), region selection in the page (the API takes `region` ids), the crossing overlay on the camera image, the robot status from RWS (only joint-state freshness), `make real` support.

