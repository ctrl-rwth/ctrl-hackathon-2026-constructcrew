# Web UI plan (worker workflow, Phase 8 step 4)

Status: plan (2026-11-28), not implemented. Part of [`worker_workflow.md`](worker_workflow.md) §5 and Phase 8 in [`PLAN.md`](../PLAN.md). It builds on the job file (`ctrl_weld.job`) and the job view (`ctrl_weld.viz.job_view`, `make job-view`), which exist. Units: mm and s in prose and on screen, m and s in code and config.

## 1. Purpose and scope
One web page that takes a worker through a job: load the cage's IFC, see the tie/weld split, localize, weld, and tie what the robot could not do. It runs in a browser on a PC or a tablet in the cell. It shows the robot, the camera and the progress the whole time.

In scope: the screens, the server, its API, the ROS interfaces it needs, and the fake backend for development. Out of scope: the executor's logic (W3), localization (`cage_localization_plan.md`) and the weld pose planner (Phase 6). The UI only calls them.

The UI is **not a safety system** (§9). It never moves the robot by itself and never weakens a limit.

## 2. Users and devices
| User | Device | Uses it for |
|---|---|---|
| Worker | Tablet at the cage (10–12", touch, gloves possible) | See which crossings to tie, mark them tied, see progress |
| Operator | PC next to the robot (also holds the FlexPendant) | Load the job, localize, start / pause / stop, watch robot and camera |
| Demo audience | Projector from the PC | 3D twin and progress |

Languages: English by default, German switchable at any time (§8).

## 3. Architecture
```
 Browser (PC / tablet)
   ├── index.html + app.js  ──HTTP/JSON──►  ui server (FastAPI, uvicorn)     port 8080
   │        ▲                 ◄──SSE────   │  python/ctrl_weld/ui  (pure, no ROS)
   │        │ <img> MJPEG     ◄──────────   │      app factory + Backend protocol
   └── <iframe> Rerun web viewer ◄── ws ──  │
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
- **The 3D view is the twin.** The UI embeds the existing Rerun web viewer (`http://localhost:9090/?url=ws://localhost:9877`). The job layer comes from `job_view.log_job`, called by the twin node whenever `job_state` changes. There is no second 3D renderer.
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
| `configs/ui/default.yaml` | Port, camera frame rate and size, language default, fake-backend timings, tablet layout breakpoint |
| `configs/topics.yaml` | New `ui:` and `job:` names (§7) |
| `tests/unit/test_ui_*.py` | API, fake backend, i18n, state rules |
| `Makefile` | `make ui-fake` (no ROS), `make ui` (ROS backend, sim or real) |
| `docker/ros2.Dockerfile`, `docs/VERSIONS.md` | `fastapi`, `uvicorn` pinned, in their own layer like ifcopenshell. Needs an ADR (rule 6) |

## 5. Screens
One page, no navigation. On a PC it has four panes, and on a tablet the panes stack and the progress list comes first.

```
PC (≥ 1100 px)
┌────────────────────────────────────────────────────────────────────────────────┐
│ ST1000_demo · scenario A · top      ROBOT ● ready  AUTO 100%  motors on   [EN|DE] │  status bar
├──────────────────────────────────────────────┬─────────────────────────────────┤
│                                              │  Camera (D405 colour, 5 fps)    │
│        3D twin (Rerun iframe)                │  ┌───────────────────────────┐  │
│   cage: red = robot welds, orange = tie,     │  │                           │  │
│   grey = untouched, green = welded           │  └───────────────────────────┘  │
│                                              │  Progress  ███████░░░  41 / 68  │
│                                              │  welded 41 · to tie 55 · …      │
├──────────────────────────────────────────────┴─────────────────────────────────┤
│ [Load IFC] [Localize] [▶ Start] [⏸ Pause] [■ Stop] [Select region]   now: c143 look │  action bar
├────────────────────────────────────────────────────────────────────────────────┤
│ Crossings  [all|to tie|skipped|welded]   c88 top (3,5) gap 2.4 mm  [Mark tied]  │  list
└────────────────────────────────────────────────────────────────────────────────┘

Tablet (< 1100 px): status bar · progress + "to tie" list (large rows, Mark tied) ·
camera · 3D twin · action bar (operator buttons hidden unless "operator mode")
```

**Status bar:** job name, scenario and faces; robot connection (`ready`, `moving`, `paused`, `error`, `offline`); controller mode, speed override and motor state from RWS (read-only); the current action; the language switch.

**3D twin:** the Rerun viewer with the job layer. Clicking a crossing in the list highlights it in 3D. The viewer's own selection is not wired back to the list in UI1 (Rerun 0.22 has no selection callback to a host page).

**Camera:** D405 colour image as MJPEG, scaled to 640 px wide, 5 fps by default (`configs/ui/default.yaml`). During "look" at a crossing, the detected crossing is drawn on the frame (UI4).

**Progress:** counts by status (`Job.report()`), a bar for the robot's share, the robot's s/crossing, and the estimated time left (remaining planned × s/crossing).

**Crossing list:** filters *to tie* (default on the tablet), *skipped* (tie_hand with a robot reason), *welded*, *all*. A row shows id, face, grid position, status and reason (with the measured value, e.g. "gap 2.4 mm"). A row in *to tie* has a large **Mark tied** button. Rows sort by face, then j, then i, so a worker can walk along a row of the cage.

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

`Backend` protocol (pure Python, implemented by `FakeBackend` and `RosBackend`):
```python
class Backend(Protocol):
    def status(self) -> RobotStatus: ...          # connection, mode, speed %, motors, executor state, action
    def job(self) -> JobView | None: ...           # Job.to_dict() + report + executor state
    def load_job(self, ifc: bytes, filename: str, scenario: str, faces: list[str]) -> JobView: ...
    def localize(self) -> None: ...
    def start(self, region: list[int] | None) -> None: ...
    def pause(self) -> None: ...
    def stop(self) -> None: ...
    def mark_tied(self, crossing_id: int) -> None: ...
    def camera_jpeg(self) -> bytes | None: ...     # latest frame, already encoded
    def events(self) -> AsyncIterator[Event]: ...  # status/job/crossing/banner changes
```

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
- Network: the server binds to the cell PC's LAN interface only (`configs/ui/default.yaml`, default `0.0.0.0` with host networking, since the tablet must reach it). There is no login for the hackathon. Operator buttons on the tablet are hidden behind an "operator mode" toggle with a PIN from the config. This is a convenience, not security.

## 10. Milestones
| | Content | Done when |
|---|---|---|
| **UI0** | `ctrl_weld.ui` skeleton, `FakeBackend`, `create_app`, static page with status bar, progress and list; `make ui-fake`; fastapi/uvicorn pinned + ADR | `make ui-fake`, open on a PC and a tablet: a fake job runs, counts tick, Mark tied works; unit tests green |
| **UI1** | Load IFC dialog with scenario preview; embedded twin with the job layer (twin_node subscribes `job_state` and calls `job_view.log_job`) | Upload `assets/cages/ST1000.ifc`, choose A + top: the dialog shows 52 / 68 before confirming, and the twin colours match |
| **UI2** | i18n en/de complete; tablet layout; operator mode | Every visible label switches; a 10" tablet in portrait shows the to-tie list with ≥ 48 px rows |
| **UI3** | `ctrl_weld_ui` ROS package with `RosBackend`; camera MJPEG; robot status (joint_states, controllers, RWS on real) | `make sim … SIM_ARGS="ui:=true"` shows the sim camera and joint state; `make real-mock` shows MOCK |
| **UI4** | Wire to the executor (W3): load, localize, run, pause, stop, mark tied, move-robot banner, crossing overlay on the camera | `make job-smoke` in sim driven from the UI: all planned crossings end welded or tie_hand with a reason |
| **UI5** | Demo hardening: reconnect after a server restart (resume from the job file), long-run test, projector layout | 30 min sim run without a reload; kill and restart `ui_node` mid-run and the page recovers |

UI0–UI2 need nothing else from the stack and can start now. UI3 needs only the sim. UI4 needs W3.

## 11. Tests
- `test_ui_api.py`: FastAPI `TestClient` against `FakeBackend`. Every route, error mapping, a mesh-only IFC upload gives the `ifc.mesh_only` error, illegal actions per state give 409.
- `test_ui_fake.py`: the fake executor is seeded, finishes a job, produces each skip reason, and respects pause and stop.
- `test_ui_i18n.py`: `en.json` and `de.json` have identical keys; every key used in `app.js` and the backend exists (grep-based).
- ROS side (`ros2_ws/src/ctrl_weld_ui/test`): `RosBackend` against fake publishers and a fake executor service (like `ctrl_weld_viz`'s fake sources).
- Manual checklist per milestone in this file's §10 "Done when".

## 12. Open questions
1. **Region selection:** an i/j rectangle per face is enough for ST1000. For the L cage, is a list of ids from the 3D view needed? Decide at UI4.
2. **Camera bandwidth on the tablet:** MJPEG at 5 fps × 640 px is about 0.5–1 Mbit/s. Check the cell Wi-Fi; fall back to 2 fps.
3. **Who loads the IFC in the real flow:** the operator on the PC, or also the worker on the tablet? Default: operator mode only.
4. **Rerun in the iframe on the tablet:** the 0.22 web viewer is WebGPU/WebGL2 and heavy. If a tablet cannot render it smoothly, show a static top view (PNG from the job layer, rendered by the server) on the tablet and keep the live twin on the PC.
