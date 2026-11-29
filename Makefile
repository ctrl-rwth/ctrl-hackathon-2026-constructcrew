# Docker-first commands. Nothing runs on the host except docker compose.
# Works the same in every git worktree: each checkout gets its own compose
# project name and its own colcon build tree, and all share one image.

export HOST_UID := $(shell id -u)
export HOST_GID := $(shell id -g)
# One compose project per checkout, so `up -d` in two worktrees doesn't collide.
export COMPOSE_PROJECT_NAME ?= ctrlweld-$(notdir $(CURDIR))
# Use a different domain per worktree when running sims in parallel.
export ROS_DOMAIN_ID ?= 0

COMPOSE ?= docker compose -f docker/docker-compose.yml
RUN := $(COMPOSE) run --rm ros2
COLCON_FLAGS ?= --symlink-install

.DEFAULT_GOAL := help

define DEFERRED
	@printf '%s: not implemented yet (%s, see PLAN.md)\n' "$@" "$(1)"
endef

.PHONY: help setup build doctor test test-py test-ros lint format shell up down clean \
        urdf moveit-config sim sim-smoke viz viz-fake viz-demo eval eval-loc loc-sim localize loc-smoke loc-node loc-go loc-abort loc-replay demo \
        real real-mock egm-fake jog egm-proto \
        camera-udev camera-list camera-snap camera-view camera camera-ros-snap camera-viewer \
        calib-capture calib-solve calib-detect robot-state egm-safety-test

help: ## List available targets.
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-14s %s\n", $$1, $$2}'

setup: ## Build the Docker image (deps only; code is mounted).
	$(COMPOSE) build

build: ## colcon build of ros2_ws inside the container.
	$(RUN) bash -c 'cd /ws/ros2_ws && colcon build $(COLCON_FLAGS) --event-handlers console_direct+'

doctor: ## Versions, ABB xacro, MuJoCo EGL render and a DDS loopback test.
	$(RUN) bash /ws/docker/doctor.sh

test: test-py test-ros ## All tests (pytest + colcon test).

test-py: ## Pure-Python unit tests.
	$(RUN) python3 -m pytest

test-ros: build ## colcon test of the ROS packages.
	@# colcon returns non-zero for "no tests ran"; test-result is authoritative.
	$(RUN) bash -c 'cd /ws/ros2_ws && (colcon test --event-handlers console_direct+ || true) && colcon test-result --verbose'

lint: ## ruff check + format check.
	$(RUN) bash -c 'ruff check . && ruff format --check .'

format: ## ruff format (default config) + autofixable lint.
	$(RUN) bash -c 'ruff format . && ruff check --fix .'

shell: ## Interactive shell (one-off container).
	$(RUN) bash

up: ## Start a long-lived container for `docker compose exec`.
	$(COMPOSE) up -d ros2

down: ## Stop the long-lived container.
	$(COMPOSE) down

clean: ## Remove this checkout's colcon build tree.
	rm -rf ros2_ws/build ros2_ws/install ros2_ws/log

# Phase 2: seeded cage ground truth -> data/cages/<config>_s<seed>.json
.PHONY: cage
CONFIG ?= beam
SEED ?= 0
cage: ## Generate a cage: CONFIG=beam|mat|st1000|<yaml> SEED=<n> -> data/cages/ (st1000: imported model).
	$(RUN) python3 -m ctrl_weld.cage.generate --config $(CONFIG) --seed $(SEED)

# Cell description: robot + weld head + camera + stand from configs/.
ROBOT ?= gofa_crb15000_12_127
CAMERA ?= d405
WELD_HEAD ?= dummy_torch
# Cell layout: default | test_stand_short | test_stand_long (configs/cell).
CELL ?= default
urdf: ## Cell URDF from configs -> data/urdf/cell.urdf (ROBOT= CAMERA= WELD_HEAD= CELL=).
	$(RUN) python3 -m ctrl_weld.description --robot $(ROBOT) --camera $(CAMERA) \
	  --weld-head $(WELD_HEAD) --cell $(CELL) --out data/urdf/cell.urdf

# MoveIt config (ros2_ws/src/ctrl_weld_moveit_config/config) from the robot YAML + cell URDF.
moveit-config: ## Regenerate the MoveIt config: ROBOT= CAMERA= WELD_HEAD= (SRDF, pick_ik, limits, Pilz).
	$(RUN) python3 -m ctrl_weld.planning.moveit_config --robot $(ROBOT) --camera $(CAMERA) \
	  --weld-head $(WELD_HEAD)

# Phase 3: MuJoCo cell sim (ctrl_weld_bringup/launch/sim.launch.py).
SIM_ARGS ?=
sim: build ## MuJoCo cell sim: CAGE=beam|mat|st1000|<json>|none SEED=n CELL=default|test_stand_short|test_stand_long [SIM_ARGS=...].
	$(RUN) ros2 launch ctrl_weld_bringup sim.launch.py cage:=$(or $(CAGE),beam) seed:=$(SEED) cell:=$(CELL) $(SIM_ARGS)

sim-smoke: build ## Headless sim smoke test (joint_states, RGB-D, FJT, gt/cage, RTF); CAGE= SEED= CELL=.
	$(RUN) env CAGE=$(or $(CAGE),beam) SEED=$(SEED) SIM_ARGS='cell:=$(CELL) $(SIM_ARGS)' \
	  bash /ws/ros2_ws/src/ctrl_weld_bringup/scripts/sim_smoke.sh

# Live twin (Phase 4). VIZ_ARGS are ros2 launch args, e.g.
# VIZ_ARGS="web_port:=9190 ws_port:=9977" or VIZ_ARGS="mode:=save:data/twin.rrd".
VIZ_ARGS ?=
VIZ_PORTS = $(or $(patsubst web_port:=%,%,$(filter web_port:=%,$(VIZ_ARGS))),9090) $(or $(patsubst ws_port:=%,%,$(filter ws_port:=%,$(VIZ_ARGS))),9877)
VIZ_URL = @set -- $(VIZ_PORTS); printf "Rerun web viewer (web mode): http://localhost:%s/?url=ws://localhost:%s\n" "$$1" "$$2"
viz: build ## Live Rerun twin of the ROS graph (VIZ_ARGS="mode:=... web_port:=..."), prints the URL.
	$(VIZ_URL)
	$(RUN) ros2 launch ctrl_weld_viz twin.launch.py $(VIZ_ARGS)

viz-fake: build ## Twin + fake sources (no sim), web mode; prints the URL.
	$(VIZ_URL)
	$(RUN) ros2 launch ctrl_weld_viz twin_fake.launch.py $(VIZ_ARGS)

MODE ?= save:data/twin_demo.rrd
viz-demo: ## Offline Rerun twin demo; MODE=save:<f.rrd> (default) | web | spawn | connect[:addr].
	$(RUN) python3 -m ctrl_weld.viz.demo --mode '$(MODE)' --cage $(or $(CAGE),mat) --seed $(or $(SEED),0)

eval: ## Perception metrics on synthetic scans; CAGE=beam|mat SEEDS=0-9 [VIEWS=8] [JSON=out.json].
	$(RUN) python3 -m ctrl_weld.eval.run --cage $(or $(CAGE),beam) --seeds $(or $(SEEDS),0-9) $(if $(VIEWS),--views $(VIEWS)) $(if $(JSON),--json $(JSON))

eval-loc: ## Cage localization metrics on synthetic scans of perturbed cages; CAGE=st1000 CELL=test_stand_short SEEDS=0-19 [LOC_ARGS=...].
	$(RUN) python3 -m ctrl_weld.eval.localization --cage $(or $(CAGE),st1000) --cell $(or $(CELL),test_stand_short) --seeds $(or $(SEEDS),0-19) $(LOC_ARGS)

LOC_ARGS ?=
loc-sim: build ## Localization in the sim (sim + move_group + localize_node); LOC_ARGS='as_built:={"shift":0.1} twin:=true ...'. Trigger with `make localize`.
	$(RUN) ros2 launch ctrl_weld_localization loc_sim.launch.py $(LOC_ARGS)

localize: ## Trigger one localization (survey + cage pose + crossings + hover visits) on a running loc-sim / real stack.
	$(RUN) ros2 service call /ctrl_weld/localize std_srvs/srv/Trigger

LOC_NODE_ARGS ?=
loc-node: build ## Localize node against a running real stack (`make real REAL_ARGS="cell:=..."`); CELL=test_stand_short LOC_NODE_ARGS="-p visit:=false -p save_dir:=/ws/data/scans/s1".
	$(RUN) ros2 run ctrl_weld_localization localize_node --ros-args -p use_sim_time:=false -p cell:=$(or $(CELL),test_stand_short) $(LOC_NODE_ARGS)

UI_ARGS ?=
ui: build ## Operator web UI at http://localhost:8090 (twin, Localize / Stop, crossing list); UI_ARGS="-p job_file:=/ws/data/jobs/demo.json" (same job file as loc-node).
	$(RUN) ros2 run ctrl_weld_localization ui_node --ros-args $(UI_ARGS)

loc-go: ## Run the move the localize node planned and showed in RViz (confirm_moves:=true).
	$(RUN) ros2 service call /ctrl_weld/localize_go std_srvs/srv/Trigger

loc-abort: ## Cancel the pending move and stop the localization run.
	$(RUN) ros2 service call /ctrl_weld/localize_abort std_srvs/srv/Trigger

loc-replay: ## Re-run localization offline on saved survey frames: SESSION=data/scans/<name> [LOC_ARGS="--crossings top"].
	$(RUN) python3 -m ctrl_weld.localization.replay $(SESSION) $(LOC_ARGS)

loc-smoke: build ## Headless localization smoke test vs sim ground truth; LOC_ARGS= (e.g. as_built:='{"shift":0.1}' max_visits:=10).
	$(RUN) env LOC_ARGS='$(LOC_ARGS)' bash /ws/ros2_ws/src/ctrl_weld_bringup/scripts/loc_smoke.sh

# Real robot over EGM (ADR-006, docs/real_robot.md). real.launch.py refuses
# without robot:=real; these targets pass it explicitly.
REAL_ARGS ?=
real: build ## REAL ROBOT: ros2_control over EGM (REAL_ARGS="rviz:=true twin:=true"). Start CtrlWeldEGM.mod on the controller.
	$(RUN) ros2 launch ctrl_weld_bringup real.launch.py robot:=real hardware:=abb $(REAL_ARGS)

real-mock: build ## real.launch.py with mock hardware (no robot), dry run of the real stack.
	$(RUN) ros2 launch ctrl_weld_bringup real.launch.py robot:=real hardware:=mock camera_driver:=false $(REAL_ARGS)

EGM_ARGS ?=
egm-fake: ## Fake ABB controller: streams EGM to 127.0.0.1:6511, so `make real` runs without a robot.
	$(RUN) python3 -m ctrl_weld.robot.egm_fake $(EGM_ARGS)

jog: build ## Move JOINT (joint_6) by DELTA (5) deg and back at <= 5 deg/s; dry run unless CONFIRM=1.
	$(RUN) ros2 run ctrl_weld_bringup jog_joint --joint $(or $(JOINT),joint_6) \
	  --delta-deg $(or $(DELTA),5) $(if $(CONFIRM),--confirm)

EGM_TESTS ?= 1 2 3 4
egm-safety-test: build ## OFFLINE EGM safety tests on port 16511 (start-up hold, session restart, RWS gate). EGM_TESTS="1 2" without RWS.
	$(RUN) bash /ws/ros2_ws/src/ctrl_weld_bringup/scripts/egm_safety_test.sh $(EGM_TESTS)

egm-proto: ## Regenerate python/ctrl_weld/robot/egm/egm_pb2.py from egm.proto (protoc 3.21).
	$(RUN) bash -c 'cd python/ctrl_weld/robot/egm && protoc --python_out=. egm.proto'

# RealSense D405 (ADR-007, docs/camera.md). camera-udev is the one HOST step.
CAMERA_ARGS ?=
camera-udev: ## HOST (sudo): install RealSense udev rules so the container can open the camera.
	sudo cp docker/udev/99-realsense-libusb.rules /etc/udev/rules.d/
	sudo udevadm control --reload-rules && sudo udevadm trigger
	@echo "udev rules installed; re-plug the camera."

camera-list: ## List connected RealSense devices (serial, firmware, USB type).
	$(RUN) python3 -m ctrl_weld.camera.realsense list

camera-snap: ## pyrealsense2: grab aligned RGB + depth -> data/camera/<time>/ (PNG + intrinsics).
	$(RUN) python3 -m ctrl_weld.camera.realsense snap $(CAMERA_ARGS)

camera-view: ## pyrealsense2: live RGB + depth + 3D cloud in the Rerun web viewer (:9090).
	@echo "Rerun web viewer: http://localhost:9090/?url=ws://localhost:9877"
	$(RUN) python3 -m ctrl_weld.camera.realsense view $(CAMERA_ARGS)

camera: build ## ROS 2 D405 driver with our topic names (CAMERA_ARGS="publish_tf:=true").
	$(RUN) ros2 launch ctrl_weld_bringup camera.launch.py $(CAMERA_ARGS)

camera-ros-snap: build ## Save one RGB + depth frame from the ROS camera topics (camera, sim or robot).
	$(RUN) ros2 run ctrl_weld_bringup camera_snapshot

camera-viewer: ## Intel realsense-viewer GUI (X11; run `xhost +local:` on the host first).
	$(RUN) realsense-viewer

robot-state: ## Read the real robot's joints + tool0 pose over RWS (read-only; WATCH=1 to repeat).
	$(RUN) python3 -m ctrl_weld.robot.rws $(if $(WATCH),--watch $(WATCH))

# Hand-eye calibration of the wrist camera (docs/calibration.md).
SESSION ?=
calib-capture: ## Live checkerboard detection (Rerun :9090) + capture views with FlexPendant poses (SESSION=name).
	@echo "Rerun web viewer: http://localhost:9090/?url=ws://localhost:9877"
	$(RUN) python3 -m ctrl_weld.calib.cli capture $(if $(SESSION),--session $(SESSION))

calib-solve: ## Solve tool0 -> camera from data/calib/$(SESSION); APPLY=1 writes the mount into configs/camera/d405.yaml.
	$(RUN) python3 -m ctrl_weld.calib.cli solve $(SESSION) $(if $(APPLY),--apply)

calib-detect: ## Check the checkerboard config on one image: IMAGE=path.png (writes *_corners.png).
	$(RUN) python3 -m ctrl_weld.calib.cli detect $(IMAGE)

demo: ## Full sim run: scan, detect, plan, execute.
	$(call DEFERRED,Phase 6)
