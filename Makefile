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
        urdf sim sim-smoke viz viz-demo eval demo rapid

help: ## List available targets.
	@grep -E '^[a-zA-Z_-]+:.*?## ' $(MAKEFILE_LIST) | awk 'BEGIN {FS = ":.*?## "}; {printf "  %-10s %s\n", $$1, $$2}'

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
cage: ## Generate a cage: CONFIG=beam|mat|<yaml> SEED=<n> -> data/cages/.
	$(RUN) python3 -m ctrl_weld.cage.generate --config $(CONFIG) --seed $(SEED)

# Cell description: robot + weld head + camera + table from configs/.
ROBOT ?= gofa_crb15000_5_95
CAMERA ?= d405
WELD_HEAD ?= dummy_torch
urdf: ## Cell URDF from configs -> data/urdf/cell.urdf (ROBOT= CAMERA= WELD_HEAD=).
	$(RUN) python3 -m ctrl_weld.description --robot $(ROBOT) --camera $(CAMERA) \
	  --weld-head $(WELD_HEAD) --out data/urdf/cell.urdf

# Phase 3: MuJoCo cell sim (ctrl_weld_bringup/launch/sim.launch.py).
SIM_ARGS ?=
sim: build ## MuJoCo cell sim: CAGE=beam|mat|<json>|none SEED=n [SIM_ARGS="rviz:=true twin:=true"].
	$(RUN) ros2 launch ctrl_weld_bringup sim.launch.py cage:=$(or $(CAGE),beam) seed:=$(SEED) $(SIM_ARGS)

sim-smoke: build ## Headless sim smoke test (joint_states, RGB-D, FJT, gt/cage, RTF).
	$(RUN) env CAGE=$(or $(CAGE),beam) SEED=$(SEED) SIM_ARGS='$(SIM_ARGS)' \
	  bash /ws/ros2_ws/src/ctrl_weld_bringup/scripts/sim_smoke.sh

viz: ## Rerun digital twin (web viewer).
	$(call DEFERRED,Phase 4)

MODE ?= save:data/twin_demo.rrd
viz-demo: ## Offline Rerun twin demo; MODE=save:<f.rrd> (default) | web | spawn | connect[:addr].
	$(RUN) python3 -m ctrl_weld.viz.demo --mode '$(MODE)' --cage $(or $(CAGE),mat) --seed $(or $(SEED),0)

eval: ## Perception metrics against sim ground truth.
	$(call DEFERRED,Phase 5)

demo: ## Full sim run: scan, detect, plan, execute.
	$(call DEFERRED,Phase 6)

rapid: ## Export a planned run as an ABB RAPID module.
	$(call DEFERRED,Phase 7)
