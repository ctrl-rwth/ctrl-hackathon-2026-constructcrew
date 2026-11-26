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
        urdf sim viz eval demo rapid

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

ROBOT ?= gofa_crb15000_5_95
CAMERA ?= d405
WELD_HEAD ?= dummy_torch
urdf: ## Cell URDF from configs -> data/urdf/cell.urdf (ROBOT= CAMERA= WELD_HEAD=).
	$(RUN) python3 -m ctrl_weld.description --robot $(ROBOT) --camera $(CAMERA) \
	  --weld-head $(WELD_HEAD) --out data/urdf/cell.urdf

sim: ## MuJoCo cell: robot + weld head + camera + cage.
	$(call DEFERRED,Phase 3)

viz: ## Rerun digital twin (web viewer).
	$(call DEFERRED,Phase 4)

eval: ## Perception metrics against sim ground truth.
	$(call DEFERRED,Phase 5)

demo: ## Full sim run: scan, detect, plan, execute.
	$(call DEFERRED,Phase 6)

rapid: ## Export a planned run as an ABB RAPID module.
	$(call DEFERRED,Phase 7)
