#!/usr/bin/env bash
# Headless localization smoke test (`make loc-smoke`): launch loc_sim.launch.py
# (sim + move_group + localize_node), run the loc_smoke client, tear down.
# Exit code = client result. Extra launch args: $LOC_ARGS. Timeout: $SMOKE_TIMEOUT [s].
set -uo pipefail
SMOKE_TIMEOUT=${SMOKE_TIMEOUT:-2400}
LOG=$(mktemp /tmp/loc_smoke_launch.XXXX.log)

# shellcheck disable=SC2086
setsid ros2 launch ctrl_weld_localization loc_sim.launch.py ${LOC_ARGS:-} >"$LOG" 2>&1 &
LAUNCH_PID=$!
cleanup() {
  kill -INT -- -"$LAUNCH_PID" 2>/dev/null
  for _ in $(seq 50); do kill -0 "$LAUNCH_PID" 2>/dev/null || break; sleep 0.1; done
  kill -KILL -- -"$LAUNCH_PID" 2>/dev/null
}
trap cleanup EXIT

timeout --signal=INT "$SMOKE_TIMEOUT" ros2 run ctrl_weld_localization loc_smoke \
  --ros-args -p use_sim_time:=true
CODE=$?
echo "---- launch log (filtered) ----"
grep -E "as-built|global pose|survey view|visit|skipped|ERROR|error|Traceback|contact|abort" "$LOG" | tail -40
if [[ $CODE -ne 0 ]]; then
  echo "---- full launch log (tail) ----"; tail -80 "$LOG"
  echo "loc-smoke: FAIL ($CODE)"
else
  echo "loc-smoke: PASS"
fi
exit $CODE
