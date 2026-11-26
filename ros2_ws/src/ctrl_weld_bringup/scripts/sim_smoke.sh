#!/usr/bin/env bash
# Headless sim smoke test (`make sim-smoke`): launch sim.launch.py, run the
# sim_smoke client, tear down. Exit code = client result. Runs inside the image
# after `colcon build`. Extra launch args: $SIM_ARGS. Timeout: $SMOKE_TIMEOUT [s].
set -uo pipefail
CAGE=${CAGE:-beam}
SEED=${SEED:-0}
SMOKE_TIMEOUT=${SMOKE_TIMEOUT:-180}
LOG=$(mktemp /tmp/sim_smoke_launch.XXXX.log)

# shellcheck disable=SC2086
setsid ros2 launch ctrl_weld_bringup sim.launch.py cage:="$CAGE" seed:="$SEED" ${SIM_ARGS:-} \
  >"$LOG" 2>&1 &
LAUNCH_PID=$!
cleanup() {
  kill -INT -- -"$LAUNCH_PID" 2>/dev/null
  for _ in $(seq 50); do kill -0 "$LAUNCH_PID" 2>/dev/null || break; sleep 0.1; done
  kill -KILL -- -"$LAUNCH_PID" 2>/dev/null
}
trap cleanup EXIT

timeout --signal=INT "$SMOKE_TIMEOUT" ros2 run ctrl_weld_sim sim_smoke \
  --ros-args -p timeout:=60.0
CODE=$?
echo "---- sim.launch.py log (tail) ----"
grep -E "rtf|scene:|sim ready|ERROR|WARN|error|Traceback" "$LOG" | tail -20
if [[ $CODE -ne 0 ]]; then
  echo "---- full launch log ----"; tail -80 "$LOG"
  echo "sim-smoke: FAIL ($CODE)"
else
  echo "sim-smoke: PASS"
fi
exit $CODE
