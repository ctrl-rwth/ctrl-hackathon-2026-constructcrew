#!/usr/bin/env bash
# OFFLINE safety tests of the real-robot EGM stack (ADR-008), against the fake
# controller on a SEPARATE port (default 16511, never 6511, so the real robot
# cannot be reached; it streams to 6511 only). Scenarios:
#   1 startup  : driver waits, controller starts at a non-zero pose -> must hold it
#   2 restart  : EGM stream stops, robot "moved", stream restarts -> driver must stop,
#                the new pose must be held (no drive back to the stale command)
#   3 gate-ok  : (needs RWS) fake at the real robot's RWS joints -> gate activates,
#                a 5 deg jog of joint_6 works
#   4 gate-bad : (needs RWS) fake elsewhere -> gate refuses, controller stays inactive
# Scenarios 3/4 only READ the real controller over RWS (GET). Usage:
#   egm_safety_test.sh [1 2 3 4]      (default: 1 2; add 3 4 when RWS is reachable)
set -uo pipefail
PORT=${EGM_TEST_PORT:-16511}
[ "$PORT" = "6511" ] && { echo "refusing: 6511 is the real robot's EGM port"; exit 2; }
D=/tmp/home/egm_safety; mkdir -p $D
POSE_A="18.097 26.780 -13.954 -174.840 -66.051 169.512"
POSE_B="28.097 16.780 -3.954 -164.840 -56.051 159.512"
FAIL=0

start_driver() {  # $1 = gate
  ros2 launch ctrl_weld_bringup real.launch.py robot:=real hardware:=abb \
    camera_driver:=false egm_port:=$PORT gate:=$1 > $D/launch.log 2>&1 &
  DRV=$!
  for _ in $(seq 60); do grep -q "Connecting to robot" $D/launch.log && return; sleep 0.5; done
}
start_fake() {  # $1 = pose, $2 = log
  python3 -m ctrl_weld.robot.egm_fake --port $PORT --duration 120 --start-deg $1 > $2 2>&1 &
  FAKE=$!
}
# Runs in its own container (make egm-safety-test), so stopping by name only hits
# this test's processes.
stop_fake() { pkill -INT -f "ctrl_weld.robot.egm_fake"; sleep 1; pkill -KILL -f "ctrl_weld.robot.egm_fake"; true; }
stop_all() {
  stop_fake
  pkill -INT -f "real.launch.py"; sleep 3
  pkill -KILL -f "real.launch.py|ros2_control_node|robot_state_publisher|controller_manager/spawner|activation_gate"
  sleep 1; true
}
max_dev() {  # $1 = fake log, $2 = pose -> max |q - pose| over the log [deg]
  python3 - "$1" "$2" <<'EOF'
import re, sys
rows = [[float(v) for v in m.split()] for m in re.findall(r"q_deg=\[([^\]]*)\]", open(sys.argv[1]).read())]
p = [float(v) for v in sys.argv[2].split()]
print(f"{max(max(abs(a - b) for a, b in zip(r, p)) for r in rows):.3f}" if rows else "nan")
EOF
}
verdict() { echo "  -> $1"; [ "${1%%:*}" = PASS ] || FAIL=1; }
clean() { sed 's/\x1b\[[0-9;]*m//g; s/^.*\] \[/  [/' ; }

for s in ${@:-1 2}; do
  case $s in
  1) echo "== 1 startup: controller starts at a non-zero pose"
     start_driver none; sleep 2; start_fake "$POSE_A" $D/f1.log; sleep 12
     dev=$(max_dev $D/f1.log "$POSE_A"); stop_all
     echo "  max deviation from start pose: $dev deg"
     python3 -c "import sys; sys.exit(0 if float('$dev') < 0.05 else 1)" && verdict "PASS: pose held" || verdict "FAIL: robot moved" ;;
  2) echo "== 2 restart: stream stops, robot moved 10 deg, stream restarts"
     start_driver none; sleep 2; start_fake "$POSE_A" $D/f2a.log; sleep 8
     stop_fake; sleep 1; start_fake "$POSE_B" $D/f2b.log; sleep 8
     grep -E "EGM session|stopping|refusing" $D/launch.log | head -2 | clean
     dev=$(max_dev $D/f2b.log "$POSE_B"); stop_all
     echo "  max deviation of the moved robot from its new pose: $dev deg"
     python3 -c "import sys; sys.exit(0 if float('$dev') < 0.05 else 1)" && verdict "PASS: no drive back" || verdict "FAIL: driven back to stale command" ;;
  3) echo "== 3 gate-ok: fake at the real robot's RWS joints"
     NOW=$(python3 -c "from ctrl_weld.robot.rws import RwsClient; print(' '.join(f'{v:.4f}' for v in RwsClient().joints_deg()))") || { verdict "FAIL: RWS not reachable"; continue; }
     start_driver rws; sleep 2; start_fake "$NOW" $D/f3.log
     for _ in $(seq 60); do grep -qE "GATE: .*(ACTIVATED|INACTIVE)" $D/launch.log && break; sleep 0.5; done
     grep "GATE" $D/launch.log | tail -2 | clean
     ros2 run ctrl_weld_bringup jog_joint --joint joint_6 --delta-deg 5 --confirm 2>&1 | grep -E "result|rejected|refusing" | sed 's/^/  /'
     grep -q "ACTIVATED" $D/launch.log && grep -q "error_code=0" <(ros2 run ctrl_weld_bringup jog_joint --joint joint_6 --delta-deg 2 --confirm 2>&1) \
       && verdict "PASS: gate activated, jog works" || verdict "FAIL: gate or jog"
     stop_all ;;
  4) echo "== 4 gate-bad: fake pose differs from the real robot"
     start_driver rws; sleep 2; start_fake "$POSE_A" $D/f4.log
     for _ in $(seq 60); do grep -qE "GATE: .*(ACTIVATED|INACTIVE)" $D/launch.log && break; sleep 0.5; done
     grep "GATE" $D/launch.log | tail -2 | clean
     st=$(ros2 control list_controllers 2>/dev/null | grep joint_trajectory_controller)
     dev=$(max_dev $D/f4.log "$POSE_A"); stop_all
     echo "  $st"; echo "  max deviation: $dev deg"
     echo "$st" | grep -q inactive && python3 -c "import sys; sys.exit(0 if float('$dev') < 0.05 else 1)" \
       && verdict "PASS: gate refused, nothing moved" || verdict "FAIL: gate did not refuse" ;;
  esac
done
exit $FAIL
