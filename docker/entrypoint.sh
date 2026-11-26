#!/bin/bash
# Source ROS, the ABB description underlay, the pinned venv and, if it has been
# built (`make build`), this checkout's colcon workspace.
set -e
source /opt/ros/jazzy/setup.bash
source /opt/abb_ws/install/setup.bash
source /opt/venv/bin/activate
export PYTHONPATH="/ws/python${PYTHONPATH:+:$PYTHONPATH}"
if [[ -f /ws/ros2_ws/install/setup.bash ]]; then
  source /ws/ros2_ws/install/setup.bash
fi
exec "$@"
