#!/usr/bin/env bash
# Environment smoke test. Runs inside the ROS 2 container (`make doctor`).
set -euo pipefail

echo "== Environment =="
echo "ROS_DISTRO=${ROS_DISTRO:-<unset>}  RMW=${RMW_IMPLEMENTATION:-<unset>}  ROS_DOMAIN_ID=${ROS_DOMAIN_ID:-0}"
echo "MUJOCO_GL=${MUJOCO_GL:-<unset>}  uid=$(id -u)"
echo "git=$(git -c safe.directory=/ws -C /ws rev-parse --short HEAD 2>/dev/null || echo unknown)"

echo
echo "== Python packages =="
python3 --version
python3 - <<'PY'
import importlib

for module in ("numpy", "mujoco", "open3d", "rerun", "scipy", "skimage", "cv2",
               "trimesh", "ifcopenshell", "yaml", "pytest", "pyrealsense2", "google.protobuf"):
    try:
        mod = importlib.import_module(module)
    except Exception as exc:  # diagnostic script
        print(f"{module}: MISSING ({exc})")
        raise SystemExit(1)
    print(f"{module}: {getattr(mod, '__version__', 'installed')}")
PY

echo
echo "== ROS packages =="
for pkg in moveit_ros_move_group moveit_py pick_ik joint_trajectory_controller abb_hardware_interface \
           xacro rmw_cyclonedds_cpp rosbag2_storage_mcap abb_crb15000_support abb_resources \
           realsense2_camera; do
  if prefix=$(ros2 pkg prefix "$pkg" 2>/dev/null); then
    echo "$pkg: $prefix"
  else
    echo "$pkg: MISSING"; exit 1
  fi
done

echo
echo "== ABB CRB 15000 xacro =="
xacro "$(ros2 pkg prefix abb_crb15000_support)/share/abb_crb15000_support/urdf/crb15000_12_127.xacro" \
  > /tmp/crb15000_12_127.urdf
echo "xacro OK: $(grep -c '<joint ' /tmp/crb15000_12_127.urdf) joints"

echo
echo "== MuJoCo EGL render =="
python3 - <<'PY'
import mujoco

model = mujoco.MjModel.from_xml_string(
    "<mujoco><worldbody><light pos='0 0 1'/><geom type='box' size='.1 .1 .1'/>"
    "<camera name='c' pos='0 -1 0' xyaxes='1 0 0 0 0 1'/></worldbody></mujoco>"
)
data = mujoco.MjData(model)
mujoco.mj_forward(model, data)
with mujoco.Renderer(model, 64, 64) as renderer:
    renderer.enable_depth_rendering()
    renderer.update_scene(data, camera="c")
    depth = renderer.render()
center = float(depth[32, 32])
assert abs(center - 0.9) < 0.01, f"expected 0.9 m to the box face, got {center:.3f}"
print(f"render OK: depth center = {center:.3f} m (expected 0.900)")
PY

echo
echo "== DDS loopback pub/sub =="
python3 /ws/docker/doctor_loopback.py

echo
echo "doctor: PASS"
