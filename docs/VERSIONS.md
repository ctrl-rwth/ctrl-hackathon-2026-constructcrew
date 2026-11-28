# Pinned versions

Single reference for environment pins. Change a pin only with an ADR and a green `make doctor && make test`.

| Component | Pin | Where | Notes |
|---|---|---|---|
| Base image | `osrf/ros:jazzy-desktop` | `docker/ros2.Dockerfile` | Ubuntu 24.04, ROS 2 Jazzy, includes RViz2 |
| ROS 2 | Jazzy (apt) | image | Docker only; host ROS is never used |
| MoveIt 2 | `ros-jazzy-moveit`, `ros-jazzy-moveit-py`, `ros-jazzy-pick-ik` (apt) | image | `pick_ik` as IK solver |
| ros2_control | `ros-jazzy-ros2-control`, `ros-jazzy-ros2-controllers` (apt) | image | `joint_trajectory_controller` is the robot boundary (ADR-004) |
| RMW | `rmw_cyclonedds_cpp` | image env | |
| Python | 3.12 | image | Jazzy system Python |
| numpy | 1.26.4 | venv | Must match Jazzy's apt numpy; ROS message C extensions break under numpy 2 (ADR-002) |
| MuJoCo | 4.0.1 | venv | Same pin as `ctrl_insulation`; EGL headless rendering |
| Open3D | 0.20.0 | venv | cp312 wheel, works with numpy 1.26 |
| Rerun SDK | 0.22.1 | venv | Last release accepting numpy 1.x; 0.23+ needs numpy>=2 (ADR-002). Viewer version must match the SDK |
| pyarrow | 21.0.0 | venv | Rerun dependency; pyarrow 26 needs numpy>=2 at import |
| scipy / scikit-image | 1.16.3 / 0.25.2 | venv | |
| OpenCV (headless) | 4.10.0.84 | venv | 4.12 requires numpy>=2 |
| trimesh | 4.8.3 | venv | Mesh loading (STL → Rerun / MuJoCo) |
| ifcopenshell | 0.9.0.post1 | venv | IFC rebar reader/writer (`ctrl_weld.cage.ifc`); cp312 wheel, imports with numpy 1.26 (ADR-009) |
| pytest / ruff | 8.4.2 / 0.17.6 | venv | ruff default config |
| librealsense / realsense2_camera | `ros-jazzy-librealsense2` 2.59.1, `ros-jazzy-realsense2-camera` 4.59.1 (apt, pinned) | image | D405 driver + tools (`rs-enumerate-devices`, `realsense-viewer`); V4L2 + USB backends, container mounts /dev with cgroup rules, host needs `docker/udev/99-realsense-libusb.rules` (ADR-007) |
| pyrealsense2 | 2.59.1.11053 | venv | Same librealsense release as the apt package; `ctrl_weld.camera.realsense` |
| protobuf (Python) | 4.21.12 | venv | Same release as apt `protoc` 3.21.12 that generates `egm_pb2.py` (fake EGM controller, ADR-006) |
| ABB description | `ros-industrial/abb` @ `45f4769` (ros2 branch, 2025-05-06) | image `/opt/abb_ws` | `abb_crb15000_support`, `abb_resources`; catkin packages wrapped as ament data packages (ADR-003) |
| ABB driver | `PickNikRobotics/abb_ros2` @ `e6486f7` (rolling, 2026-09-08), only `abb_hardware_interface`, **patched** (`docker/patches/`, ADR-008) | image `/opt/abb_ws` | ros2_control plugin over EGM; built from source, not released for Jazzy (ADR-006) |
| abb_libegm / abb_librws | `ros-industrial` @ `2c9350a` / `9ba0837` (master, 2023-02-22) | image `/opt/abb_ws` | plain CMake; apt deps `libprotobuf-dev protobuf-compiler libpoco-dev libboost-{regex,system,thread}-dev` |
| abb_egm_rws_managers | `ros-industrial` @ `7e554e5` (master, 2025-05-27) | image `/opt/abb_ws` | glue used by `abb_hardware_interface` |

## After an upgrade
1. `make setup` rebuilds without errors.
2. `make doctor` passes (versions, xacro, EGL render, DDS loopback).
3. `make test` passes.
