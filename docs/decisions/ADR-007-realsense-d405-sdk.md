# ADR-007: RealSense D405 SDK and ROS driver in the image

## Status
Accepted — 2026-11-27

## Context
The wrist camera is confirmed as an Intel RealSense D405, the default preset since ADR-003. We need to test it quickly (RGB, depth, intrinsics) and run it under ROS with the same topics the sim publishes (`configs/topics.yaml`, ADR-004). Everything runs in Docker as the host UID.

## Decision
- Install `ros-jazzy-librealsense2` 2.59.1 (SDK + tools: `rs-enumerate-devices`, `realsense-viewer`) and `ros-jazzy-realsense2-camera` 4.59.1 from the ROS apt repo, plus the matching `pyrealsense2==2.59.1.11053` wheel in the venv.
- This librealsense build uses the libusb (RSUSB) backend, so no kernel patches are needed. The container gets `/dev/bus/usb` and a cgroup rule for USB character devices (`c 189:* rmw`), not `--privileged`. The host needs librealsense's udev rules (vendored in `docker/udev/`, installed by `make camera-udev`) so the non-root container user can open the device. This is the only host-side step in the repo.
- `ctrl_weld.camera.realsense` (pyrealsense2): `list`, `snap` (aligned RGB + depth to PNG, intrinsics compared with the config) and `view` (Rerun web viewer). This is the quickest hardware check, with no ROS involved.
- `camera.launch.py` runs `realsense2_camera_node` as `/camera` in the root namespace, giving `/camera/color/image_raw` and `/camera/aligned_depth_to_color/image_raw` (16UC1 mm; the driver rescales the D405's 0.1 mm units). Profiles come from `configs/camera/d405.yaml` (D405 colour comes from the depth module: `depth_module.color_profile`). `publish_tf` is false: camera frames come from the cell URDF.
- `real.launch.py` starts the camera by default (`camera_driver:=false` to skip). `camera_snapshot` saves one RGB + depth frame from the ROS topics (camera or sim).

## Consequences
- Plug the D405 into USB 3. On USB 2 the SDK limits resolution and frame rate, and `camera-snap` warns.
- Two copies of librealsense 2.59.1 (apt for ROS, wheel for Python); they must not open the camera at the same time.
- Factory intrinsics replace the nominal ones in `configs/camera/d405.yaml` once measured. Perception takes K from `camera_info` at run time anyway.
