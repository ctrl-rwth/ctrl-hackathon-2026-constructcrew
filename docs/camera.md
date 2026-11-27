# RealSense D405: quick test

Everything runs in the container. The only host step is the udev rule (once per machine).

```bash
make setup          # image with librealsense 2.59.1, realsense2_camera, pyrealsense2
make camera-udev    # HOST, sudo: udev rules, then re-plug the camera (USB 3 port)
make camera-list    # serial, firmware, USB type (should say 3.x)
make camera-snap    # aligned RGB + depth -> data/camera/<time>/{color,depth_mm,depth_vis}.png + meta.json
make camera-view    # live RGB, depth and 3D cloud: http://localhost:9090/?url=ws://localhost:9877
make camera-viewer  # Intel realsense-viewer GUI (run `xhost +local:` on the host first)
```

`camera-snap` prints the factory intrinsics and their offset from `configs/camera/d405.yaml`, the depth unit (D405: 0.1 mm per count; saved PNGs are converted to mm), the measured frame rate, and depth stats (valid share, median). Options: `make camera-snap CAMERA_ARGS="--frames 60 --serial <sn>"`.

## In Python
```python
from ctrl_weld.camera.realsense import Stream

# First device; Stream(..., serial="...") for a specific one.
s = Stream(848, 480, 30)
# rgb: (480, 848, 3) uint8 RGB; depth_mm: uint16 mm aligned to rgb.
rgb, depth_mm, t = s.read()
print(s.intrinsics, s.depth_unit_m)
s.close()
```
Run it with `make shell`, then `python3`.

## ROS 2
```bash
make camera                          # realsense2_camera_node as /camera, D405 profiles from the config
make camera-ros-snap                 # second terminal: one RGB + depth frame from the topics -> data/camera/ros_<time>/
```
Topics, the same as the sim (`configs/topics.yaml`):

| Topic | Content |
|---|---|
| `/camera/color/image_raw` | rgb8 |
| `/camera/color/camera_info` | intrinsics |
| `/camera/aligned_depth_to_color/image_raw` | 16UC1, mm, 0 = invalid |
| `/camera/aligned_depth_to_color/camera_info` | intrinsics |

`make real` starts the camera together with the robot. `CAMERA_ARGS="publish_tf:=true"` publishes the camera's own TF, for a standalone camera test in RViz only. On the robot the frames come from the cell URDF.

Only one process can open the camera at a time: stop `make camera` before `make camera-snap`.

## Troubleshooting
| Symptom | Check |
|---|---|
| `no RealSense device found` / `No device connected` | `lsusb \| grep 8086` and `ls /dev/video*` on the host; udev rules installed (`make camera-udev`) and camera re-plugged; cable and port. The container needs the host `/dev` and the cgroup rules for major 81 (video) and 189 (USB) from `docker/docker-compose.yml`. |
| `Permission denied` / `failed to open usb interface` | udev rules missing, or the camera was plugged in before they were installed: re-plug. |
| USB 2.x in `camera-list` | Use a USB 3 port and cable (the D405 cable must be USB-C to USB 3). Resolution and rate are limited on USB 2. |
| `Device or resource busy` | Another process (`make camera`, realsense-viewer) holds the camera. |
| Depth mostly 0 | D405 range is 7–50 cm; too close, too far or a textureless surface. |
