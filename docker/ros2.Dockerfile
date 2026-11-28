# syntax=docker/dockerfile:1
# ROS 2 Jazzy (Ubuntu 24.04) + MoveIt 2 + ros2_control + MuJoCo + Open3D + Rerun.
# The image holds DEPENDENCIES ONLY. The repo is bind-mounted at /ws at runtime
# and our colcon workspace is built into /ws/ros2_ws/{build,install,log}
# (`make build`), so every git worktree shares this one image.
# Pins and their rationale: docs/VERSIONS.md.
FROM osrf/ros:jazzy-desktop

ENV DEBIAN_FRONTEND=noninteractive \
    ROS_DISTRO=jazzy \
    RMW_IMPLEMENTATION=rmw_cyclonedds_cpp \
    MUJOCO_GL=egl \
    PYTHONUNBUFFERED=1

# ROS packages: motion planning, control, description tooling, bags, DDS.
# Headless-render libraries for MuJoCo (EGL / OSMesa / GLFW for the viewer).
RUN apt-get update && apt-get install -y --no-install-recommends \
      ros-jazzy-moveit \
      ros-jazzy-moveit-py \
      ros-jazzy-pick-ik \
      ros-jazzy-ros2-control \
      ros-jazzy-ros2-controllers \
      ros-jazzy-xacro \
      ros-jazzy-robot-state-publisher \
      ros-jazzy-joint-state-publisher \
      ros-jazzy-rmw-cyclonedds-cpp \
      ros-jazzy-rosbag2-storage-mcap \
      ros-jazzy-launch-testing-ament-cmake \
      ros-jazzy-launch-pytest \
      python3-colcon-common-extensions \
      python3-vcstool \
      python3-venv python3-pip \
      git curl ca-certificates \
      libpoco-dev libprotobuf-dev protobuf-compiler \
      libboost-regex-dev libboost-system-dev libboost-thread-dev \
      libegl1 libgl1 libglx0 libopengl0 libosmesa6 libglfw3 \
      libx11-6 libxext6 libxrender1 libxrandr2 libxinerama1 libxcursor1 libxi6 \
    && rm -rf /var/lib/apt/lists/*

# Pinned Python packages in a venv on top of the apt ROS Python.
# --system-site-packages keeps rclpy and message modules importable.
# numpy stays at Jazzy's apt version (1.26.4): ROS message C extensions are
# built against numpy 1.x and break under numpy 2. That is also why Rerun is
# pinned to 0.22.1, the last release that accepts numpy 1.x (ADR-002).
RUN python3 -m venv --system-site-packages /opt/venv \
    && /opt/venv/bin/pip install --no-cache-dir --upgrade pip "setuptools<80" wheel \
    && /opt/venv/bin/pip install --no-cache-dir \
      numpy==1.26.4 \
      mujoco==4.0.1 \
      open3d==0.20.0 \
      rerun-sdk==0.22.1 \
      pyarrow==21.0.0 \
      scipy==1.16.3 \
      scikit-image==0.25.2 \
      opencv-python-headless==4.10.0.84 \
      trimesh==4.8.3 \
      pyyaml \
      protobuf==4.21.12 \
      pytest==8.4.2 \
      ruff==0.17.6

# ABB GoFa CRB 15000 description from ros-industrial/abb (ros2 branch, pinned).
# Those packages are still catkin, so we copy their urdf/meshes/config into
# minimal ament_cmake wrappers and build them into an underlay at /opt/abb_ws.
# `$(find abb_resources)` and `package://abb_crb15000_support/...` then resolve.
ARG ABB_REPO=https://github.com/ros-industrial/abb.git
ARG ABB_COMMIT=45f4769d826cf3ac62a65495f2db67b78b0c81df
COPY docker/ament_wrap.sh /opt/ament_wrap.sh
RUN git clone --filter=blob:none "${ABB_REPO}" /tmp/abb \
    && git -C /tmp/abb checkout "${ABB_COMMIT}" \
    && mkdir -p /opt/abb_ws/src \
    && bash /opt/ament_wrap.sh /tmp/abb/abb_resources /opt/abb_ws/src/abb_resources \
    && bash /opt/ament_wrap.sh /tmp/abb/abb_crb15000_support /opt/abb_ws/src/abb_crb15000_support \
    && rm -rf /tmp/abb \
    && bash -c 'source /opt/ros/jazzy/setup.bash \
         && cd /opt/abb_ws && colcon build --event-handlers console_direct+' \
    && rm -rf /opt/abb_ws/build /opt/abb_ws/log

# ABB real-robot driver (ADR-006): abb_ros2's ros2_control plugin
# abb_hardware_interface on top of abb_libegm (EGM, UDP + protobuf), abb_librws and
# abb_egm_rws_managers. Not released for Jazzy, so built from pinned sources into
# the same /opt/abb_ws underlay. Only abb_hardware_interface is taken from abb_ros2
# (its bringup/robot configs are IRB 1200 specific; ours live in ctrl_weld_bringup).
# docker/patches/abb_hardware_interface-valid-state.patch (ADR-008): do not copy a
# not-yet-valid (all-zero) EGM state into the commands on activation.
COPY docker/patches /opt/patches
ARG ABB_ROS2_COMMIT=e6486f7409073cdb2a10d6878bb50191dd50172b
ARG ABB_LIBEGM_COMMIT=2c9350abfb67131cae796805fed8cd6eeb2ab7f9
ARG ABB_LIBRWS_COMMIT=9ba08371482f3975f364011db9b1368fa0fc6b32
ARG ABB_EGM_RWS_MANAGERS_COMMIT=7e554e53b415df1bbd743392b84a055c499b63d2
RUN set -e; cd /tmp \
    && for spec in "abb_libegm ${ABB_LIBEGM_COMMIT}" "abb_librws ${ABB_LIBRWS_COMMIT}" \
                   "abb_egm_rws_managers ${ABB_EGM_RWS_MANAGERS_COMMIT}"; do \
         set -- $spec; \
         git clone --filter=blob:none "https://github.com/ros-industrial/$1.git" "/opt/abb_ws/src/$1"; \
         git -C "/opt/abb_ws/src/$1" checkout -q "$2"; \
       done \
    && git clone --filter=blob:none https://github.com/PickNikRobotics/abb_ros2.git /tmp/abb_ros2 \
    && git -C /tmp/abb_ros2 checkout -q "${ABB_ROS2_COMMIT}" \
    && cp -r /tmp/abb_ros2/abb_hardware_interface /opt/abb_ws/src/ \
    && (cd /opt/abb_ws/src && patch -p1 < /opt/patches/abb_hardware_interface-valid-state.patch) \
    && cp /tmp/abb_ros2/LICENSE /opt/abb_ws/src/abb_hardware_interface/LICENSE \
    && rm -rf /tmp/abb_ros2 \
    && bash -c 'source /opt/ros/jazzy/setup.bash && cd /opt/abb_ws \
         && colcon build --event-handlers console_direct+ --cmake-args -DCMAKE_BUILD_TYPE=Release \
              --packages-select abb_libegm abb_librws abb_egm_rws_managers abb_hardware_interface' \
    && rm -rf /opt/abb_ws/build /opt/abb_ws/log

# Intel RealSense D405 (wrist camera, ADR-007): librealsense 2.59.1 with
# tools (rs-enumerate-devices, realsense-viewer) and the realsense2_camera ROS 2
# node from the ROS apt repo, plus the matching pyrealsense2 wheel in the venv.
# This librealsense uses the kernel V4L2 backend (/dev/video*) plus raw USB; the
# container gets both via docker-compose.yml, and the host needs
# docker/udev/99-realsense-libusb.rules (`make camera-udev`).
RUN apt-get update && apt-get install -y --no-install-recommends \
      ros-jazzy-librealsense2=2.59.1-* \
      ros-jazzy-realsense2-camera=4.59.1-* \
      ros-jazzy-realsense2-description=4.59.1-* \
      usbutils \
    && rm -rf /var/lib/apt/lists/* \
    && /opt/venv/bin/pip install --no-cache-dir pyrealsense2==2.59.1.11053

# IFC rebar reader/writer (ctrl_weld.cage.ifc, ADR-009). Its own layer so adding
# it does not rebuild the main venv; numpy stays pinned at 1.26.4 (ADR-002).
RUN /opt/venv/bin/pip install --no-cache-dir ifcopenshell==0.9.0.post1 numpy==1.26.4

COPY docker/entrypoint.sh /entrypoint.sh
RUN chmod 0755 /entrypoint.sh /opt/ament_wrap.sh \
    && mkdir -p /tmp/home && chmod 1777 /tmp/home

WORKDIR /ws
ENTRYPOINT ["/entrypoint.sh"]
CMD ["bash"]
