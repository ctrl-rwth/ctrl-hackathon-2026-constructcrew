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

COPY docker/entrypoint.sh /entrypoint.sh
RUN chmod 0755 /entrypoint.sh /opt/ament_wrap.sh \
    && mkdir -p /tmp/home && chmod 1777 /tmp/home

WORKDIR /ws
ENTRYPOINT ["/entrypoint.sh"]
CMD ["bash"]
