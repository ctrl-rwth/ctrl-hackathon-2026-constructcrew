#!/usr/bin/env bash
# Wrap a catkin-era ROS-Industrial support package as a minimal ament_cmake
# package that installs its data directories (urdf, meshes, config).
# Usage: ament_wrap.sh <src_pkg_dir> <dst_pkg_dir>
set -euo pipefail
src="$1"
dst="$2"
name="$(basename "$dst")"
mkdir -p "$dst"
dirs=()
for d in urdf meshes config; do
  if [[ -d "$src/$d" ]]; then
    cp -r "$src/$d" "$dst/$d"
    dirs+=("$d")
  fi
done
cp "$src/LICENSE" "$dst/LICENSE" 2>/dev/null || true

cat > "$dst/package.xml" <<XML
<?xml version="1.0"?>
<package format="3">
  <name>${name}</name>
  <version>0.0.0</version>
  <description>ament wrapper around ros-industrial/abb ${name} (data only).</description>
  <maintainer email="noreply@example.com">ctrl_weld</maintainer>
  <license>Apache-2.0</license>
  <buildtool_depend>ament_cmake</buildtool_depend>
  <exec_depend>xacro</exec_depend>
  <export><build_type>ament_cmake</build_type></export>
</package>
XML

cat > "$dst/CMakeLists.txt" <<CMAKE
cmake_minimum_required(VERSION 3.16)
project(${name} NONE)
find_package(ament_cmake REQUIRED)
install(DIRECTORY ${dirs[*]} DESTINATION share/\${PROJECT_NAME})
ament_package()
CMAKE
echo "wrapped ${name}: ${dirs[*]}"
