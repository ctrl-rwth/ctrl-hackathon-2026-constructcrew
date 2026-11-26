cmake_minimum_required(VERSION 3.16)
project(ctrl_weld_interfaces)

find_package(ament_cmake REQUIRED)
find_package(rosidl_default_generators REQUIRED)
find_package(std_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)

rosidl_generate_interfaces(${PROJECT_NAME}
  "msg/Bar.msg"
  "msg/Crossing.msg"
  "msg/CrossingArray.msg"
  "msg/CageModel.msg"
  DEPENDENCIES std_msgs geometry_msgs
)

ament_package()
