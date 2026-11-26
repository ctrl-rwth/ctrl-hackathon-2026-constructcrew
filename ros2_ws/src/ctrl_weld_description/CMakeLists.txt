cmake_minimum_required(VERSION 3.16)
project(ctrl_weld_description NONE)

find_package(ament_cmake REQUIRED)

install(DIRECTORY urdf launch config DESTINATION share/${PROJECT_NAME})

if(BUILD_TESTING)
  find_package(ament_cmake_pytest REQUIRED)
  ament_add_pytest_test(test_cell_description test/test_cell_description.py
    TIMEOUT 300)
endif()

ament_package()
