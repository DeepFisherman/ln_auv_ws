cmake_minimum_required(VERSION 3.8)
project(helix_revolute)

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(gazebo REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(std_msgs REQUIRED)
find_package(robot_state_publisher REQUIRED)
find_package(rviz2 REQUIRED)
find_package(gazebo_ros REQUIRED)

add_library(helix_mid_yaw_joint_control SHARED
  src/mid_yaw_joint_control_plugin.cpp
)

target_include_directories(helix_mid_yaw_joint_control PRIVATE
  ${gazebo_INCLUDE_DIRS}
)

target_link_libraries(helix_mid_yaw_joint_control
  ${gazebo_LIBRARIES}
)

ament_target_dependencies(helix_mid_yaw_joint_control
  gazebo_ros
  rclcpp
  sensor_msgs
  std_msgs
)

install(TARGETS helix_mid_yaw_joint_control
  LIBRARY DESTINATION lib
)

install(DIRECTORY launch config meshes urdf
    DESTINATION share/${PROJECT_NAME})

install(PROGRAMS
  scripts/helix_keyboard_teleop.py
  DESTINATION lib/${PROJECT_NAME}
)

if(BUILD_TESTING)
  find_package(ament_lint_auto REQUIRED)
  set(ament_cmake_copyright_FOUND TRUE)
  set(ament_cmake_cpplint_FOUND TRUE)
  ament_lint_auto_find_test_dependencies()
endif()

ament_package()
