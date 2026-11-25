cmake_minimum_required(VERSION 3.16)
project(orbslam3)

# The ROS 2 nodes around the ORB-SLAM3 library in this repository. The
# library itself is the package orbslam3_core at the repository root; this
# package only links it (find_package(ORB_SLAM3)) and holds no SLAM code.

set(ENV{PYTHONPATH} "/opt/ros/jazzy/lib/python3.12/site-packages/")

# colcon passes no build type, and CMake then compiles with no optimisation
# at all: Eigen and OpenCV code in the node runs tens to hundreds of times
# slower. Default to Release; pass -DCMAKE_BUILD_TYPE=Debug to override.
if(NOT CMAKE_BUILD_TYPE AND NOT CMAKE_CONFIGURATION_TYPES)
  set(CMAKE_BUILD_TYPE Release CACHE STRING "Build type" FORCE)
endif()

if(NOT CMAKE_CXX_STANDARD)
  set(CMAKE_CXX_STANDARD 17)
  set(CMAKE_CXX_STANDARD_REQUIRED ON)
endif()

if(CMAKE_COMPILER_IS_GNUCXX OR CMAKE_CXX_COMPILER_ID MATCHES "Clang")
  add_compile_options(-Wall -Wextra -Wpedantic)
endif()

find_package(ament_cmake REQUIRED)
find_package(rclcpp REQUIRED)
find_package(sensor_msgs REQUIRED)
find_package(geometry_msgs REQUIRED)
find_package(nav_msgs REQUIRED)
find_package(cv_bridge REQUIRED)
find_package(message_filters REQUIRED)
find_package(tf2 REQUIRED)
find_package(tf2_ros REQUIRED)
find_package(tf2_eigen REQUIRED)
find_package(Eigen3 REQUIRED)
find_package(OpenCV REQUIRED)
find_package(orbslam3_msgs REQUIRED)
# The library: brings its include directories, C++17, and Pangolin, OpenCV,
# DBoW2 and g2o with it.
find_package(ORB_SLAM3 REQUIRED)

include_directories(include)

add_executable(mono
  src/monocular/mono.cpp
  src/monocular/monocular-slam-node.cpp
)
ament_target_dependencies(mono rclcpp sensor_msgs cv_bridge)
target_link_libraries(mono ORB_SLAM3::ORB_SLAM3 ${OpenCV_LIBS})

add_executable(rgbd
  src/rgbd/rgbd.cpp
  src/rgbd/rgbd-slam-node.cpp
)
ament_target_dependencies(rgbd rclcpp sensor_msgs cv_bridge message_filters)
target_link_libraries(rgbd ORB_SLAM3::ORB_SLAM3 ${OpenCV_LIBS})

# The node the dense map is published from: pose, TF, map and keyframe
# topics, dense cloud and occupancy, services.
add_executable(stereo
  src/stereo/stereo.cpp
  src/stereo/stereo-slam-node.cpp
)
ament_target_dependencies(stereo
  rclcpp
  sensor_msgs
  geometry_msgs
  nav_msgs
  cv_bridge
  message_filters
  tf2
  tf2_ros
  tf2_eigen
  orbslam3_msgs
)
target_link_libraries(stereo ORB_SLAM3::ORB_SLAM3 ${OpenCV_LIBS} Eigen3::Eigen)

add_executable(stereo-inertial
  src/stereo-inertial/stereo-inertial.cpp
  src/stereo-inertial/stereo-inertial-node.cpp
)
ament_target_dependencies(stereo-inertial rclcpp sensor_msgs cv_bridge)
target_link_libraries(stereo-inertial ORB_SLAM3::ORB_SLAM3 ${OpenCV_LIBS})

install(TARGETS mono rgbd stereo stereo-inertial
  DESTINATION lib/${PROJECT_NAME})

# The camera and SLAM settings files, at share/orbslam3/config
install(DIRECTORY config
  DESTINATION share/${PROJECT_NAME})

ament_package()
