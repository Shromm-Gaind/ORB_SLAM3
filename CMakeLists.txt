cmake_minimum_required(VERSION 3.16)
project(ORB_SLAM3 VERSION 1.0.0 LANGUAGES C CXX)

IF(NOT CMAKE_BUILD_TYPE)
  SET(CMAKE_BUILD_TYPE Release)
ENDIF()

# Compiling this library takes several gigabytes per source file, and a
# build tool that starts one compile per core (colcon does) can exhaust a
# machine's memory. So the compiler is run through a launcher that lets at
# most ORB_SLAM3_COMPILE_JOBS run at once: by default one per 4 GB of RAM,
# and never more than the cores. 0 turns the limit off.
cmake_host_system_information(RESULT _orb_ram_mb QUERY TOTAL_PHYSICAL_MEMORY)
cmake_host_system_information(RESULT _orb_cores QUERY NUMBER_OF_LOGICAL_CORES)
math(EXPR _orb_jobs "${_orb_ram_mb} / 4096")
if(_orb_jobs LESS 1)
  set(_orb_jobs 1)
endif()
if(_orb_jobs GREATER _orb_cores)
  set(_orb_jobs ${_orb_cores})
endif()
set(ORB_SLAM3_COMPILE_JOBS ${_orb_jobs} CACHE STRING
    "Most compiles to run at once (default: one per 4 GB of RAM); 0 = no limit")
if(ORB_SLAM3_COMPILE_JOBS GREATER 0 AND NOT CMAKE_CXX_COMPILER_LAUNCHER AND UNIX)
  set(CMAKE_CXX_COMPILER_LAUNCHER ${CMAKE_CURRENT_SOURCE_DIR}/cmake/limit_jobs.sh ${ORB_SLAM3_COMPILE_JOBS})
  set(CMAKE_C_COMPILER_LAUNCHER ${CMAKE_CXX_COMPILER_LAUNCHER})
  message(STATUS "Compiles limited to ${ORB_SLAM3_COMPILE_JOBS} at once (${_orb_ram_mb} MB RAM); -DORB_SLAM3_COMPILE_JOBS=<n> to change")
endif()

MESSAGE("Build type: " ${CMAKE_BUILD_TYPE})

set(CMAKE_C_FLAGS "${CMAKE_C_FLAGS}  -Wall   -O3")
set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -Wall   -O3")
set(CMAKE_C_FLAGS_RELEASE "${CMAKE_C_FLAGS_RELEASE} -march=native")
set(CMAKE_CXX_FLAGS_RELEASE "${CMAKE_CXX_FLAGS_RELEASE} -march=native")

# HYBRID FRONTEND: C++17 required — SpatialDescriptorMatcher.h uses
# std::optional. ORB-SLAM3 itself builds clean at 17.
include(CheckCXXCompilerFlag)
CHECK_CXX_COMPILER_FLAG("-std=c++17" COMPILER_SUPPORTS_CXX17)
CHECK_CXX_COMPILER_FLAG("-std=c++14" COMPILER_SUPPORTS_CXX14)
if(COMPILER_SUPPORTS_CXX17)
   set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -std=c++17")
   add_definitions(-DCOMPILEDWITHC17)
   add_definitions(-DCOMPILEDWITHC14)   # keep existing #ifdef blocks alive
   message(STATUS "Using flag -std=c++17.")
elseif(COMPILER_SUPPORTS_CXX14)
   set(CMAKE_CXX_FLAGS "${CMAKE_CXX_FLAGS} -std=c++14")
   add_definitions(-DCOMPILEDWITHC14)
   message(STATUS "Using flag -std=c++14 — hybrid modules will NOT compile.")
else()
   message(FATAL_ERROR "Compiler ${CMAKE_CXX_COMPILER} lacks C++14/17 support.")
endif()


LIST(APPEND CMAKE_MODULE_PATH ${PROJECT_SOURCE_DIR}/cmake_modules)

find_package(OpenCV 4.2)
   if(NOT OpenCV_FOUND)
      message(FATAL_ERROR "OpenCV > 4.2 not found.")
   endif()

MESSAGE("OPENCV VERSION:")
MESSAGE(${OpenCV_VERSION})

find_package(Eigen3 3.1.0 REQUIRED)
find_package(Pangolin REQUIRED)
find_package(realsense2)

include_directories(
${PROJECT_SOURCE_DIR}
${PROJECT_SOURCE_DIR}/include
${PROJECT_SOURCE_DIR}/include/CameraModels
${PROJECT_SOURCE_DIR}/Thirdparty/Sophus
${EIGEN3_INCLUDE_DIR}
${Pangolin_INCLUDE_DIRS}
)

set(CMAKE_LIBRARY_OUTPUT_DIRECTORY ${PROJECT_SOURCE_DIR}/lib)

file(GLOB_RECURSE SRC_FILES CONFIGURE_DEPENDS
  ${CMAKE_CURRENT_SOURCE_DIR}/src/*.cc
  ${CMAKE_CURRENT_SOURCE_DIR}/src/*.cpp
)

file(GLOB_RECURSE HEADER_FILES CONFIGURE_DEPENDS
  ${CMAKE_CURRENT_SOURCE_DIR}/include/*.h
)

# The stereo matcher's GPU backend is SYCL and needs AdaptiveCpp's compiler,
# so it is built as its own small library (below) and kept out of this one.
list(FILTER SRC_FILES EXCLUDE REGEX "/StereoDepthSycl\\.cc$")

add_library(${PROJECT_NAME} SHARED
  ${SRC_FILES}
  ${HEADER_FILES}
)

# Stereo matching on the GPU, for DenseMapping.stereo.backend: "sycl".
#   cmake .. -DORB_SLAM3_STEREO_SYCL=ON -DAdaptiveCpp_DIR=<acpp prefix>/lib/cmake/AdaptiveCpp
# AdaptiveCpp's default "generic" target compiles the kernels at run time
# for whichever device it finds (its CUDA backend, for an NVIDIA card).
# On by default where AdaptiveCpp is found (CMAKE_PREFIX_PATH, AdaptiveCpp_DIR,
# or /opt/adaptivecpp); pass -DORB_SLAM3_STEREO_SYCL=OFF to leave it out.
find_package(AdaptiveCpp CONFIG QUIET PATHS /opt/adaptivecpp)
option(ORB_SLAM3_STEREO_SYCL "Build the stereo matcher's SYCL (GPU) backend; needs AdaptiveCpp" ${AdaptiveCpp_FOUND})
if(ORB_SLAM3_STEREO_SYCL)
  find_package(AdaptiveCpp CONFIG REQUIRED PATHS /opt/adaptivecpp)
  add_library(${PROJECT_NAME}_stereo_sycl SHARED src/StereoDepthSycl.cc)
  add_sycl_to_target(TARGET ${PROJECT_NAME}_stereo_sycl SOURCES src/StereoDepthSycl.cc)
  if(CMAKE_CXX_COMPILER_ID STREQUAL "GNU")
    execute_process(COMMAND ${CMAKE_CXX_COMPILER} -print-libgcc-file-name
      OUTPUT_VARIABLE ORB_SLAM3_HOST_LIBGCC OUTPUT_STRIP_TRAILING_WHITESPACE)
    get_filename_component(ORB_SLAM3_HOST_GCC_DIR "${ORB_SLAM3_HOST_LIBGCC}" DIRECTORY)
    target_compile_options(${PROJECT_NAME}_stereo_sycl PRIVATE --gcc-install-dir=${ORB_SLAM3_HOST_GCC_DIR})
  endif()
  target_compile_definitions(${PROJECT_NAME} PRIVATE ORB_SLAM3_STEREO_SYCL)
  target_link_libraries(${PROJECT_NAME} PUBLIC ${PROJECT_NAME}_stereo_sycl)
  message(STATUS "Stereo matcher: SYCL backend ON (AdaptiveCpp ${AdaptiveCpp_VERSION})")
else()
  message(STATUS "Stereo matcher: SYCL backend OFF (CPU only)")
endif()

# DBoW2 and g2o are built here as part of this project (targets DBoW2 and
# g2o), so a build from a clean checkout needs no separate step for them.
add_subdirectory(Thirdparty/DBoW2)
add_subdirectory(Thirdparty/g2o)

target_link_libraries(${PROJECT_NAME} PUBLIC
${OpenCV_LIBS}
${EIGEN3_LIBS}
${Pangolin_LIBRARIES}
DBoW2
g2o
-lboost_serialization
-lcrypto
)

# What a project that links ORB_SLAM3::ORB_SLAM3 needs to compile against it:
# the headers include each other and the bundled DBoW2, g2o and Sophus by
# paths relative to the repository root, so the installed tree keeps that shape
# under include/ORB_SLAM3.
target_include_directories(${PROJECT_NAME} PUBLIC
  $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}>
  $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include>
  $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/include/CameraModels>
  $<BUILD_INTERFACE:${PROJECT_SOURCE_DIR}/Thirdparty/Sophus>
  $<INSTALL_INTERFACE:include/ORB_SLAM3>
  $<INSTALL_INTERFACE:include/ORB_SLAM3/include>
  $<INSTALL_INTERFACE:include/ORB_SLAM3/include/CameraModels>
  $<INSTALL_INTERFACE:include/ORB_SLAM3/Thirdparty/Sophus>
)
target_include_directories(${PROJECT_NAME} SYSTEM PUBLIC
  ${EIGEN3_INCLUDE_DIR}
  ${OpenCV_INCLUDE_DIRS}
  ${Pangolin_INCLUDE_DIRS}
)
target_compile_features(${PROJECT_NAME} PUBLIC cxx_std_17)

# If RealSense SDK is found the library is added and its examples compiled
if(realsense2_FOUND)
    include_directories(${PROJECT_NAME}
    ${realsense_INCLUDE_DIR}
    )
    target_link_libraries(${PROJECT_NAME} PUBLIC
    ${realsense2_LIBRARY}
    )
endif()

# The example programs (Examples/, Examples_old/). On by default for a plain
# CMake build; a colcon workspace turns them off (colcon.pkg).
option(ORB_SLAM3_BUILD_BRIDGE "Build orbslam3_bridge: ORB-SLAM3 on a stereo stream, without ROS (bridge/README.md)" ON)
if(ORB_SLAM3_BUILD_BRIDGE)
  add_executable(orbslam3_bridge bridge/stream_bridge.cc)
  target_link_libraries(orbslam3_bridge ${PROJECT_NAME})
  set_target_properties(orbslam3_bridge PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
  install(TARGETS orbslam3_bridge RUNTIME DESTINATION bin)
  add_executable(occupancy_replay bridge/occupancy_replay.cc)
  target_link_libraries(occupancy_replay ${PROJECT_NAME})
  set_target_properties(occupancy_replay PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
  add_executable(surface_replay bridge/surface_replay.cc)
  target_link_libraries(surface_replay ${PROJECT_NAME})
  set_target_properties(surface_replay PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
  add_executable(stereo_bench bridge/stereo_bench.cc)
  target_link_libraries(stereo_bench ${PROJECT_NAME})
  set_target_properties(stereo_bench PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
  add_executable(stereo_truth bridge/stereo_truth.cc)
  target_link_libraries(stereo_truth ${PROJECT_NAME})
  set_target_properties(stereo_truth PROPERTIES RUNTIME_OUTPUT_DIRECTORY ${CMAKE_BINARY_DIR}/bin)
endif()

option(ORB_SLAM3_BUILD_EXAMPLES "Build the example programs" ON)
if(ORB_SLAM3_BUILD_EXAMPLES)

# RGB-D examples
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${PROJECT_SOURCE_DIR}/Examples/RGB-D)

add_executable(rgbd_tum
        Examples/RGB-D/rgbd_tum.cc)
target_link_libraries(rgbd_tum ${PROJECT_NAME})

if(realsense2_FOUND)
    add_executable(rgbd_realsense_D435i
            Examples/RGB-D/rgbd_realsense_D435i.cc)
    target_link_libraries(rgbd_realsense_D435i ${PROJECT_NAME})
endif()


# RGB-D inertial examples
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${PROJECT_SOURCE_DIR}/Examples/RGB-D-Inertial)

if(realsense2_FOUND)
    add_executable(rgbd_inertial_realsense_D435i
            Examples/RGB-D-Inertial/rgbd_inertial_realsense_D435i.cc)
    target_link_libraries(rgbd_inertial_realsense_D435i ${PROJECT_NAME})
endif()

#Stereo examples
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${PROJECT_SOURCE_DIR}/Examples/Stereo)

add_executable(stereo_kitti
        Examples/Stereo/stereo_kitti.cc)
target_link_libraries(stereo_kitti ${PROJECT_NAME})

add_executable(stereo_euroc
        Examples/Stereo/stereo_euroc.cc)
target_link_libraries(stereo_euroc ${PROJECT_NAME})

add_executable(stereo_tum_vi
        Examples/Stereo/stereo_tum_vi.cc)
target_link_libraries(stereo_tum_vi ${PROJECT_NAME})

if(realsense2_FOUND)
    add_executable(stereo_realsense_t265
            Examples/Stereo/stereo_realsense_t265.cc)
    target_link_libraries(stereo_realsense_t265 ${PROJECT_NAME})

    add_executable(stereo_realsense_D435i
            Examples/Stereo/stereo_realsense_D435i.cc)
    target_link_libraries(stereo_realsense_D435i ${PROJECT_NAME})
endif()

#Monocular examples
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${PROJECT_SOURCE_DIR}/Examples/Monocular)

add_executable(mono_tum
        Examples/Monocular/mono_tum.cc)
target_link_libraries(mono_tum ${PROJECT_NAME})

add_executable(mono_kitti
        Examples/Monocular/mono_kitti.cc)
target_link_libraries(mono_kitti ${PROJECT_NAME})

add_executable(mono_euroc
        Examples/Monocular/mono_euroc.cc)
target_link_libraries(mono_euroc ${PROJECT_NAME})

add_executable(mono_tum_vi
        Examples/Monocular/mono_tum_vi.cc)
target_link_libraries(mono_tum_vi ${PROJECT_NAME})

if(realsense2_FOUND)
    add_executable(mono_realsense_t265
            Examples/Monocular/mono_realsense_t265.cc)
    target_link_libraries(mono_realsense_t265 ${PROJECT_NAME})

    add_executable(mono_realsense_D435i
            Examples/Monocular/mono_realsense_D435i.cc)
    target_link_libraries(mono_realsense_D435i ${PROJECT_NAME})
endif()

#Monocular inertial examples
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${PROJECT_SOURCE_DIR}/Examples/Monocular-Inertial)

add_executable(mono_inertial_euroc
        Examples/Monocular-Inertial/mono_inertial_euroc.cc)
target_link_libraries(mono_inertial_euroc ${PROJECT_NAME})

add_executable(mono_inertial_tum_vi
        Examples/Monocular-Inertial/mono_inertial_tum_vi.cc)
target_link_libraries(mono_inertial_tum_vi ${PROJECT_NAME})

if(realsense2_FOUND)
    add_executable(mono_inertial_realsense_t265
            Examples/Monocular-Inertial/mono_inertial_realsense_t265.cc)
    target_link_libraries(mono_inertial_realsense_t265 ${PROJECT_NAME})

    add_executable(mono_inertial_realsense_D435i
            Examples/Monocular-Inertial/mono_inertial_realsense_D435i.cc)
    target_link_libraries(mono_inertial_realsense_D435i ${PROJECT_NAME})
endif()

#Stereo Inertial examples
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${PROJECT_SOURCE_DIR}/Examples/Stereo-Inertial)

add_executable(stereo_inertial_euroc
        Examples/Stereo-Inertial/stereo_inertial_euroc.cc)
target_link_libraries(stereo_inertial_euroc ${PROJECT_NAME})

add_executable(stereo_inertial_tum_vi
        Examples/Stereo-Inertial/stereo_inertial_tum_vi.cc)
target_link_libraries(stereo_inertial_tum_vi ${PROJECT_NAME})

if(realsense2_FOUND)
    add_executable(stereo_inertial_realsense_t265
            Examples/Stereo-Inertial/stereo_inertial_realsense_t265.cc)
    target_link_libraries(stereo_inertial_realsense_t265 ${PROJECT_NAME})

    add_executable(stereo_inertial_realsense_D435i
            Examples/Stereo-Inertial/stereo_inertial_realsense_D435i.cc)
    target_link_libraries(stereo_inertial_realsense_D435i ${PROJECT_NAME})
endif()

set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${PROJECT_SOURCE_DIR}/Examples/Calibration)
if(realsense2_FOUND)
    add_executable(recorder_realsense_D435i
            Examples/Calibration/recorder_realsense_D435i.cc)
    target_link_libraries(recorder_realsense_D435i ${PROJECT_NAME})

    add_executable(recorder_realsense_T265
            Examples/Calibration/recorder_realsense_T265.cc)
    target_link_libraries(recorder_realsense_T265 ${PROJECT_NAME})
endif()

#Old examples

# RGB-D examples
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${PROJECT_SOURCE_DIR}/Examples_old/RGB-D)

add_executable(rgbd_tum_old
        Examples_old/RGB-D/rgbd_tum.cc)
target_link_libraries(rgbd_tum_old ${PROJECT_NAME})

if(realsense2_FOUND)
    add_executable(rgbd_realsense_D435i_old
            Examples_old/RGB-D/rgbd_realsense_D435i.cc)
    target_link_libraries(rgbd_realsense_D435i_old ${PROJECT_NAME})
endif()


# RGB-D inertial examples
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${PROJECT_SOURCE_DIR}/Examples_old/RGB-D-Inertial)

if(realsense2_FOUND)
    add_executable(rgbd_inertial_realsense_D435i_old
            Examples_old/RGB-D-Inertial/rgbd_inertial_realsense_D435i.cc)
    target_link_libraries(rgbd_inertial_realsense_D435i_old ${PROJECT_NAME})
endif()

#Stereo examples
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${PROJECT_SOURCE_DIR}/Examples_old/Stereo)

add_executable(stereo_kitti_old
        Examples_old/Stereo/stereo_kitti.cc)
target_link_libraries(stereo_kitti_old ${PROJECT_NAME})

add_executable(stereo_euroc_old
        Examples_old/Stereo/stereo_euroc.cc)
target_link_libraries(stereo_euroc_old ${PROJECT_NAME})

add_executable(stereo_tum_vi_old
        Examples_old/Stereo/stereo_tum_vi.cc)
target_link_libraries(stereo_tum_vi_old ${PROJECT_NAME})

if(realsense2_FOUND)
    add_executable(stereo_realsense_t265_old
            Examples_old/Stereo/stereo_realsense_t265.cc)
    target_link_libraries(stereo_realsense_t265_old ${PROJECT_NAME})

    add_executable(stereo_realsense_D435i_old
            Examples_old/Stereo/stereo_realsense_D435i.cc)
    target_link_libraries(stereo_realsense_D435i_old ${PROJECT_NAME})
endif()

#Monocular examples
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${PROJECT_SOURCE_DIR}/Examples_old/Monocular)

add_executable(mono_tum_old
        Examples_old/Monocular/mono_tum.cc)
target_link_libraries(mono_tum_old ${PROJECT_NAME})

add_executable(mono_kitti_old
        Examples_old/Monocular/mono_kitti.cc)
target_link_libraries(mono_kitti_old ${PROJECT_NAME})

add_executable(mono_euroc_old
        Examples_old/Monocular/mono_euroc.cc)
target_link_libraries(mono_euroc_old ${PROJECT_NAME})

add_executable(mono_tum_vi_old
        Examples_old/Monocular/mono_tum_vi.cc)
target_link_libraries(mono_tum_vi_old ${PROJECT_NAME})

if(realsense2_FOUND)
    add_executable(mono_realsense_t265_old
            Examples_old/Monocular/mono_realsense_t265.cc)
    target_link_libraries(mono_realsense_t265_old ${PROJECT_NAME})

    add_executable(mono_realsense_D435i_old
            Examples_old/Monocular/mono_realsense_D435i.cc)
    target_link_libraries(mono_realsense_D435i_old ${PROJECT_NAME})
endif()

#Monocular inertial examples
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${PROJECT_SOURCE_DIR}/Examples_old/Monocular-Inertial)

add_executable(mono_inertial_euroc_old
        Examples_old/Monocular-Inertial/mono_inertial_euroc.cc)
target_link_libraries(mono_inertial_euroc_old ${PROJECT_NAME})

add_executable(mono_inertial_tum_vi_old
        Examples_old/Monocular-Inertial/mono_inertial_tum_vi.cc)
target_link_libraries(mono_inertial_tum_vi_old ${PROJECT_NAME})

if(realsense2_FOUND)
    add_executable(mono_inertial_realsense_t265_old
            Examples_old/Monocular-Inertial/mono_inertial_realsense_t265.cc)
    target_link_libraries(mono_inertial_realsense_t265_old ${PROJECT_NAME})

    add_executable(mono_inertial_realsense_D435i_old
            Examples_old/Monocular-Inertial/mono_inertial_realsense_D435i.cc)
    target_link_libraries(mono_inertial_realsense_D435i_old ${PROJECT_NAME})
endif()

#Stereo Inertial examples
set(CMAKE_RUNTIME_OUTPUT_DIRECTORY ${PROJECT_SOURCE_DIR}/Examples_old/Stereo-Inertial)

add_executable(stereo_inertial_euroc_old
        Examples_old/Stereo-Inertial/stereo_inertial_euroc.cc)
target_link_libraries(stereo_inertial_euroc_old ${PROJECT_NAME})

add_executable(stereo_inertial_tum_vi_old
        Examples_old/Stereo-Inertial/stereo_inertial_tum_vi.cc)
target_link_libraries(stereo_inertial_tum_vi_old ${PROJECT_NAME})

if(realsense2_FOUND)
    add_executable(stereo_inertial_realsense_t265_old
            Examples_old/Stereo-Inertial/stereo_inertial_realsense_t265.cc)
    target_link_libraries(stereo_inertial_realsense_t265_old ${PROJECT_NAME})

    add_executable(stereo_inertial_realsense_D435i_old
            Examples_old/Stereo-Inertial/stereo_inertial_realsense_D435i.cc)
    target_link_libraries(stereo_inertial_realsense_D435i_old ${PROJECT_NAME})
endif()

endif() # ORB_SLAM3_BUILD_EXAMPLES

# ---------------------------------------------------------------------
# Install and export, so other projects (the ROS 2 node in ros2/, a planner)
# use the library with
#     find_package(ORB_SLAM3 REQUIRED)
#     target_link_libraries(<target> ORB_SLAM3::ORB_SLAM3)
# ---------------------------------------------------------------------
include(CMakePackageConfigHelpers)

set(ORB_SLAM3_INSTALL_TARGETS ${PROJECT_NAME} DBoW2 g2o)
if(ORB_SLAM3_STEREO_SYCL)
  list(APPEND ORB_SLAM3_INSTALL_TARGETS ${PROJECT_NAME}_stereo_sycl)
endif()
# Installed, the libraries find each other beside themselves and keep the
# paths of what they were linked against (Pangolin, AdaptiveCpp).
set_target_properties(${ORB_SLAM3_INSTALL_TARGETS} PROPERTIES
  INSTALL_RPATH "$ORIGIN"
  INSTALL_RPATH_USE_LINK_PATH TRUE)

install(TARGETS ${ORB_SLAM3_INSTALL_TARGETS}
  EXPORT ORB_SLAM3Targets
  LIBRARY DESTINATION lib
  ARCHIVE DESTINATION lib
  RUNTIME DESTINATION bin)

install(DIRECTORY include/
  DESTINATION include/ORB_SLAM3/include
  FILES_MATCHING PATTERN "*.h" PATTERN "*.hpp")
install(DIRECTORY Thirdparty/DBoW2/DBoW2 Thirdparty/DBoW2/DUtils
  DESTINATION include/ORB_SLAM3/Thirdparty/DBoW2
  FILES_MATCHING PATTERN "*.h" PATTERN "*.hpp")
install(DIRECTORY Thirdparty/g2o/g2o
  DESTINATION include/ORB_SLAM3/Thirdparty/g2o
  FILES_MATCHING PATTERN "*.h" PATTERN "*.hpp")
install(FILES Thirdparty/g2o/config.h
  DESTINATION include/ORB_SLAM3/Thirdparty/g2o)
install(DIRECTORY Thirdparty/Sophus/sophus
  DESTINATION include/ORB_SLAM3/Thirdparty/Sophus
  FILES_MATCHING PATTERN "*.h" PATTERN "*.hpp")

install(EXPORT ORB_SLAM3Targets
  NAMESPACE ORB_SLAM3::
  DESTINATION lib/cmake/ORB_SLAM3)

configure_package_config_file(cmake/ORB_SLAM3Config.cmake.in
  ${CMAKE_CURRENT_BINARY_DIR}/ORB_SLAM3Config.cmake
  INSTALL_DESTINATION lib/cmake/ORB_SLAM3)
write_basic_package_version_file(
  ${CMAKE_CURRENT_BINARY_DIR}/ORB_SLAM3ConfigVersion.cmake
  COMPATIBILITY SameMajorVersion)
install(FILES
  ${CMAKE_CURRENT_BINARY_DIR}/ORB_SLAM3Config.cmake
  ${CMAKE_CURRENT_BINARY_DIR}/ORB_SLAM3ConfigVersion.cmake
  DESTINATION lib/cmake/ORB_SLAM3)

# For a ROS 2 workspace: lets colcon and ament see the package.
install(FILES package.xml DESTINATION share/orbslam3_core)
