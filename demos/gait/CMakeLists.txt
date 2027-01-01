# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.20.0)
include(../common.cmake OPTIONAL)
if(NOT DEFINED ZLLM_ROOT)
  get_filename_component(ZLLM_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../.." ABSOLUTE)
  list(APPEND BOARD_ROOT "${ZLLM_ROOT}")
  list(APPEND SOC_ROOT "${ZLLM_ROOT}")
  list(APPEND DTS_ROOT "${ZLLM_ROOT}")
endif()
list(APPEND ZEPHYR_EXTRA_MODULES "${ZLLM_ROOT}")
set(SHIELD ax650x_sim CACHE STRING "AX650X camera and sensor board")
set(SUPPORTED_EMU_PLATFORMS custom)
find_package(Zephyr REQUIRED HINTS $ENV{ZEPHYR_BASE})
project(zllm_demo_gait LANGUAGES C ASM)

if(NOT WALK_POLICY_ID)
  message(FATAL_ERROR "Run ${CMAKE_CURRENT_SOURCE_DIR}/build.py to generate the reference motion")
endif()
target_compile_definitions(app PRIVATE WALK_POLICY_ID="${WALK_POLICY_ID}")
target_include_directories(app PRIVATE "${WALK_POLICY_DIR}" "${ZLLM_ROOT}/src/runtime" app communication)
target_sources(app PRIVATE app/gait.c firmware/main.c communication/frames.c "${WALK_POLICY_DIR}/control.c"
  "${ZLLM_ROOT}/src/shell/shell_root.c" "${ZLLM_ROOT}/src/runtime/zllm_tlog.c")
target_compile_options(app PRIVATE -O3 -ffp-contract=off)
get_filename_component(GAIT_WORK "${WALK_REFERENCE}" DIRECTORY)
if(EXISTS "${WALK_POLICY_DIR}/engine.c")
  target_include_directories(app PRIVATE "${GAIT_WORK}")
  target_sources(app PRIVATE firmware/planner.c
      "${WALK_POLICY_DIR}/engine.c" "${WALK_POLICY_DIR}/body.c" "${WALK_POLICY_DIR}/foothold.c"
      "${WALK_POLICY_DIR}/maneuver.c" "${WALK_POLICY_DIR}/athletics.c")
else()
  set_source_files_properties(firmware/reference.S PROPERTIES OBJECT_DEPENDS "${WALK_REFERENCE}")
  target_compile_definitions(app PRIVATE WALK_REFERENCE="${WALK_REFERENCE}")
  target_sources(app PRIVATE firmware/reference.S)
endif()
if(EXISTS "${WALK_POLICY_DIR}/vision.c")
  target_sources(app PRIVATE firmware/perception.c "${WALK_POLICY_DIR}/vision.c")
endif()
if(EXISTS "${WALK_POLICY_DIR}/navigation.c")
  target_sources(app PRIVATE "${WALK_POLICY_DIR}/navigation.c")
endif()
if(EXISTS "${WALK_POLICY_DIR}/stride.c")
  set_source_files_properties(firmware/grades.S PROPERTIES
    OBJECT_DEPENDS "${GAIT_WORK}/grades.bin"
    COMPILE_DEFINITIONS "WALK_GRADES=\"${GAIT_WORK}/grades.bin\"")
  target_sources(app PRIVATE firmware/grades.S)
endif()
add_custom_target(run_custom
  COMMAND ${CMAKE_COMMAND} -E env "WALK_WORK=${GAIT_WORK}" "TMPDIR=${GAIT_WORK}"
    "PYTHONDONTWRITEBYTECODE=1" "${Python3_EXECUTABLE}" "${CMAKE_CURRENT_SOURCE_DIR}/watch.py"
  WORKING_DIRECTORY "${CMAKE_CURRENT_SOURCE_DIR}"
  USES_TERMINAL)
add_dependencies(run_custom zephyr_final)
