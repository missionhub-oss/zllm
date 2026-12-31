# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.20.0)
get_filename_component(ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../.." ABSOLUTE)
list(APPEND BOARD_ROOT "${ROOT}")
list(APPEND SOC_ROOT "${ROOT}")
list(APPEND DTS_ROOT "${ROOT}")
find_package(Zephyr REQUIRED HINTS $ENV{ZEPHYR_BASE})
project(zllm_human_walk LANGUAGES C ASM)

if(NOT EXISTS "${WALK_REFERENCE}" OR NOT WALK_POLICY_ID)
  message(FATAL_ERROR "Run ${CMAKE_CURRENT_SOURCE_DIR}/../build.py to generate the reference motion")
endif()
set_source_files_properties(reference.S PROPERTIES OBJECT_DEPENDS "${WALK_REFERENCE}")
target_compile_definitions(app PRIVATE WALK_REFERENCE="${WALK_REFERENCE}" WALK_POLICY_ID="${WALK_POLICY_ID}")
target_include_directories(app PRIVATE "${WALK_POLICY_DIR}" "${ROOT}/src/runtime")
target_sources(app PRIVATE main.c reference.S frames.c "${WALK_POLICY_DIR}/control.c"
  "${ROOT}/src/shell/shell_root.c" "${ROOT}/src/runtime/zllm_tlog.c")
target_compile_options(app PRIVATE -ffp-contract=off)
