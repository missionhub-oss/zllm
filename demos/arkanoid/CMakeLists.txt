# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.20.0)
include(../common.cmake)
find_package(Zephyr REQUIRED HINTS $ENV{ZEPHYR_BASE})
project(zllm_demo_arkanoid LANGUAGES C)

set(GEN_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated")
file(MAKE_DIRECTORY "${GEN_DIR}")

target_include_directories(app PRIVATE
  "${ZLLM_ROOT}/src/sandbox"
  "${ZLLM_DEMOS_DIR}"
  "${GEN_DIR}"
)

generate_inc_file_for_target(
  app
  "${CMAKE_CURRENT_SOURCE_DIR}/app.c"
  "${GEN_DIR}/app_src.inc"
)

target_sources(app PRIVATE
  src/main.c
  "${ZLLM_ROOT}/src/sandbox/zllm_theme.c"
  "${ZLLM_ROOT}/src/sandbox/zllm_canvas.c"
  "${ZLLM_ROOT}/src/sandbox/zllm_tinyc.c"
)

zllm_demo_finalize()
