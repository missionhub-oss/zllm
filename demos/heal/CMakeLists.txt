# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.20.0)
include(../common.cmake)
find_package(Zephyr REQUIRED HINTS $ENV{ZEPHYR_BASE})
project(zllm_demo_heal LANGUAGES C)

target_compile_definitions(app PRIVATE CONFIG_ZLLM_BUILTIN_DEMOS=1)
target_include_directories(app PRIVATE "${ZLLM_ROOT}/src/sandbox")
zllm_embed_tinyc_assets("${CMAKE_CURRENT_BINARY_DIR}/generated")

target_sources(app PRIVATE
  src/main.c
  "${ZLLM_ROOT}/src/sandbox/zllm_theme.c"
  "${ZLLM_ROOT}/src/sandbox/zllm_canvas.c"
  "${ZLLM_ROOT}/src/sandbox/zllm_tinyc.c"
  "${ZLLM_ROOT}/src/sandbox/zllm_appfs.c"
)

zllm_demo_finalize()
