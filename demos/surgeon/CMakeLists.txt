# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.20.0)
include(../common.cmake)
find_package(Zephyr REQUIRED HINTS $ENV{ZEPHYR_BASE})
project(zllm_demo_surgeon LANGUAGES C)

target_compile_definitions(app PRIVATE CONFIG_ZLLM_BUILTIN_DEMOS=1)
target_include_directories(app PRIVATE "${ZLLM_ROOT}/src/guard")

target_sources(app PRIVATE
  src/main.c
  surgeon_demo.c
  "${ZLLM_ROOT}/src/guard/zllm_surgeon.c"
)

zllm_demo_finalize()
