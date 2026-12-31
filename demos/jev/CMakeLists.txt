# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.20.0)
include(../common.cmake)
find_package(Zephyr REQUIRED HINTS $ENV{ZEPHYR_BASE})
project(zllm_demo_jev LANGUAGES C)

target_compile_definitions(app PRIVATE CONFIG_ZLLM_BUILTIN_DEMOS=1)
target_include_directories(app PRIVATE "${ZLLM_ROOT}/src/guard")

target_sources(app PRIVATE
  src/main.c
  jev_demo.c
  "${ZLLM_ROOT}/src/guard/zllm_jev.c"
)

if(CONFIG_ARM64)
  set_source_files_properties("${ZLLM_ROOT}/src/guard/zllm_jev.c" PROPERTIES
    COMPILE_OPTIONS "-mgeneral-regs-only")
elseif(CONFIG_X86_64)
  set_source_files_properties("${ZLLM_ROOT}/src/guard/zllm_jev.c" PROPERTIES
    COMPILE_OPTIONS "-mno-sse;-mno-sse2;-mno-mmx;-mno-avx")
endif()

zllm_demo_finalize()
