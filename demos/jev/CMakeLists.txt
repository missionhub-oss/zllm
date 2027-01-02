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
elseif(CONFIG_RISCV)
  set(ZLLM_RISCV_JEV_FLAGS
    -march=rv64gc -fno-tree-vectorize -fno-tree-slp-vectorize -fno-lto
    -ffixed-f0 -ffixed-f1 -ffixed-f2 -ffixed-f3
    -ffixed-f4 -ffixed-f5 -ffixed-f6 -ffixed-f7
    -ffixed-f8 -ffixed-f9 -ffixed-f10 -ffixed-f11
    -ffixed-f12 -ffixed-f13 -ffixed-f14 -ffixed-f15
    -ffixed-f16 -ffixed-f17 -ffixed-f18 -ffixed-f19
    -ffixed-f20 -ffixed-f21 -ffixed-f22 -ffixed-f23
    -ffixed-f24 -ffixed-f25 -ffixed-f26 -ffixed-f27
    -ffixed-f28 -ffixed-f29 -ffixed-f30 -ffixed-f31)
  set_source_files_properties("${ZLLM_ROOT}/src/guard/zllm_jev.c" PROPERTIES
    COMPILE_OPTIONS "${ZLLM_RISCV_JEV_FLAGS}")
elseif(CONFIG_X86_64)
  set_source_files_properties("${ZLLM_ROOT}/src/guard/zllm_jev.c" PROPERTIES
    COMPILE_OPTIONS "-mno-sse;-mno-sse2;-mno-mmx;-mno-avx")
endif()

zllm_demo_finalize()
