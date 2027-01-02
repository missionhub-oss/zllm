# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.20.0)
include(../common.cmake)
find_package(Zephyr REQUIRED HINTS $ENV{ZEPHYR_BASE})
project(zllm_demo_train LANGUAGES C ASM)

target_compile_definitions(app PRIVATE CONFIG_ZLLM_BUILTIN_DEMOS=1)
target_include_directories(app PRIVATE
  "${ZLLM_ROOT}/src/train"
  "${ZLLM_ROOT}/src/core"
  "${ZLLM_ROOT}/src/arch"
  "${ZLLM_ROOT}/src/arch/arm64"
  "${ZLLM_ROOT}/src/arch/riscv"
  "${ZLLM_ROOT}/src/arch/x86_64"
)
zllm_embed_train_corpus("${CMAKE_CURRENT_BINARY_DIR}/generated")

target_sources(app PRIVATE
  src/main.c
  "${ZLLM_ROOT}/src/train/zllm_train.c"
  "${ZLLM_ROOT}/src/train/zllm_train_tui.c"
)

if(CONFIG_ARM64)
  target_sources(app PRIVATE
    "${ZLLM_ROOT}/src/arch/arm64/cpu_ops_arm64.c"
    "${ZLLM_ROOT}/src/arch/arm64/kernels_arm64.S"
  )
elseif(CONFIG_RISCV)
  target_sources(app PRIVATE
    "${ZLLM_ROOT}/src/arch/riscv/rvv_runtime.c"
    "${ZLLM_ROOT}/src/arch/riscv/cpu_ops_riscv.c"
    "${ZLLM_ROOT}/src/arch/riscv/kernels_riscv.c"
  )
  set_source_files_properties(
    "${ZLLM_ROOT}/src/arch/riscv/rvv_runtime.c"
    "${ZLLM_ROOT}/src/arch/riscv/cpu_ops_riscv.c"
    "${ZLLM_ROOT}/src/arch/riscv/kernels_riscv.c"
    PROPERTIES COMPILE_OPTIONS "-fno-lto"
  )
  if(CONFIG_RISCV_VECTOR)
    target_compile_definitions(app PRIVATE CONFIG_ZLLM_RISCV_RVV=1)
    target_sources(app PRIVATE
      "${ZLLM_ROOT}/src/arch/riscv/cpu_ops_rvv.c"
      "${ZLLM_ROOT}/src/arch/riscv/kernels_rvv.c"
    )
    set(ZLLM_RISCV_RVV_MARCH
      "rv64imafdcv_zba_zbb_zbs_zfhmin_zfa_zicbop_zicond_zihintpause_zvbb_zvfhmin_zicsr_zifencei")
    set_source_files_properties(
      "${ZLLM_ROOT}/src/arch/riscv/cpu_ops_rvv.c"
      "${ZLLM_ROOT}/src/arch/riscv/kernels_rvv.c"
      PROPERTIES COMPILE_OPTIONS "-march=${ZLLM_RISCV_RVV_MARCH};-fno-lto"
    )
  endif()
else()
  target_sources(app PRIVATE
    "${ZLLM_ROOT}/src/arch/x86_64/cpu_ops_x86_64.c"
    "${ZLLM_ROOT}/src/arch/x86_64/kernels_x86_64.c"
  )
endif()

zllm_demo_finalize()
