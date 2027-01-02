# SPDX-License-Identifier: Apache-2.0
cmake_minimum_required(VERSION 3.20.0)
find_package(Zephyr REQUIRED HINTS $ENV{ZEPHYR_BASE})
project(zllm_ztest LANGUAGES C ASM)

get_filename_component(ZLLM_ROOT "${CMAKE_CURRENT_SOURCE_DIR}/../../.." ABSOLUTE)

target_include_directories(app PRIVATE
  "${ZLLM_ROOT}/src"
  "${ZLLM_ROOT}/src/core"
  "${ZLLM_ROOT}/src/models"
  "${ZLLM_ROOT}/src/arch"
  "${ZLLM_ROOT}/src/arch/arm64"
  "${ZLLM_ROOT}/src/arch/riscv"
  "${ZLLM_ROOT}/src/arch/x86_64"
  "${ZLLM_ROOT}/src/socs/rk3588"
  "${ZLLM_ROOT}/src/socs/ax8850"
  "${ZLLM_ROOT}/src/drivers/npu/rknpu"
  "${ZLLM_ROOT}/src/boards/qemu_cortex_a53"
  "${ZLLM_ROOT}/src/runtime"
  "${ZLLM_ROOT}/src/train"
  "${ZLLM_ROOT}/src/guard"
  "${ZLLM_ROOT}/src/sandbox"
)

target_sources(app PRIVATE
  "${ZLLM_ROOT}/src/core/tp_zephyr.c"
  "${ZLLM_ROOT}/src/core/tokenizer.c"
  "${ZLLM_ROOT}/src/core/transformer.c"
  "${ZLLM_ROOT}/src/core/llm_sessions.c"
  src/test_operators.c
  src/test_subsystems.c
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
  if(CONFIG_ZLLM_RISCV_RVV)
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
    if(CONFIG_ZLLM_RISCV_RVV_CTX_HOOK)
      zephyr_include_directories("${ZLLM_ROOT}/src/arch/riscv/include")
      target_sources(app PRIVATE
        "${ZLLM_ROOT}/src/arch/riscv/rvv_context.c"
        "${ZLLM_ROOT}/src/arch/riscv/rvv_context.S"
      )
      set_source_files_properties(
        "${ZLLM_ROOT}/src/arch/riscv/rvv_context.c"
        PROPERTIES COMPILE_OPTIONS "-fno-lto"
      )
      set_source_files_properties(
        "${ZLLM_ROOT}/src/arch/riscv/rvv_context.S"
        PROPERTIES COMPILE_OPTIONS "-march=rv64imafdcv_zicsr_zifencei;-fno-lto"
      )
    endif()
  endif()
else()
  target_sources(app PRIVATE
    "${ZLLM_ROOT}/src/arch/x86_64/cpu_ops_x86_64.c"
    "${ZLLM_ROOT}/src/arch/x86_64/kernels_x86_64.c"
  )
endif()

target_compile_options(app PRIVATE -O3)

target_sources_ifdef(CONFIG_LLM_RK3588 app PRIVATE
  "${ZLLM_ROOT}/src/socs/rk3588/rk3588.c"
)
if(CONFIG_LLM_AX8850 AND CONFIG_SMP)
  target_sources(app PRIVATE
    "${ZLLM_ROOT}/src/socs/ax8850/ax8850.c"
  )
endif()
target_sources_ifdef(CONFIG_LLM_DECODE_EXPERIMENTS app PRIVATE
  "${ZLLM_ROOT}/src/arch/arm64/w4.c"
  "${ZLLM_ROOT}/src/core/spec.c"
  "${ZLLM_ROOT}/src/core/exact_head.c"
)
if(CONFIG_LLM_DECODE_EXPERIMENTS AND CONFIG_ARM64)
  set_source_files_properties("${ZLLM_ROOT}/src/arch/arm64/w4.c" PROPERTIES
    COMPILE_OPTIONS "-march=armv8.2-a+dotprod")
endif()

if(CONFIG_LLM_HVF AND CONFIG_ARM64)
  target_sources(app PRIVATE "${ZLLM_ROOT}/src/boards/qemu_cortex_a53/hvf_boot.c")
  zephyr_ld_options(-Wl,--wrap=z_arm64_el_highest_init)
endif()

target_sources_ifdef(CONFIG_LLM_RKNPU app PRIVATE
  "${ZLLM_ROOT}/src/drivers/npu/rknpu/rknpu_attn.c"
  "${ZLLM_ROOT}/src/drivers/npu/rknpu/rknpu_dcomp.c"
  "${ZLLM_ROOT}/src/drivers/npu/rknpu/rknpu_device.c"
  "${ZLLM_ROOT}/src/drivers/npu/rknpu/rknpu_dense.c"
  "${ZLLM_ROOT}/src/drivers/npu/rknpu/rknpu_dpu_dequant.c"
  "${ZLLM_ROOT}/src/drivers/npu/rknpu/rknpu_int8.c"
  "${ZLLM_ROOT}/src/drivers/npu/rknpu/rknpu_matmul.c"
  "${ZLLM_ROOT}/src/drivers/npu/rknpu/rknpu_runtime.c"
  "${ZLLM_ROOT}/src/drivers/npu/rknpu/rknpu_trace.c"
  "${ZLLM_ROOT}/src/drivers/npu/rknpu/rknpu_w4a8.c"
)
if(CONFIG_LLM_RKNPU)
  set_source_files_properties(
    "${ZLLM_ROOT}/src/drivers/npu/rknpu/rknpu_attn.c"
    "${ZLLM_ROOT}/src/drivers/npu/rknpu/rknpu_dcomp.c"
    "${ZLLM_ROOT}/src/drivers/npu/rknpu/rknpu_dpu_dequant.c"
    "${ZLLM_ROOT}/src/drivers/npu/rknpu/rknpu_w4a8.c"
    "${ZLLM_ROOT}/src/drivers/npu/rknpu/rknpu_int8.c"
    PROPERTIES COMPILE_OPTIONS "-march=armv8.2-a+fp16+dotprod"
  )
endif()

target_sources_ifdef(CONFIG_ZLLM_MULTI_MODEL app PRIVATE
  "${ZLLM_ROOT}/src/core/zllm_arena.c"
  "${ZLLM_ROOT}/src/core/zllm_quant.c"
  "${ZLLM_ROOT}/src/core/zllm_ops.c"
  "${ZLLM_ROOT}/src/models/zllm_gguf.c"
  "${ZLLM_ROOT}/src/models/zllm_model.c"
  "${ZLLM_ROOT}/src/models/zllm_graph.c"
)
if(CONFIG_ZLLM_MULTI_MODEL)
  if(CONFIG_LLM_RKNPU)
    target_sources(app PRIVATE "${ZLLM_ROOT}/src/drivers/npu/rknpu/rknpu_ops.c")
  else()
    target_sources(app PRIVATE "${ZLLM_ROOT}/src/drivers/npu/rknpu/rknpu_ops_stub.c")
  endif()
endif()

target_sources_ifdef(CONFIG_ZLLM_RUNTIME app PRIVATE
  "${ZLLM_ROOT}/src/runtime/zllm_chat.c"
  "${ZLLM_ROOT}/src/runtime/zllm_ctxshift.c"
  "${ZLLM_ROOT}/src/runtime/zllm_tlog.c"
)

target_sources_ifdef(CONFIG_ZLLM_SPEC_V2 app PRIVATE
  "${ZLLM_ROOT}/src/runtime/zllm_spec_v2.c"
)

target_sources_ifdef(CONFIG_ZLLM_TRAIN app PRIVATE
  "${ZLLM_ROOT}/src/train/zllm_train.c"
  "${ZLLM_ROOT}/src/train/zllm_train_tui.c"
)

target_sources_ifdef(CONFIG_ZLLM_SURGEON app PRIVATE
  "${ZLLM_ROOT}/src/guard/zllm_surgeon.c"
)

target_sources_ifdef(CONFIG_ZLLM_JEV app PRIVATE
  "${ZLLM_ROOT}/src/guard/zllm_jev.c"
)
if(CONFIG_ZLLM_JEV AND CONFIG_ARM64)
  set_source_files_properties("${ZLLM_ROOT}/src/guard/zllm_jev.c" PROPERTIES
    COMPILE_OPTIONS "-mgeneral-regs-only")
elseif(CONFIG_ZLLM_JEV AND CONFIG_RISCV)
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
elseif(CONFIG_ZLLM_JEV AND CONFIG_X86_64)
  set_source_files_properties("${ZLLM_ROOT}/src/guard/zllm_jev.c" PROPERTIES
    COMPILE_OPTIONS "-mno-sse;-mno-sse2;-mno-mmx;-mno-avx")
endif()

target_sources_ifdef(CONFIG_ZLLM_SANDBOX app PRIVATE
  "${ZLLM_ROOT}/src/sandbox/zllm_theme.c"
  "${ZLLM_ROOT}/src/sandbox/zllm_canvas.c"
  "${ZLLM_ROOT}/src/sandbox/zllm_tinyc.c"
  "${ZLLM_ROOT}/src/sandbox/zllm_appfs.c"
  "${ZLLM_ROOT}/src/sandbox/zllm_agent.c"
)

include("${ZLLM_ROOT}/demos/CMakeLists.txt")

get_target_property(ztest_sources app SOURCES)
set_property(SOURCE ${ztest_sources} APPEND PROPERTY COMPILE_OPTIONS
  "$<$<COMPILE_LANGUAGE:C>:-std=c11>")
