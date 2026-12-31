# SPDX-License-Identifier: Apache-2.0

get_filename_component(ZLLM_ROOT "${CMAKE_CURRENT_LIST_DIR}/.." ABSOLUTE)
set(ZLLM_DEMOS_DIR "${CMAKE_CURRENT_LIST_DIR}")

list(APPEND BOARD_ROOT "${ZLLM_ROOT}")
list(APPEND SOC_ROOT "${ZLLM_ROOT}")
list(APPEND DTS_ROOT "${ZLLM_ROOT}")

function(zllm_embed_tinyc_assets gen_dir)
  file(MAKE_DIRECTORY "${gen_dir}")
  target_include_directories(app PRIVATE "${gen_dir}")

  foreach(app_name sysmon cube3d arkanoid)
    generate_inc_file_for_target(
      app
      "${ZLLM_DEMOS_DIR}/${app_name}/app.c"
      "${gen_dir}/tinyc_${app_name}.inc"
    )
  endforeach()

  foreach(heal_name
    fault_div0
    fault_oob
    fault_loop
    fault_syntax
    repaired_div0
    repaired_oob
    repaired_loop
    repaired_syntax
  )
    generate_inc_file_for_target(
      app
      "${ZLLM_DEMOS_DIR}/heal/${heal_name}.c"
      "${gen_dir}/tinyc_${heal_name}.inc"
    )
  endforeach()
endfunction()

function(zllm_embed_train_corpus gen_dir)
  file(MAKE_DIRECTORY "${gen_dir}")
  target_include_directories(app PRIVATE "${gen_dir}")
  generate_inc_file_for_target(
    app
    "${ZLLM_DEMOS_DIR}/train/tiny_shakespeare.txt"
    "${gen_dir}/train_tiny_shakespeare.inc"
  )
endfunction()

function(zllm_demo_finalize)
  target_compile_options(app PRIVATE -O3)
  get_target_property(_demo_sources app SOURCES)
  set_property(SOURCE ${_demo_sources} APPEND PROPERTY COMPILE_OPTIONS
    "$<$<COMPILE_LANGUAGE:C>:-std=c11>")
endfunction()
