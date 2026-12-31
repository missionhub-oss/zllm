# SPDX-License-Identifier: Apache-2.0

include("${CMAKE_CURRENT_LIST_DIR}/common.cmake")

set(ZLLM_DEMOS_GEN_DIR "${CMAKE_CURRENT_BINARY_DIR}/generated/demos")

if(CONFIG_ZLLM_BUILTIN_DEMOS)
  if(CONFIG_ZLLM_SANDBOX)
    zllm_embed_tinyc_assets("${ZLLM_DEMOS_GEN_DIR}")
  endif()

  if(CONFIG_ZLLM_TRAIN)
    zllm_embed_train_corpus("${ZLLM_DEMOS_GEN_DIR}")
  endif()

  if(CONFIG_ZLLM_SURGEON)
    target_sources(app PRIVATE "${ZLLM_DEMOS_DIR}/surgeon/surgeon_demo.c")
  endif()

  if(CONFIG_ZLLM_JEV)
    target_sources(app PRIVATE "${ZLLM_DEMOS_DIR}/jev/jev_demo.c")
  endif()
endif()
