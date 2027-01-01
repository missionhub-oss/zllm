# SPDX-License-Identifier: Apache-2.0
if(CONFIG_ZLLM_AX650X_GATEWAY OR CONFIG_VIDEO_ZLLM_AX650X)
  zephyr_library_named(zllm_ax650x)
  zephyr_include_directories(${CMAKE_CURRENT_SOURCE_DIR}/ax650x)
  zephyr_library_sources_ifdef(CONFIG_ZLLM_AX650X_GATEWAY ax650x/gateway.c)
  zephyr_library_sources_ifdef(CONFIG_VIDEO_ZLLM_AX650X ax650x/camera.c)
  zephyr_library_include_directories(${ZEPHYR_BASE}/drivers/video)
endif()
