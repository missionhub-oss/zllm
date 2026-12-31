# Copyright (c) 2026 Process Mission
# SPDX-License-Identifier: Apache-2.0

set(SOC_LINKER_SCRIPT ${ZEPHYR_BASE}/include/zephyr/arch/arm64/scripts/linker.ld CACHE INTERNAL "")

if(CONFIG_SMP AND NOT CONFIG_ARM64_KERNEL_EL2)
  zephyr_library_sources(gic_sgi.c)
  zephyr_ld_options(-Wl,--wrap=gic_raise_sgi)
endif()
