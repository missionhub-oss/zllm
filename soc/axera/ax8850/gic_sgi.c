/*
 * Copyright (c) 2026 Process Mission
 * SPDX-License-Identifier: Apache-2.0
 */

#include <stdint.h>
#include <zephyr/arch/arm64/cpu.h>
#include <zephyr/sys/util.h>

extern void __real_gic_raise_sgi(unsigned int sgi_id, uint64_t target_aff,
				 uint16_t target_list);

/*
 * AX8850 uses an 8-core Cortex-A55 DynamIQ cluster where cores are addressed
 * by MPIDR Aff1 (0x000..0x700) with Aff0=0, paired with a GIC-400 (GICv2).
 * Zephyr's generic ARM64 send_ipi() passes (1 << Aff0) as target_list, which
 * collapses every core to CPU 0 on GICv2. Remap target_aff Aff1 to the GIC-400
 * CPU target bitmask (bits 0..7).
 */
void __wrap_gic_raise_sgi(unsigned int sgi_id, uint64_t target_aff,
			  uint16_t target_list)
{
	uint8_t aff1 = (uint8_t)MPIDR_AFFLVL(target_aff, 1);

	if (aff1 != 0U && aff1 < 8U) {
		target_list = (uint16_t)BIT(aff1);
	}
	__real_gic_raise_sgi(sgi_id, target_aff, target_list);
}
