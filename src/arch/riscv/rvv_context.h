/*
 * Copyright (c) 2026 Process Mission
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef ZLLM_ARCH_RISCV_RVV_CONTEXT_H
#define ZLLM_ARCH_RISCV_RVV_CONTEXT_H

#include <stddef.h>
#include <stdint.h>

#ifndef CONFIG_ZLLM_RISCV_RVV_MAX_VLEN
#define CONFIG_ZLLM_RISCV_RVV_MAX_VLEN 512
#endif

#define ZLLM_RVV_MAX_VLENB (CONFIG_ZLLM_RISCV_RVV_MAX_VLEN / 8U)
#define ZLLM_RVV_VREGS_BYTES (32U * ZLLM_RVV_MAX_VLENB)

/* Assembly struct offsets in rvv_context.S must match this layout. */
struct zllm_rvv_saved {
	uint64_t vstart;
	uint64_t vxsat;
	uint64_t vxrm;
	uint64_t vl;
	uint64_t vtype;
	uint64_t reserved;
	uint8_t  vregs[ZLLM_RVV_VREGS_BYTES] __attribute__((aligned(64)));
} __attribute__((aligned(64)));

void zllm_riscv_rvv_save_regs(struct zllm_rvv_saved *ctx);
void zllm_riscv_rvv_restore_regs(const struct zllm_rvv_saved *ctx);
void zllm_riscv_rvv_zero_regs(void);

uint64_t zllm_riscv_rvv_ctx_save_count(void);
uint64_t zllm_riscv_rvv_ctx_restore_count(void);

/* Assembly helper used by Ztest to hold all 32 vector regs and CSRs across preemption. */
void zllm_riscv_rvv_hold_regs(const struct zllm_rvv_saved *init_ctx,
			      struct zllm_rvv_saved *out_ctx,
			      volatile uint32_t *ready_flag,
			      volatile uint32_t *release_flag,
			      float fp_scale,
			      float *fp_out);

#endif /* ZLLM_ARCH_RISCV_RVV_CONTEXT_H */
