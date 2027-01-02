/*
 * Copyright (c) 2026 Process Mission
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef ZLLM_ARCH_RISCV_RVV_RUNTIME_H
#define ZLLM_ARCH_RISCV_RVV_RUNTIME_H

#include <stdbool.h>
#include <stdint.h>

void zllm_riscv_rvv_init(void);
bool zllm_riscv_rvv_available(void);
bool zllm_riscv_rvv_enter(void);
void zllm_riscv_rvv_record_dispatch(void);
uint32_t zllm_riscv_rvv_vlen_bits(void);
uint64_t zllm_riscv_rvv_dispatch_count(void);
bool zllm_riscv_has_zvfhmin(void);
bool zllm_riscv_has_zfhmin(void);
bool zllm_riscv_has_zicbop(void);
bool zllm_riscv_has_zihintpause(void);

#endif /* ZLLM_ARCH_RISCV_RVV_RUNTIME_H */
