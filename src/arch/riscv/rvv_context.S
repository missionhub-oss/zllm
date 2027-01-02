/*
 * Copyright (c) 2026 Process Mission
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#include <zephyr/toolchain.h>
#include <zephyr/linker/sections.h>

#define RVV_CTX_VSTART_OFF 0
#define RVV_CTX_VXSAT_OFF  8
#define RVV_CTX_VXRM_OFF   16
#define RVV_CTX_VL_OFF     24
#define RVV_CTX_VTYPE_OFF  32
#define RVV_CTX_VREGS_OFF  64

GTEXT(zllm_riscv_rvv_save_regs)
SECTION_FUNC(TEXT, zllm_riscv_rvv_save_regs)
	csrr t0, vstart
	csrr t1, vxsat
	csrr t2, vxrm
	csrr t3, vl
	csrr t4, vtype
	sd t0, RVV_CTX_VSTART_OFF(a0)
	sd t1, RVV_CTX_VXSAT_OFF(a0)
	sd t2, RVV_CTX_VXRM_OFF(a0)
	sd t3, RVV_CTX_VL_OFF(a0)
	sd t4, RVV_CTX_VTYPE_OFF(a0)

	/* Whole register stores require vstart == 0. */
	csrwi vstart, 0
	csrr t0, vlenb
	slli t1, t0, 3
	addi t2, a0, RVV_CTX_VREGS_OFF

	vs8r.v v0, (t2)
	add t2, t2, t1
	vs8r.v v8, (t2)
	add t2, t2, t1
	vs8r.v v16, (t2)
	add t2, t2, t1
	vs8r.v v24, (t2)
	ret

GTEXT(zllm_riscv_rvv_restore_regs)
SECTION_FUNC(TEXT, zllm_riscv_rvv_restore_regs)
	csrwi vstart, 0
	csrr t0, vlenb
	slli t1, t0, 3
	addi t2, a0, RVV_CTX_VREGS_OFF

	vl8r.v v0, (t2)
	add t2, t2, t1
	vl8r.v v8, (t2)
	add t2, t2, t1
	vl8r.v v16, (t2)
	add t2, t2, t1
	vl8r.v v24, (t2)

	ld t1, RVV_CTX_VXSAT_OFF(a0)
	ld t2, RVV_CTX_VXRM_OFF(a0)
	csrw vxsat, t1
	csrw vxrm, t2

	ld t3, RVV_CTX_VL_OFF(a0)
	ld t4, RVV_CTX_VTYPE_OFF(a0)
	bltz t4, 1f
	vsetvl zero, t3, t4
	j 2f
1:
	/* Restore vill = 1 by passing the saved vtype with vill set. */
	vsetvl zero, zero, t4
2:
	/* Restore vstart last because vsetvl clears vstart. */
	ld t0, RVV_CTX_VSTART_OFF(a0)
	csrw vstart, t0
	ret

GTEXT(zllm_riscv_rvv_zero_regs)
SECTION_FUNC(TEXT, zllm_riscv_rvv_zero_regs)
	csrwi vstart, 0
	vsetvli t0, zero, e8, m8, ta, ma
	vmv.v.i v0, 0
	vmv.v.i v8, 0
	vmv.v.i v16, 0
	vmv.v.i v24, 0
	csrwi vxsat, 0
	csrwi vxrm, 0
	vsetvl zero, zero, zero
	ret

/*
 * void zllm_riscv_rvv_hold_regs(const struct zllm_rvv_saved *init_ctx,
 *                               struct zllm_rvv_saved *out_ctx,
 *                               volatile uint32_t *ready_flag,
 *                               volatile uint32_t *release_flag,
 *                               float fp_scale,
 *                               float *fp_out)
 *
 * Loads init_ctx into v0..v31 and vector CSRs, signals *ready_flag = 1,
 * spins until *release_flag != 0 while holding live vector and FP state
 * across timer preemption and SMP migration, saves live state into out_ctx,
 * and exercises vfmul.vf after resuming to validate FS + VS preservation.
 */
GTEXT(zllm_riscv_rvv_hold_regs)
SECTION_FUNC(TEXT, zllm_riscv_rvv_hold_regs)
	addi sp, sp, -48
	sd ra, 0(sp)
	sd s0, 8(sp)
	sd s1, 16(sp)
	sd s2, 24(sp)
	sd s3, 32(sp)
	fsw fa0, 40(sp)

	mv s0, a1 /* out_ctx */
	mv s1, a2 /* ready_flag */
	mv s2, a3 /* release_flag */
	mv s3, a4 /* fp_out */

	call zllm_riscv_rvv_restore_regs

	li t0, 1
	fence rw, w
	sw t0, 0(s1)

1:
	lw t0, 0(s2)
	beqz t0, 1b
	fence r, rw

	mv a0, s0
	call zllm_riscv_rvv_save_regs

	/* Exercise OP-V FP immediately after resuming to verify FS + VS stay active. */
	beqz s3, 2f
	flw ft0, 40(sp)
	vsetivli zero, 1, e32, m1, ta, ma
	vfmv.v.f v1, ft0
	vfmul.vv v2, v1, v1
	vfmv.f.s ft1, v2
	fsw ft1, 0(s3)
2:
	ld ra, 0(sp)
	ld s0, 8(sp)
	ld s1, 16(sp)
	ld s2, 24(sp)
	ld s3, 32(sp)
	addi sp, sp, 48
	ret
