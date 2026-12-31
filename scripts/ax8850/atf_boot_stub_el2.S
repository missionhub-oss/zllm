/*
 * Copyright (c) 2026 Process Mission
 * SPDX-License-Identifier: Apache-2.0
 *
 * Minimal EL3 handoff trampoline from Axera U-Boot to stock ATF BL31
 * (0x04801000), launching Zephyr + ZVisor at BL33 = 0x280000000 (Non-secure
 * EL2h, SPSR = 0x3c9) so PSCI v1.1 brings all 8 Cortex-A55 cores online at EL2.
 */
.section .text.boot, "ax"
.global _start
_start:
	msr	daifset, #0xf
	mrs	x0, sctlr_el3
	bic	x0, x0, #(1 << 0)		/* M */
	bic	x0, x0, #(1 << 2)		/* C */
	bic	x0, x0, #(1 << 12)		/* I */
	msr	sctlr_el3, x0
	dsb	sy
	isb
	ic	iallu
	tlbi	alle3
	dsb	sy
	isb

	adr	x0, bl_params
	mov	x1, #0
	mov	x2, #0
	movz	x3, #0x6978
	movk	x3, #0x4b5a, lsl #16
	movk	x3, #0x2d3c, lsl #32
	movk	x3, #0x0f1e, lsl #48
	movz	x4, #0x1000
	movk	x4, #0x0480, lsl #16
	br	x4

.balign 64
bl_params:
	.quad	0x0000000000000205		/* PARAM_BL_PARAMS (5), VERSION_2 (2) */
	.quad	node_bl33

.balign 16
node_bl33:
	.quad	5				/* BL33_IMAGE_ID */
	.quad	0				/* image_info */
	.quad	bl33_ep_info
	.quad	0				/* next_params_info */

.balign 16
bl33_ep_info:
	.quad	0x0000000100580101		/* PARAM_EP, v1, size=0x58, NS */
	.quad	0x0000000280000000		/* pc = Zephyr DRAM base */
	.quad	0x00000000000003c9		/* spsr = EL2h, DAIF masked */
	.fill	8, 8, 0				/* args[0..7] */
