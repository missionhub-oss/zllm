/* SPDX-License-Identifier: Apache-2.0 */
	.section .rodata.walk_reference, "a"
	.balign 16
	.global walk_reference
	.global walk_reference_end
walk_reference:
	.incbin WALK_REFERENCE
walk_reference_end:
