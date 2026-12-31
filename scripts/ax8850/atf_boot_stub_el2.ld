/* SPDX-License-Identifier: Apache-2.0 */
ENTRY(_start)
SECTIONS {
	. = 0x2fb000000;
	.text : { *(.text.boot) *(.text*) *(.rodata*) }
}
