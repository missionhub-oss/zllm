/* SPDX-License-Identifier: Apache-2.0 */
ENTRY(_start)
SECTIONS {
	. = 0x288000000;
	.text : { *(.text.boot) *(.text*) *(.rodata*) }
}
