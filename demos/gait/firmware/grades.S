/* SPDX-License-Identifier: Apache-2.0 */
#ifdef __APPLE__
    .section __TEXT,__const
    .globl _walk_grades
    .balign 16
_walk_grades:
#else
    .section .rodata.walk_grades,"a"
    .global walk_grades
    .balign 16
walk_grades:
#endif
    .incbin WALK_GRADES
#if defined(__linux__)
    .section .note.GNU-stack,"",%progbits
#endif
