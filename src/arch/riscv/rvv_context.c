/*
 * Copyright (c) 2026 Process Mission
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#include "rvv_context.h"
#include "rvv_runtime.h"

#include <stdatomic.h>
#include <stdbool.h>
#include <stddef.h>
#include <string.h>

#include <zephyr/kernel.h>
#include <zephyr/spinlock.h>

#define RV_STATUS_VS_MASK  0x600UL
#define RV_STATUS_VS_INIT  0x200UL
#define RV_STATUS_VS_CLEAN 0x400UL
#define RV_STATUS_VS_DIRTY 0x600UL

#ifndef CONFIG_ZLLM_RISCV_RVV_CTX_MAX_THREADS
#define CONFIG_ZLLM_RISCV_RVV_CTX_MAX_THREADS 32
#endif

_Static_assert(offsetof(struct zllm_rvv_saved, vstart) == 0U, "vstart offset");
_Static_assert(offsetof(struct zllm_rvv_saved, vxsat) == 8U, "vxsat offset");
_Static_assert(offsetof(struct zllm_rvv_saved, vxrm) == 16U, "vxrm offset");
_Static_assert(offsetof(struct zllm_rvv_saved, vl) == 24U, "vl offset");
_Static_assert(offsetof(struct zllm_rvv_saved, vtype) == 32U, "vtype offset");
_Static_assert(offsetof(struct zllm_rvv_saved, vregs) == 64U, "vregs offset");

#if defined(CONFIG_FPU_SHARING)
extern void z_riscv_fpu_thread_context_switch(void);
#endif

struct rvv_ctx_slot {
	struct k_thread      *owner;
	bool                  valid;
	struct zllm_rvv_saved saved;
};

static struct rvv_ctx_slot g_slots[CONFIG_ZLLM_RISCV_RVV_CTX_MAX_THREADS];
static struct k_spinlock g_slots_lock;
static atomic_uint_least64_t g_ctx_saves = 0;
static atomic_uint_least64_t g_ctx_restores = 0;

static inline unsigned long rv_read_status(void)
{
	unsigned long val = 0UL;

#if defined(CONFIG_RISCV_S_MODE)
	__asm__ volatile("csrr %0, sstatus" : "=r"(val));
#else
	__asm__ volatile("csrr %0, mstatus" : "=r"(val));
#endif
	return val;
}

static inline void rv_set_vs(unsigned long bits)
{
#if defined(CONFIG_RISCV_S_MODE)
	__asm__ volatile("csrc sstatus, %0\n\t"
			 "csrs sstatus, %1"
			 :: "r"(RV_STATUS_VS_MASK), "r"(bits) : "memory");
#else
	__asm__ volatile("csrc mstatus, %0\n\t"
			 "csrs mstatus, %1"
			 :: "r"(RV_STATUS_VS_MASK), "r"(bits) : "memory");
#endif
}

static inline void rv_disable_vs(void)
{
#if defined(CONFIG_RISCV_S_MODE)
	__asm__ volatile("csrc sstatus, %0" :: "r"(RV_STATUS_VS_MASK) : "memory");
#else
	__asm__ volatile("csrc mstatus, %0" :: "r"(RV_STATUS_VS_MASK) : "memory");
#endif
}

static struct rvv_ctx_slot *slot_find_locked(struct k_thread *thread)
{
	for (size_t i = 0U; i < ARRAY_SIZE(g_slots); ++i) {
		if (g_slots[i].owner == thread) {
			return &g_slots[i];
		}
	}
	return NULL;
}

static struct rvv_ctx_slot *slot_get_or_alloc(struct k_thread *thread)
{
	k_spinlock_key_t key = k_spin_lock(&g_slots_lock);
	struct rvv_ctx_slot *slot = slot_find_locked(thread);

	if (!slot) {
		for (size_t i = 0U; i < ARRAY_SIZE(g_slots); ++i) {
			if (g_slots[i].owner == NULL) {
				g_slots[i].owner = thread;
				g_slots[i].valid = false;
				slot = &g_slots[i];
				break;
			}
		}
	}
	k_spin_unlock(&g_slots_lock, key);
	return slot;
}

static struct rvv_ctx_slot *slot_lookup(struct k_thread *thread)
{
	k_spinlock_key_t key = k_spin_lock(&g_slots_lock);
	struct rvv_ctx_slot *slot = slot_find_locked(thread);

	k_spin_unlock(&g_slots_lock, key);
	return slot;
}

static void slot_release(struct k_thread *thread)
{
	if (!thread) {
		return;
	}
	k_spinlock_key_t key = k_spin_lock(&g_slots_lock);
	struct rvv_ctx_slot *slot = slot_find_locked(thread);

	if (slot) {
		slot->owner = NULL;
		slot->valid = false;
	}
	k_spin_unlock(&g_slots_lock, key);
}

void zllm_riscv_rvv_ctx_thread_create(struct k_thread *thread)
{
	slot_release(thread);
}

void zllm_riscv_rvv_ctx_thread_abort(struct k_thread *thread)
{
	slot_release(thread);
}

void zllm_riscv_rvv_ctx_switched_out(void)
{
	if (!zllm_riscv_rvv_available()) {
		return;
	}
	unsigned long st = rv_read_status();

	if ((st & RV_STATUS_VS_MASK) != RV_STATUS_VS_DIRTY) {
		if ((st & RV_STATUS_VS_MASK) != 0UL) {
			zllm_riscv_rvv_zero_regs();
			rv_disable_vs();
		}
		return;
	}

	struct k_thread *cur = k_current_get();

	if (!cur) {
		rv_disable_vs();
		return;
	}

	struct rvv_ctx_slot *slot = slot_get_or_alloc(cur);

	if (slot) {
		zllm_riscv_rvv_save_regs(&slot->saved);
		slot->valid = true;
		atomic_fetch_add_explicit(&g_ctx_saves, 1ULL, memory_order_relaxed);
	}
	/* Clear live vector registers before disabling VS to prevent cross thread leaks. */
	zllm_riscv_rvv_zero_regs();
	rv_disable_vs();
}

void zllm_riscv_rvv_ctx_switched_in(void)
{
	if (!zllm_riscv_rvv_available()) {
		return;
	}
	struct k_thread *cur = k_current_get();

	if (!cur) {
		rv_disable_vs();
		return;
	}

	struct rvv_ctx_slot *slot = slot_lookup(cur);

	if (slot && slot->valid) {
		rv_set_vs(RV_STATUS_VS_INIT);
		zllm_riscv_rvv_restore_regs(&slot->saved);
		rv_set_vs(RV_STATUS_VS_CLEAN);
		atomic_fetch_add_explicit(&g_ctx_restores, 1ULL, memory_order_relaxed);

#if defined(CONFIG_FPU_SHARING)
		/*
		 * Keep scalar FS enabled when an active RVV thread resumes so OP-V FP
		 * instructions (opcode 0x57) never fault on stock kernels whose trap
		 * fast path only decodes scalar FP opcodes.
		 */
		cur->arch.fpu_recently_used = true;
		if (cur->arch.exception_depth == 0) {
			z_riscv_fpu_thread_context_switch();
		}
#endif
	} else {
		rv_disable_vs();
	}
}

uint64_t zllm_riscv_rvv_ctx_save_count(void)
{
	return atomic_load_explicit(&g_ctx_saves, memory_order_relaxed);
}

uint64_t zllm_riscv_rvv_ctx_restore_count(void)
{
	return atomic_load_explicit(&g_ctx_restores, memory_order_relaxed);
}
