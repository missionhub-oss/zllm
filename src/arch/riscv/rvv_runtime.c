/*
 * Copyright (c) 2026 Process Mission
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#include "rvv_runtime.h"

#include <stdatomic.h>
#include <stddef.h>

#ifdef __ZEPHYR__
#include <zephyr/devicetree.h>
#include <zephyr/init.h>
#include <zephyr/kernel.h>
#endif

#define RV_STATUS_VS_MASK 0x600UL
#define RV_STATUS_VS_INIT 0x200UL
#define RV_MISA_V_BIT     (1UL << 21)

static atomic_int g_rvv_state = 0; /* 0 = untested, 1 = active, -1 = disabled */
static uint32_t g_rvv_vlen_bits;
static atomic_uint_least64_t g_rvv_dispatches = 0;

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

static inline void rv_enable_vs_if_off(void)
{
	unsigned long st = rv_read_status();

	if ((st & RV_STATUS_VS_MASK) == 0UL) {
#if defined(CONFIG_RISCV_S_MODE)
		__asm__ volatile("csrs sstatus, %0" :: "r"(RV_STATUS_VS_INIT) : "memory");
#else
		__asm__ volatile("csrs mstatus, %0" :: "r"(RV_STATUS_VS_INIT) : "memory");
#endif
	}
}

static inline unsigned long rv_read_vlenb_raw(void)
{
	unsigned long vlenb = 0UL;

	/* Read vlenb by numeric CSR address (0xc22) without requiring +v in this unit. */
	__asm__ volatile("csrr %0, 0xc22" : "=r"(vlenb));
	return vlenb;
}

static bool rv_dt_has_ext(const char *ext)
{
#if defined(__ZEPHYR__) && DT_NODE_EXISTS(DT_PATH(cpus)) && \
	DT_NODE_HAS_PROP(DT_PATH(cpus), riscv_isa_extensions)
	static const char *const k_exts[] = DT_PROP(DT_PATH(cpus), riscv_isa_extensions);

	for (size_t i = 0U; i < sizeof(k_exts) / sizeof(k_exts[0]); ++i) {
		const char *a = k_exts[i];
		const char *b = ext;

		while (*a && *b && *a == *b) {
			a++;
			b++;
		}
		if (*a == '\0' && *b == '\0') {
			return true;
		}
	}
	return false;
#else
	(void)ext;
	return false;
#endif
}

static bool rv_hw_supports_v(void)
{
#if defined(CONFIG_RISCV_VECTOR)
	return true;
#elif defined(CONFIG_ZLLM_RISCV_RVV_COMPAT)
	if (!rv_dt_has_ext("v")) {
		return false;
	}
#if !defined(CONFIG_RISCV_S_MODE)
	unsigned long misa = 0UL;

	__asm__ volatile("csrr %0, misa" : "=r"(misa));
	if (misa != 0UL && (misa & RV_MISA_V_BIT) == 0UL) {
		return false;
	}
#endif
	return true;
#else
	return false;
#endif
}

void zllm_riscv_rvv_init(void)
{
	int cur = atomic_load_explicit(&g_rvv_state, memory_order_acquire);

	if (cur != 0) {
#if defined(CONFIG_ZLLM_RISCV_RVV_COMPAT) && !defined(CONFIG_RISCV_VECTOR)
		if (cur > 0) {
			rv_enable_vs_if_off();
		}
#endif
		return;
	}

	if (!rv_hw_supports_v()) {
		atomic_store_explicit(&g_rvv_state, -1, memory_order_release);
		return;
	}

#if defined(CONFIG_ZLLM_RISCV_RVV_COMPAT) && !defined(CONFIG_RISCV_VECTOR)
	rv_enable_vs_if_off();
#endif

	unsigned long vlenb = rv_read_vlenb_raw();

	if (vlenb < 16UL || (vlenb & (vlenb - 1UL)) != 0UL) {
		atomic_store_explicit(&g_rvv_state, -1, memory_order_release);
		return;
	}
#if defined(CONFIG_ZLLM_RISCV_RVV_CTX_HOOK)
	if (vlenb * 8UL > (unsigned long)CONFIG_ZLLM_RISCV_RVV_MAX_VLEN) {
		atomic_store_explicit(&g_rvv_state, -1, memory_order_release);
		return;
	}
#endif

	g_rvv_vlen_bits = (uint32_t)(vlenb * 8UL);
	atomic_store_explicit(&g_rvv_state, 1, memory_order_release);
}

bool zllm_riscv_rvv_available(void)
{
	int st = atomic_load_explicit(&g_rvv_state, memory_order_acquire);

	if (st == 0) {
		zllm_riscv_rvv_init();
		st = atomic_load_explicit(&g_rvv_state, memory_order_acquire);
	}
	return st > 0;
}

bool zllm_riscv_rvv_enter(void)
{
	if (!zllm_riscv_rvv_available()) {
		return false;
	}

#if defined(CONFIG_ZLLM_RISCV_RVV_COMPAT) && !defined(CONFIG_RISCV_VECTOR)
	/*
	 * Ensure both VS and scalar FS are active before entering RVV compute on
	 * stock Zephyr builds where the kernel does not decode OP-V FP traps.
	 */
	rv_enable_vs_if_off();
	float fp_touch = 0.0f;

	__asm__ volatile("" : "+f"(fp_touch));
#endif
	atomic_fetch_add_explicit(&g_rvv_dispatches, 1ULL, memory_order_relaxed);
	return true;
}

void zllm_riscv_rvv_record_dispatch(void)
{
	atomic_fetch_add_explicit(&g_rvv_dispatches, 1ULL, memory_order_relaxed);
}

uint32_t zllm_riscv_rvv_vlen_bits(void)
{
	(void)zllm_riscv_rvv_available();
	return g_rvv_vlen_bits;
}

uint64_t zllm_riscv_rvv_dispatch_count(void)
{
	return atomic_load_explicit(&g_rvv_dispatches, memory_order_relaxed);
}

bool zllm_riscv_has_zvfhmin(void)
{
	return zllm_riscv_rvv_available() && rv_dt_has_ext("zvfhmin");
}

bool zllm_riscv_has_zfhmin(void)
{
	return rv_dt_has_ext("zfhmin") || rv_dt_has_ext("zfh");
}

bool zllm_riscv_has_zicbop(void)
{
	return rv_dt_has_ext("zicbop");
}

bool zllm_riscv_has_zihintpause(void)
{
	return rv_dt_has_ext("zihintpause");
}

#ifdef __ZEPHYR__
static int zllm_riscv_rvv_sys_init(void)
{
	zllm_riscv_rvv_init();
	return 0;
}

SYS_INIT(zllm_riscv_rvv_sys_init, POST_KERNEL, CONFIG_KERNEL_INIT_PRIORITY_DEFAULT);
#endif
