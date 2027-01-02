/*
 * Copyright (c) 2026 Process Mission
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef ZLLM_RVV_TRACING_H
#define ZLLM_RVV_TRACING_H

#ifdef __cplusplus
extern "C" {
#endif

struct k_thread;

void zllm_riscv_rvv_ctx_switched_out(void);
void zllm_riscv_rvv_ctx_switched_in(void);
void zllm_riscv_rvv_ctx_thread_create(struct k_thread *thread);
void zllm_riscv_rvv_ctx_thread_abort(struct k_thread *thread);

#define sys_port_trace_k_thread_switched_out()     zllm_riscv_rvv_ctx_switched_out()
#define sys_port_trace_k_thread_switched_in()      zllm_riscv_rvv_ctx_switched_in()
#define sys_port_trace_k_thread_create(new_thread) zllm_riscv_rvv_ctx_thread_create(new_thread)
#define sys_port_trace_k_thread_abort(thread)      zllm_riscv_rvv_ctx_thread_abort(thread)

void sys_trace_isr_enter(void);
void sys_trace_isr_exit(void);
void sys_trace_isr_exit_to_scheduler(void);
void sys_trace_idle(void);
void sys_trace_idle_exit(void);

#define sys_trace_sys_init_enter(entry, level)     do { (void)(entry); (void)(level); } while (0)
#define sys_trace_sys_init_exit(entry, level, res) \
	do { (void)(entry); (void)(level); (void)(res); } while (0)
#define sys_trace_named_event(name, arg0, arg1) \
	do { (void)(name); (void)(arg0); (void)(arg1); } while (0)

#include <zephyr/tracing/tracing_hooks.h>

#ifdef __cplusplus
}
#endif

#endif /* ZLLM_RVV_TRACING_H */
