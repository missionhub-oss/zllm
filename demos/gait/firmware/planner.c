/* SPDX-License-Identifier: Apache-2.0 */
#include <zephyr/kernel.h>
#include "planner.h"
#include "perception.h"

static K_THREAD_STACK_DEFINE(planner_stack, 24576);
static K_SEM_DEFINE(request, 0, 1);
static struct k_thread worker;
static uint32_t peak_us, count;
static uint64_t slice_end;
enum { SLICE_US = 2340 };

/* Yield before the gateway needs the next sample. */
static void checkpoint(void)
{
    if (perception_busy() || k_cycle_get_64() >= slice_end) {
        k_sem_take(&request, K_FOREVER);
        slice_end = k_cycle_get_64() + k_us_to_cyc_floor64(SLICE_US);
    }
}

static void plan(void *ctx, void *p2, void *p3)
{
    struct engine *engine = ctx;
    ARG_UNUSED(p2);
    ARG_UNUSED(p3);
    for (;;) {
        k_sem_take(&request, K_FOREVER);
        if (planner_status(engine) == PLAN_QUEUED) {
            uint64_t start = k_cycle_get_64();
            slice_end = start + k_us_to_cyc_floor64(SLICE_US);
            engine_advance(engine, checkpoint);
            uint32_t elapsed = k_cyc_to_us_ceil32(k_cycle_get_64() - start);
            peak_us = MAX(elapsed, peak_us);
            count++;
        }
    }
}

int planner_start(struct engine *engine)
{
    k_tid_t tid = k_thread_create(&worker, planner_stack, K_THREAD_STACK_SIZEOF(planner_stack),
                                  plan, engine, NULL, NULL, K_PRIO_PREEMPT(2), 0, K_FOREVER);
    int ret = k_thread_cpu_pin(tid, 2);
    if (!ret) {
        k_thread_start(tid);
    }
    return ret;
}

void planner_wake(struct engine *engine)
{
    int state = planner_status(engine);
    if ((state == PLAN_QUEUED || state == PLAN_BUSY) && !perception_pending()) {
        k_sem_give(&request);
    }
}

bool planner_missed(struct engine *engine, uint32_t tick)
{
    if (!engine->paused && tick >= engine->ready && planner_status(engine) != PLAN_READY) {
        printk("Preview deadline missed at %u, state %d, peak %u us\n", tick,
               planner_status(engine), peak_us);
        return true;
    }
    return false;
}

void planner_report(void)
{
    printk("Motion plans %u, peak %u us\n", count, peak_us);
}
