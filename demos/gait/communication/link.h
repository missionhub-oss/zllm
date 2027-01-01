/* SPDX-License-Identifier: Apache-2.0 */
#ifndef ZLLM_GAIT_LINK_H
#define ZLLM_GAIT_LINK_H

#include "walk.h"
#ifdef HW_VISION_API
struct camera_log {
    struct hw_view view;
    uint32_t sample_us, compute_us, worker_cpu;
    uint32_t dropped, errors, control_cpu;
    int32_t steer_mrad, lift_um;
    uint32_t slot, completed_cycles;
#ifdef HW_AUTO_API
    int32_t width_mm, bearing_mrad;
#endif
};
#endif

enum {
#ifdef HW_PRESSURE_API
    HW_ABI = 0x574c4b34,
#else
    HW_ABI = 0x574c4b33,
#endif
    HW_IDLE = 1,
    HW_RUNNING = 2,
    HW_DONE = 3,
    HW_ERROR = 4,
    HW_TRACE_OFFSET = 4096,
};

struct hw_mailbox {
    uint32_t abi;
    uint32_t status;
    uint32_t request;
    uint32_t response;
    uint32_t frames;
    uint32_t hz;
    uint64_t start_cycles;
    uint64_t end_cycles;
    char policy_id[65];
    /* Published by Zephyr for independent replay after the command leaves the gateway. */
    struct hw_input observed;
#ifdef HW_VISION_API
    struct camera_log camera;
#endif
#ifdef HW_AUTO_API
    struct hw_motion_log navigation;
#endif
};

static inline uint32_t hw_read(const uint32_t *value)
{
    return __atomic_load_n(value, __ATOMIC_ACQUIRE);
}

static inline void hw_publish(uint32_t *value, uint32_t update)
{
    __atomic_store_n(value, update, __ATOMIC_RELEASE);
}

#endif
