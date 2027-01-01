/* SPDX-License-Identifier: Apache-2.0 */
#ifndef GAIT_PERCEPTION_H
#define GAIT_PERCEPTION_H

#include "walk.h"

enum { CAMERA_OFF, CAMERA_MONITOR, CAMERA_ASSIST };

struct camera_log {
    struct hw_view view;
    uint32_t sample_us, compute_us, worker_cpu;
    uint32_t dropped, errors, control_cpu;
    int32_t steer_mrad, lift_um;
    uint32_t slot, completed_cycles;
};

int perception_start(void);
void perception_sample(const struct hw_input *input, struct camera_log *log);

#endif
