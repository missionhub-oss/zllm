/* SPDX-License-Identifier: Apache-2.0 */
#ifndef WALK_FRAMES_H
#define WALK_FRAMES_H

#include "ax650x_gateway.h"
#include "walk.h"

enum { HW_PORTS = 4, HW_PACKETS = 2 * HW_AXES + HW_PORTS };

struct hw_report {
    uint32_t imu[AX650X_SENSOR_WORDS];
    struct ax650x_can_frame frames[HW_PACKETS];
};

int hw_sensors(const struct hw_report *report, struct hw_input *input);
int hw_decode_report(struct hw_report *report, int compass, struct hw_input *input);
void hw_commands(const struct hw_output *command, struct ax650x_can_frame *frames);
int hw_unpack_commands(const struct ax650x_can_frame *frames, struct hw_output *command);
void hw_report_sensors(const struct hw_input *sample, const float *pos3, const float *voltage,
                       uint32_t imu_us, struct hw_report *report);

#endif
