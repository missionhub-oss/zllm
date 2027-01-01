/* SPDX-License-Identifier: Apache-2.0 */
#ifndef HW_NETWORK_H
#define HW_NETWORK_H

#include "frames.h"
#include <stddef.h>

struct hw_capture {
    double angle[HW_AXES], velocity[HW_AXES], current[HW_AXES];
    double bus[HW_AXES], temperature[HW_AXES];
    uint16_t codes[HW_AXES][6];
};

struct hw_telemetry {
    double torque[HW_AXES], actual[HW_AXES], current[HW_AXES], winding[HW_AXES];
    double stats[4];
    struct hw_capture sensors;
    uint64_t sample_ns[HW_AXES][2];
    uint64_t arrival_ns[HW_AXES][2];
    uint64_t applied_ns[HW_AXES][2];
};

size_t hw_network_size(void);
#ifdef HW_PRESSURE_API
void hw_pressure_sample(void *state, const uint16_t readings[8]);
#endif
size_t hw_telemetry_size(void);
void hw_network_init(void *state, void *drive, const double *position, const double *bias,
                     struct hw_telemetry *trace);
int hw_network_dispatch(void *state, const struct ax650x_can_frame *commands, uint64_t sample_ns,
                        uint64_t dispatch_ns, uint64_t (*timestamps)[2]);
int hw_network_step(void *state, void *drive, const double *position, const double *speed,
                    const double *bias, struct hw_telemetry *trace, int electric);
int hw_network_measure(void *state, const struct hw_telemetry *trace, const float *imu,
                       uint32_t imu_us, uint32_t now_us, struct hw_report *report);

#endif
