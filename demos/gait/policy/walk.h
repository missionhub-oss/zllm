/* SPDX-License-Identifier: Apache-2.0 */
#ifndef ZLLM_GAIT_POLICY_H
#define ZLLM_GAIT_POLICY_H

#include <stdint.h>

enum {
    HW_AXES = 22,
    HW_HZ = 250,
    HW_STAND = 2 * HW_HZ,
    HW_STEP = 101,
    HW_STEPS = 28,
    HW_TRANSFER = 64,
    HW_WALK_END = HW_STAND + 2 * HW_TRANSFER + (HW_STEPS + 1) * HW_STEP,
    HW_FRAMES = HW_WALK_END + 4 * HW_HZ + 1,
};

/* Joint order is left leg, right leg, left arm, right arm. All units are SI. */
struct hw_reference {
    float q[HW_AXES];
    float dq[HW_AXES];
    float feedforward[HW_AXES];
    float left_load;
    float pitch;
    float roll;
    float yaw;
};

struct hw_input {
    float q[HW_AXES];
    float dq[HW_AXES];
    float current[HW_AXES];
    float quat[4];
    float gyro[3];
    float accel[3];
    float voltage;
    uint32_t elapsed_us;
};

struct hw_output {
    float q[HW_AXES];
    float dq[HW_AXES];
    float feedforward[HW_AXES];
};

struct hw_state {
    uint32_t tick;
    float roll_i;
    float pitch_i;
    float yaw_i;
    float heading;
    float body_pitch;
    float pitch_rate;
    float roll_rate;
    float sole_grade;
    float grade;
    float leg_offset[2][3];
};

void hw_control(struct hw_state *state, const struct hw_reference *plan,
                const struct hw_input *input, struct hw_output *output);
void hw_servo(const struct hw_output *command, const double *q, const double *dq,
              double elapsed, double *torque);

#endif
