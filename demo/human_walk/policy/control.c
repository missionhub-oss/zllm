/* SPDX-License-Identifier: Apache-2.0 */
#include <math.h>
#include <string.h>
#include "walk.h"

static float clampf(float v, float lo, float hi)
{
    return v < lo ? lo : (v > hi ? hi : v);
}

size_t hw_state_size(void)
{
    return sizeof(struct hw_state);
}

void hw_control(struct hw_state *state, const struct hw_reference *plan,
                const struct hw_input *input, struct hw_output *output)
{
    const float dt = 1.0f / HW_HZ;
    state->tick = input->elapsed_us / (1000000 / HW_HZ);
    uint32_t idx = state->tick < HW_FRAMES ? state->tick : HW_FRAMES - 1;
    const struct hw_reference *target = &plan[idx];

    memcpy(output->q, target->q, sizeof(output->q));
    memcpy(output->dq, target->dq, sizeof(output->dq));
    memcpy(output->feedforward, target->feedforward, sizeof(output->feedforward));

    /* Extract torso Euler attitude from onboard IMU quaternion. */
    float w = input->quat[0];
    float x = input->quat[1];
    float y = input->quat[2];
    float z = input->quat[3];
    float roll = atan2f(2.0f * (w * x + y * z), 1.0f - 2.0f * (x * x + y * y));
    float pitch = asinf(clampf(2.0f * (w * y - z * x), -1.0f, 1.0f));
    float yaw = atan2f(2.0f * (w * z + x * y), 1.0f - 2.0f * (y * y + z * z));

    /* A six axis IMU has no absolute heading. Acquire the local forward direction
     * after both feet have settled, before weight transfer begins. */
    if (idx < HW_STAND - HW_HZ / 2) {
        state->heading = yaw;
    }
    if (idx < HW_HZ / 4) {
        return;
    }
    float e_roll = target->roll - roll;
    float e_pitch = target->pitch - pitch;
    float e_yaw = state->heading + target->yaw - yaw;
    if (e_yaw > 3.1415926f) {
        e_yaw -= 6.2831853f;
    } else if (e_yaw < -3.1415926f) {
        e_yaw += 6.2831853f;
    }

    float droll = input->gyro[0];
    float dpitch = input->gyro[1];
    float dyaw = input->gyro[2];

    /* Gentle damped attitude stabilization with leaky integrators. */
    state->roll_i = clampf(state->roll_i * 0.995f + e_roll * dt, -0.025f, 0.025f);
    state->pitch_i = clampf(state->pitch_i * 0.995f + e_pitch * dt, -0.025f, 0.025f);
    state->yaw_i = clampf(state->yaw_i * 0.995f + e_yaw * dt, -0.04f, 0.04f);

    float u_pitch_ank = clampf(0.24f * e_pitch - 0.022f * dpitch + 0.20f * state->pitch_i, -0.06f, 0.06f);
    float u_pitch_hip = clampf(0.18f * e_pitch - 0.018f * dpitch, -0.04f, 0.04f);
    float u_roll_ank = clampf(0.25f * e_roll - 0.022f * droll + 0.25f * state->roll_i, -0.05f, 0.05f);
    float u_roll_hip = clampf(0.12f * e_roll - 0.010f * droll, -0.03f, 0.03f);
    float u_yaw_st = clampf(0.15f * e_yaw - 0.015f * dyaw, -0.04f, 0.04f);
    float u_yaw_sw = clampf(0.35f * e_yaw + 0.25f * state->yaw_i, -0.06f, 0.06f);

    const float inv_sqrt2 = 0.70710678f;
    float load[2] = {clampf(target->left_load, 0.0f, 1.0f),
                     clampf(1.0f - target->left_load, 0.0f, 1.0f)};

    for (int side = 0; side < 2; ++side) {
        int b = side * 6;
        float w_st = load[side];
        float w_sw = 1.0f - w_st;

        /* Canted 45 deg hip roll/yaw mapping: roll = (hr+hy)/sqrt2, yaw = (hr-hy)/sqrt2. */
        float d_roll_hip = -w_st * u_roll_hip;
        float d_yaw_hip = -w_st * u_yaw_st + w_sw * u_yaw_sw;
        output->q[b + 0] += inv_sqrt2 * (d_roll_hip + d_yaw_hip);
        output->q[b + 1] += inv_sqrt2 * (d_roll_hip - d_yaw_hip);
        output->q[b + 2] -= w_st * u_pitch_hip;
        output->q[b + 4] -= w_st * u_pitch_ank;
        output->q[b + 5] -= w_st * u_roll_ank;
    }
}
