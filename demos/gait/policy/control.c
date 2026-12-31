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

static float smooth(float x)
{
    x = clampf(x, 0.0f, 1.0f);
    return x * x * (3.0f - 2.0f * x);
}

/* Shorten the higher leg without moving the ankle forward or changing sole pitch. */
static void raise_ankle(double hip, double knee, double rise, float delta[3])
{
    /* Keep precision near full extension before differencing adjacent targets. */
    const double thigh = 0.15, shin = 0.16;
    double x = -thigh * sin(hip) - shin * sin(hip + knee);
    double z = thigh * cos(hip) + shin * cos(hip + knee);
    double cosine = cos(knee) + rise * (rise - 2 * z) / (2 * thigh * shin);
    double bent = acos(fmax(-1.0, fmin(1.0, cosine)));
    double direction = atan2(shin * sin(bent), thigh + shin * cos(bent));
    delta[0] = (float)(atan2(-x, z - rise) - direction - hip);
    delta[1] = (float)(bent - knee);
    delta[2] -= delta[0] + delta[1];
}

static void adapt_step(struct hw_state *s, const struct hw_reference *ref,
                       const struct hw_input *input, struct hw_output *out, float pitch)
{
    if (s->tick < HW_STAND + HW_TRANSFER || s->tick >= HW_WALK_END - HW_TRANSFER) {
        return;
    }
    int frame = s->tick - HW_STAND - HW_TRANSFER;
    int step = frame / HW_STEP;
    int stance = step % 2;
    float phase = (frame % HW_STEP) / (float)HW_STEP;
    s->body_pitch += 0.18f * (pitch - s->body_pitch);
    s->pitch_rate += 0.18f * (input->gyro[1] - s->pitch_rate);

    /* Ignore heel strike and toe off. Positive grade means uphill. */
    if (phase >= 0.145f && phase <= 0.665f) {
        int j = stance * 6 + 2;
        float sole = pitch + input->q[j] + input->q[j + 1] + input->q[j + 2];
        s->sole_grade += 0.06f * (clampf(-sole, -0.16f, 0.16f) - s->sole_grade);
    }
    float target = s->sole_grade - clampf(s->sole_grade, -0.022f, 0.022f);
    s->grade += clampf(0.12f * (target - s->grade), -0.004f, 0.004f);
    float fade = smooth((HW_STEPS + 0.95f - step - phase) / 0.80f);
    float grade = s->grade * fade;
    float error = s->body_pitch - ref->pitch;
    /* Move the swing ankle under the predicted fall while keeping the foot parallel. */
    float predicted = error + 0.10f * s->pitch_rate;
    float excursion = predicted - clampf(predicted, -0.025f, 0.025f);
    float placement = fade * clampf(-0.60f * excursion, -0.15f, 0.15f);
    float lean = 0.20f * fmaxf(grade, 0.0f);
    for (int side = 0; side < 2; ++side) {
        int j = side * 6 + 2;
        float support = side ? 1.0f - ref->left_load : ref->left_load;
        float load = support * fade * smooth(frame / 40.0f);
        float delta[3] = {0, 0, -0.50f * grade};
        float envelope;
        if (grade > 0.0f) {
            envelope = side == stance ? smooth(1.0f - phase / 0.52f)
                                      : smooth((phase - 0.38f) / 0.55f);
        } else {
            envelope = side == stance ? smooth((phase - 0.47f) / 0.52f)
                                      : smooth(1.0f - phase / 0.62f);
        }
        float rise = 0.125f * fabsf(grade) * envelope;
        if (rise > 0.0f) {
            raise_ankle(ref->q[j] + ref->pitch, ref->q[j + 1], rise, delta);
        }
        for (int k = 0; k < 3; ++k) {
            out->q[j + k] += delta[k];
            out->dq[j + k] += (0.5f * HW_HZ) * (delta[k] - s->leg_offset[side][k]);
            s->leg_offset[side][k] = delta[k];
        }
        out->q[j + 2] += load * clampf(0.55f * error + 0.075f * s->pitch_rate, -0.15f, 0.15f);
        out->q[j] += load * clampf(0.25f * error + 0.018f * s->pitch_rate, -0.12f, 0.12f);
        /* Retain part of the correction through heel strike and unload it gradually. */
        float transfer = side == stance ? smooth(1.0f - phase / 0.60f)
                                        : smooth((phase - 0.70f) / 0.30f);
        float shift = (1.0f - support + 0.30f * support * transfer) * placement;
        out->q[j] += shift - lean;
        out->q[j + 2] -= shift;
    }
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
    float pitch = (float)asin(clampf(2.0f * (w * y - z * x), -1.0f, 1.0f));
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
    /* Maintain lateral damping through the last transfer onto level ground. */
    float damping = 0.0f;
    if (idx >= HW_STAND && idx < HW_WALK_END + HW_HZ) {
        state->roll_rate += 0.18f * (droll - state->roll_rate);
        damping = smooth((idx - HW_STAND) / 60.0f) *
                  smooth((HW_WALK_END + HW_HZ - idx) / 120.0f);
    }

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
        output->q[b + 5] += damping * w_st * clampf(0.065f * state->roll_rate, -0.12f, 0.12f);
    }
    adapt_step(state, target, input, output, pitch);
}
