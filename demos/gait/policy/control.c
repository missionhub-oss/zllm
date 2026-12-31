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

int hw_use_compass(uint32_t mode)
{
    return mode == HW_TRACK_WALK;
}

uint32_t hw_set_mode(struct hw_state *state, uint32_t mode)
{
    if (mode >= HW_MOTIONS) {
        return 0;
    }
    state->mode = mode;
    return hw_schedule(mode).frames;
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
    struct hw_schedule timing = hw_schedule(s->mode);
    if (s->tick < HW_STAND + HW_TRANSFER || s->tick >= timing.end - HW_TRANSFER) {
        return;
    }
    int frame = s->tick - HW_STAND - HW_TRANSFER;
    int step = frame / timing.ticks;
    int stance = step % 2;
    float phase = (frame % timing.ticks) / (float)timing.ticks;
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
    float fade = smooth((timing.steps + 0.95f - step - phase) / 0.80f);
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

/* Level the range fan with the measured torso attitude. Discard returns from
 * the moving legs and limit how fast a new surface can change the command. */
static float look_ahead(struct hw_state *s, const struct hw_input *in, float pitch)
{
    if (in->range_us != s->range_us) {
        float x[4], z[4];
        s->range_us = in->range_us;
        for (int i = 0; i < 4; ++i) {
            float angle = (-4 + 13 * i) * 0.017453293f - pitch + 0.003f * in->gyro[1];
            x[i] = in->range_mm[i] * (float)sin(angle);
            z[i] = -in->range_mm[i] * (float)cos(angle);
        }
        float near = (z[2] - z[0]) / fmaxf(150, x[2] - x[0]);
        float far = (z[3] - z[1]) / fmaxf(180, x[3] - x[1]);
        if (z[1] < -460 && z[1] > -720 && z[3] < -425 && z[3] > -720 && fabsf(far) < 0.22f) {
            if (!(z[0] < -460 && z[0] > -720 && z[2] < -440 && z[2] > -720 &&
                  fabsf(near - far) < 0.102f)) {
                near = far;
            }
            s->near_grade += 0.34f * (near - s->near_grade);
            s->far_grade += 0.34f * (far - s->far_grade);
        } else {
            s->near_grade *= 0.90f;
            s->far_grade *= 0.90f;
        }
    }
    float slope = s->near_grade + 0.55f * (s->far_grade - s->near_grade);
    float aim = slope - clampf(slope, -0.030f, 0.030f);
    s->preview_grade += clampf(0.14f * (aim - s->preview_grade), -0.0025f, 0.0025f);
    return s->preview_grade < 0.0f ? 0.5f * s->preview_grade : s->preview_grade;
}

static void running_feedback(struct hw_state *s, const struct hw_reference *ref,
                             const struct hw_input *in, struct hw_output *out,
                             struct hw_schedule timing, float pitch)
{
    int f = (int)s->tick - HW_STAND - HW_TRANSFER;
    float t = f / (float)timing.ticks;
    float phase = t - floorf(t);
    int stance = f >= 0 ? (f / timing.ticks) % 2 : 0;
    float fade = smooth((t + 0.5f) / 0.68f) * smooth((timing.steps + 1.5f - t) / 0.68f);
    float error = s->body_pitch - ref->pitch;
    float grade = fade * look_ahead(s, in, pitch);
    float velocity = 0.30f * HW_HZ * (grade - s->preview_offset);
    s->preview_offset = grade;

    /* Compare pelvis travel relative to the supporting ankle with the previous
     * reference sample, accounting for one control period of sensor latency. */
    if (phase >= 0.25f && phase <= 0.72f) {
        int j = 6 * stance + 2;
        const struct hw_reference *previous = ref - 1;
        float hip = in->q[j] + pitch;
        float target = previous->q[j] + previous->pitch;
        float dx = (float)(0.15 * (sin(hip) - sin(target)) +
                           0.16 * (sin(hip + in->q[j + 1]) - sin(target + previous->q[j + 1])));
        s->stance_error += 0.11f * (clampf(dx, -0.125f, 0.125f) - s->stance_error);
    }
    float excess = s->stance_error - clampf(s->stance_error, -0.012f, 0.012f);
    float catch_up = clampf(-1.6f * excess, -0.16f, 0.16f);
    for (int side = 0; side < 2; ++side) {
        int j = 6 * side + 2;
        float load = side ? 1.0f - ref->left_load : ref->left_load;
        float weight = load * fade;
        out->q[j] += weight * (0.12f * error + 0.018f * s->pitch_rate);
        out->q[j + 2] += weight * (0.12f * error + 0.006f * s->pitch_rate);

        out->q[j] -= 0.18f * grade;
        out->q[j + 2] -= 0.10f * grade;
        out->dq[j] -= 0.18f * velocity;
        out->dq[j + 2] -= 0.10f * velocity;
        float transfer = side == stance ? smooth(1.0f - phase / 0.6f)
                                        : smooth((phase - 0.70f) / 0.30f);
        float shift = fade * (1.0f - load + 0.15f * load * transfer) * catch_up;
        out->q[j] += shift;
        out->q[j + 2] -= shift;
        /* Keep the toe clear during forward swing without lifting the heel at landing. */
        float u = side != stance ? phase : (phase < 0.5f ? phase + 1 : phase - 1);
        float toe = -0.030f * fade * smooth((u - 0.13f) / 0.28f) * smooth((0.78f - u) / 0.24f);
        out->q[j + 2] += toe;
        out->dq[j + 2] += 0.60f * HW_HZ * (toe - s->toe_offset[side]);
        s->toe_offset[side] = toe;
    }
}

static void lateral_recovery(struct hw_state *s, const struct hw_reference *ref,
                             struct hw_output *out, struct hw_schedule timing, float roll)
{
    float t = ((int)s->tick - HW_STAND - HW_TRANSFER) / (float)timing.ticks;
    float fade = smooth((t + 0.5f) / 0.68f) * smooth((timing.steps + 1.5f - t) / 0.68f);
    s->body_roll += 0.15f * (roll - s->body_roll);
    float predicted = s->body_roll + 0.12f * s->roll_rate;
    float excursion = predicted - clampf(predicted, -0.060f, 0.060f);
    float target = clampf(-0.65f * excursion, -0.16f, 0.16f);
    s->lateral_step += 0.16f * (target - s->lateral_step);
    for (int side = 0; side < 2; ++side) {
        float load = side ? 1.0f - ref->left_load : ref->left_load;
        s->held_roll[side] = load < 0.25f ? s->lateral_step : 0.95f * s->held_roll[side];
        float shift = fade * s->held_roll[side];
        out->q[6 * side] += 0.70710678f * shift;
        out->q[6 * side + 1] += 0.70710678f * shift;
        out->q[6 * side + 5] -= shift;
    }
}

void hw_control(struct hw_state *state, const struct hw_reference *plan,
                const struct hw_input *input, struct hw_output *output)
{
    const float dt = 1.0f / HW_HZ;
    state->tick = input->elapsed_us / (1000000 / HW_HZ);
    struct hw_schedule timing = hw_schedule(state->mode);
    uint32_t idx = state->tick < timing.frames ? state->tick : timing.frames - 1;
    const struct hw_reference *target = &plan[idx];

    memcpy(output->q, target->q, sizeof(output->q));
    memcpy(output->dq, target->dq, sizeof(output->dq));
    memcpy(output->feedforward, target->feedforward, sizeof(output->feedforward));

    /* Extract torso Euler attitude from onboard IMU quaternion. */
    float w = input->quat[0];
    float x = input->quat[1];
    float y = input->quat[2];
    float z = input->quat[3];
    float roll = (float)atan2(2.0f * (w * x + y * z), 1.0f - 2.0f * (x * x + y * y));
    float pitch = (float)asin(clampf(2.0f * (w * y - z * x), -1.0f, 1.0f));
    float yaw = (float)atan2(2.0f * (w * z + x * y), 1.0f - 2.0f * (y * y + z * z));

    /* The calibrated course runs along magnetic east. In inertial mode keep
     * the settled startup heading instead. */
    if (idx < HW_STAND - HW_HZ / 2) {
        state->heading = hw_use_compass(state->mode) ? 0.0f : yaw;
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
    if (idx >= HW_STAND && idx < timing.end + HW_HZ) {
        state->roll_rate += 0.18f * (droll - state->roll_rate);
        damping = smooth((idx - HW_STAND) / 60.0f) *
                  smooth((timing.end + HW_HZ - idx) / 120.0f);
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
    if (idx >= HW_STAND && idx < timing.end) {
        if (state->mode == HW_RUN || state->mode == HW_TRACK_RUN) {
            running_feedback(state, target, input, output, timing, pitch);
        } else if (state->mode == HW_TRACK_WALK) {
            lateral_recovery(state, target, output, timing, roll);
        }
    }
    /* Leave room for servo tracking error inside the mechanical ankle limits. */
    for (int j = 4; j < 12; j += 6) {
        float angle = clampf(output->q[j], -0.765f, 0.765f);
        if (angle != output->q[j] && angle * output->dq[j] > 0) {
            output->dq[j] = 0;
        }
        output->q[j] = angle;
    }
}
