/* SPDX-License-Identifier: Apache-2.0 */
#include <math.h>
#include <string.h>
#include "walk.h"

static float clampf(float v, float lo, float hi)
{
    return v < lo ? lo : (v > hi ? hi : v);
}

static int running(uint32_t mode)
{
    return mode == HW_RUN || mode == HW_TRACK_RUN;
}

size_t hw_state_size(void)
{
    return sizeof(struct hw_state);
}

int hw_use_compass(uint32_t mode)
{
    return mode == HW_WALK || mode == HW_TRACK_WALK || mode == HW_AUTO || mode == HW_CIRCUIT;
}

uint32_t hw_set_mode(struct hw_state *state, uint32_t mode)
{
    if (mode >= HW_MOTIONS) {
        return 0;
    }
    state->nav.enabled = mode == HW_CIRCUIT ? 2 : mode == HW_AUTO;
    state->mode = state->nav.enabled ? HW_TRACK_WALK : mode;
    return hw_schedule(mode).frames;
}

static float smooth(float x)
{
    x = clampf(x, 0.0f, 1.0f);
    return x * x * (3.0f - 2.0f * x);
}

void hw_set_view(struct hw_state *state, const struct hw_view *view)
{
    state->view = *view;
}

static void visual_feedback(struct hw_state *s, const struct hw_input *in, float yaw_error)
{
    const struct hw_view *v = &s->view;
    float target = 0, rise = 0;
    if (v->sequence && in->elapsed_us - v->captured_us <= HW_VIEW_TIMEOUT_US) {
        if (s->nav.enabled && (s->nav.report.width_mm || s->nav.report.bearing_mrad)) {
            float aim = 0.001f * s->nav.report.bearing_mrad - yaw_error;
            target = clampf(aim,-0.24f,0.24f);
        } else if (v->pairs >= 5) {
            float aim = v->direction_mrad * 0.001f - yaw_error + v->center_mm * 0.0005f;
            float limit = v->surface == HW_ROUGH ? 0.095f : 0.15f;
            target = clampf(aim, -limit, limit);
        }
        if (v->captured_us != s->previous_frame_us) {
            uint32_t gap = v->captured_us - s->previous_frame_us;
            /* Require two consistent images before carrying a ridge below the lens. */
            if (gap <= HW_VIEW_TIMEOUT_US && v->hazard == HW_RIDGE && v->range_mm < 600 &&
                s->ridge_mm > 0 && v->range_mm <= s->ridge_mm + 25 &&
                v->range_mm >= s->ridge_mm - 130) {
                s->clearance_until = v->captured_us +
                    (running(s->mode) ? 1100000u : 1600000u);
            }
            s->ridge_mm = v->hazard == HW_RIDGE ? v->range_mm : 0;
            s->previous_frame_us = v->captured_us;
        }
        if (in->elapsed_us < s->clearance_until) {
            rise = 0.005f;
        } else if (v->surface == HW_ROUGH) {
            rise = 0.0015f;
        }
    } else {
        s->clearance_until = 0;
        s->ridge_mm = 0;
    }
    s->steer += clampf(0.014f * (target - s->steer), -0.0007f, 0.0007f);
    s->clearance += clampf(0.08f * (rise - s->clearance), -0.00016f, 0.00016f);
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
    /* Arrest backward rotation with a shorter step and a supporting hip correction. */
    float backward = fade * clampf(-s->body_pitch - 0.04f, 0.0f, 0.14f);
    placement += 0.40f * backward;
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
        if (s->nav.enabled) {
            /* Leave clearance for both feet on the short running transfers. */
            rise += 0.012f * fade * smooth((fabsf(phase - 0.5f) - 0.145f) / 0.25f) *
                    smooth(frame / 120.0f);
        }
        /* A low hip and a tilted sole both reduce clearance at the outside toe. */
        float toward = side ? s->body_roll : -s->body_roll;
        float u = side == stance ? phase - 1.0f : phase;
        float tilt = clampf(toward - 0.050f, 0.0f, 0.11f) * fade *
                     smooth((u + 0.10f) / 0.24f) * smooth((0.76f - u) / 0.30f);
        rise += 0.19f * tilt;
        delta[2] -= 0.45f * tilt;
        out->q[j + 3] += (side ? -0.60f : 0.60f) * tilt;
        if (side != stance && s->clearance > 0.00001f) {
            rise += fade * s->clearance * smooth((phase - 0.10f) / 0.35f) *
                    smooth((0.90f - phase) / 0.32f);
        }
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
        out->q[j] -= 0.40f * load * backward;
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

enum { WALK_PERIOD = 2 * HW_WALK_TICKS };
extern const struct hw_reference walk_grades[2][WALK_PERIOD];

struct attitude {
    float pitch, roll, yaw;
};

static float outside_band(float value, float width)
{
    return value - clampf(value, -width, width);
}

/* Measured yaw and the stored departure heading may straddle the half turn. */
static float wrap_heading(float error)
{
    const float pi = 3.141592653589793f;
    if (error > pi) {
        return error - 2.0f * pi;
    }
    if (error < -pi) {
        return error + 2.0f * pi;
    }
    return error;
}

/* The supporting sole is reliable only between heel strike and toe off. */
static float walking_grade(struct hw_state *s, const struct hw_input *in,
                           const struct hw_reference *previous, float pitch,
                           int stance, float phase)
{
    if (phase > 0.205f && phase < 0.70f) {
        int j = 6 * stance + 2;
        float angle = pitch - previous->pitch + in->q[j] + in->q[j + 1] + in->q[j + 2]
                      - previous->q[j] - previous->q[j + 1] - previous->q[j + 2];
        s->sole_grade += 0.062f * (clampf(-angle, -0.17f, 0.17f) - s->sole_grade);
    }
    float ahead = look_ahead(s, in, pitch);
    float target = 0.25f * outside_band(s->sole_grade, 0.021f) + 0.75f * ahead;
    s->grade += clampf(0.12f * (target - s->grade), -0.003f, 0.003f);
    return s->grade;
}

/* Retain some level ground posture while the feet straddle a change in grade. */
static float blend_grade(const struct hw_reference *ref, struct hw_output *out,
                         struct attitude body[3], float *left, float grade, int frame,
                         int navigating)
{
    for (int i = 0; i < 3; ++i) {
        body[i] = (struct attitude){ref[-i].pitch, ref[-i].roll, ref[-i].yaw};
    }
    float scale = grade > 0 ? 1.0f / 0.107f : 1.0f / 0.072f;
    float gain = navigating && grade > 0 ? 0.90f : 0.75f;
    float amount = clampf(fabsf(grade) * scale, 0.0f, 1.10f) * gain;
    if (frame < 2 || !amount) {
        return grade;
    }
    const struct hw_reference *profile = walk_grades[grade < 0];
    for (int i = 0; i < 3; ++i) {
        const struct hw_reference *delta = &profile[(frame - i) % WALK_PERIOD];
        if (!navigating || grade < 0) {
            body[i].pitch += 0.4f * amount * delta->pitch;
        }
        body[i].roll += 0.4f * amount * delta->roll;
        body[i].yaw += 0.4f * amount * delta->yaw;
    }
    const struct hw_reference *delta = &profile[frame % WALK_PERIOD];
    *left = clampf(*left + amount * delta->left_load, 0.0f, 1.0f);
    for (int j = 0; j < HW_AXES; ++j) {
        out->q[j] += amount * delta->q[j];
        out->dq[j] += amount * delta->dq[j];
        out->feedforward[j] += amount * delta->feedforward[j];
    }
    return 0.25f * grade;
}

static void walking_feedback(struct hw_state *s, const struct hw_reference *plan,
                             const struct hw_input *in, struct hw_output *out,
                             struct hw_schedule timing, uint32_t idx,
                             float roll, float pitch, float yaw)
{
    if (idx < HW_STAND - 3 * HW_HZ / 5) {
        s->heading = yaw;
    }
    if (idx < 65) {
        return;
    }
    const struct hw_reference *ref = plan + idx;
    int frame = (int)idx - HW_STAND - HW_TRANSFER;
    float t = (float)frame / timing.ticks;
    int step = (int)floorf(t);
    float phase = t - step;
    int stance = step & 1;
    float fade = smooth((t + 0.44f) / 1.18f) * smooth((timing.steps + 1.45f - t) / 1.16f);
    float grade = walking_grade(s, in, ref - 1, pitch, stance, phase) * fade;
    float left = ref->left_load;
    struct attitude body[3];
    grade = blend_grade(ref, out, body, &left, grade, step < timing.steps ? frame : 0,
                        s->nav.enabled);

    /* Subtract planned rotation at the previous sensor sample, including body axis coupling. */
    float p = pitch - body[1].pitch, r = roll - body[1].roll;
    float h = wrap_heading(yaw - s->heading - body[1].yaw);
    float dr = 0.5f * HW_HZ * (body[0].roll - body[2].roll);
    float dp = 0.5f * HW_HZ * (body[0].pitch - body[2].pitch);
    float dh = 0.5f * HW_HZ * (body[0].yaw - body[2].yaw);
    float wr = in->gyro[0] - dr + dh * body[1].pitch;
    float wp = in->gyro[1] - dp - dh * body[1].roll;
    float wh = in->gyro[2] - dh + dp * body[1].roll;
    s->body_pitch += 0.17f * (p - s->body_pitch);
    s->pitch_rate += 0.18f * (wp - s->pitch_rate);
    s->body_roll += 0.17f * (r - s->body_roll);
    s->roll_rate += 0.18f * (wr - s->roll_rate);
    if (idx >= HW_STAND && idx < timing.end) {
        uint32_t exposure = s->view.captured_us / (1000000 / HW_HZ);
        if (s->nav.enabled) {
            uint32_t age = (in->elapsed_us - s->view.captured_us) / (1000000 / HW_HZ);
            exposure = idx > age ? idx - age : idx;
        }
        float heading = exposure <= idx ? plan[exposure].yaw : body[1].yaw;
        visual_feedback(s, in, -h - heading);
        float steering = 0.5f;
        if (s->nav.enabled) {
            /* Keep space for arm movement in a narrow, nearly level corridor. */
            float error = smooth((fabsf(s->steer) - 0.03f) / 0.115f);
            float narrow = smooth((1.97f - s->nav.width * 0.001f) / 0.30f);
            float level = smooth((0.068f - fabsf(s->near_grade)) / 0.035f);
            steering = 0.95f + 0.55f * error * (narrow * level);
        }
        h -= steering * s->steer * fade;
    }

    float x = outside_band(s->body_pitch + 0.10f * s->pitch_rate, 0.032f);
    float y = outside_band(s->body_roll + 0.10f * s->roll_rate, 0.032f);
    s->stance_error += 0.15f * (clampf(-0.74f * x, -0.18f, 0.18f) - s->stance_error);
    s->lateral_step += 0.15f * (clampf(-0.75f * y, -0.17f, 0.17f) - s->lateral_step);
    for (int side = 0; side < 2; ++side) {
        int k = 6 * side, j = k + 2;
        int swing = side != stance;
        float w = side ? 1.0f - left : left;
        float transfer = swing ? smooth((phase - 0.70f) / 0.30f) : smooth(1 - phase / 0.60f);
        float shift = fade * (1.0f - w + 0.30f * w * transfer) * s->stance_error;
        s->held_roll[side] = w < 0.25f ? s->lateral_step : 0.97f * s->held_roll[side];
        float lateral = s->held_roll[side] * fade;
        float hip_roll = w * clampf(0.12f * r + 0.010f * wr, -0.065f, 0.065f) + lateral;
        float hip_yaw = 1.2f * clampf(w * (0.15f * h + 0.015f * wh) -
                                      (1.0f - w) * 0.35f * h, -0.085f, 0.085f);
        out->q[k] += 0.70710678f * (hip_roll + hip_yaw);
        out->q[k + 1] += 0.70710678f * (hip_roll - hip_yaw);
        float rate_gain = s->nav.enabled ? 0.078f : 0.065f;
        float ankle = 0.25f * r + rate_gain * s->roll_rate + 0.022f * wr;
        out->q[k + 5] += w * clampf(ankle, -0.145f, 0.145f) - lateral;

        /* Keep the outer toe above the ground as the swing hip dips. */
        float envelope = grade > 0 ?
            (swing ? smooth((phase - 0.33f) / 0.57f) : smooth(1 - phase / 0.52f)) :
            (swing ? smooth(1 - phase / 0.62f) : smooth((phase - 0.47f) / 0.52f));
        float rise = 0.145f * fabsf(grade) * envelope;
        float toward = side ? s->body_roll : -s->body_roll;
        float span = swing ? phase : phase - 1;
        rise += 0.11f * clampf(toward - 0.023f, 0, 0.12f) * fade *
                smooth((span + 0.03f) / 0.23f) * smooth((0.91f - span) / 0.26f);
        if (swing) {
            rise += s->clearance * fade * smooth((phase - 0.10f) / 0.30f) *
                    smooth((0.935f - phase) / 0.20f);
        }
        float a[3] = {0, 0, -0.55f * grade};
        if (rise > 0.000001f) {
            raise_ankle(ref->q[j] + body[0].pitch, ref->q[j + 1], rise, a);
        }
        for (int m = 0; m < 3; ++m) {
            out->q[j + m] += a[m];
            out->dq[j + m] += 0.5f * HW_HZ * (a[m] - s->leg_offset[side][m]);
            s->leg_offset[side][m] = a[m];
        }
        float hip = 0.43f * p + 0.018f * wp + 0.018f * s->pitch_rate;
        float sole = 0.79f * p + 0.090f * s->pitch_rate + 0.022f * wp;
        out->q[j] += 0.82f * w * clampf(hip, -0.135f, 0.135f) + shift - 0.21f * fmaxf(grade, 0);
        out->q[j + 2] += 0.82f * w * clampf(sole, -0.15f, 0.15f) - shift;
    }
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
    /* During flight respond to sustained lean, ignoring brief impact rates. */
    s->body_roll += 0.052f * (roll - s->body_roll);
    float excursion = outside_band(s->body_roll, 0.037f);
    /* Widen the recovery step progressively as sustained lean grows. */
    float gain = 1.55f + (2.0f - 1.55f) * smooth((fabsf(s->body_roll) - 0.062f) / 0.036f);
    float target = clampf(-gain * excursion, -0.16f, 0.16f);
    s->lateral_step += 0.16f * (target - s->lateral_step);
    for (int side = 0; side < 2; ++side) {
        float load = side ? 1.0f - ref->left_load : ref->left_load;
        float placement = s->lateral_step;
        /* The feet pass close together. Limit inward travel on either side. */
        placement = side ? fminf(placement, 0.018f) : fmaxf(placement, -0.018f);
        s->held_roll[side] = load < 0.25f ? placement : 0.95f * s->held_roll[side];
        float shift = fade * s->held_roll[side];
        out->q[6 * side] += 0.70710678f * shift;
        out->q[6 * side + 1] += 0.70710678f * shift;
        out->q[6 * side + 5] -= shift;
    }
}

/* Leave room for servo tracking error inside the mechanical ankle limits. */
static void protect_ankles(struct hw_output *output)
{
    for (int j = 4; j < 12; j += 6) {
        float angle = clampf(output->q[j], -0.765f, 0.765f);
        if (angle != output->q[j] && angle * output->dq[j] > 0) {
            output->dq[j] = 0;
        }
        output->q[j] = angle;
    }
}

/* Keep both forearms loaded until the IMU and the encoders agree on the braced pose. */
static uint32_t roll_sample(struct hw_navigation *n, const struct hw_input *in, uint32_t tick)
{
    const uint32_t push = HW_STAND + HW_PUSH;
    if (tick < push - 40) {
        return tick;
    }
    if (!n->push_at) {
        const float *q = in->quat;
        float nose = 2.0f * (q[0]*q[2] - q[1]*q[3]);
        float up = 1.0f - 2.0f * (q[1]*q[1] + q[2]*q[2]);
        int stable = nose > 0.73f && up < -0.18f && up > -0.68f &&
                     fabsf(in->gyro[0]) < 0.45f && fabsf(in->gyro[1]) < 0.70f &&
                     in->q[12] < -0.94f && in->q[17] > 0.94f &&
                     in->q[2] < -1.44f && in->q[8] < -1.44f;
        if (!stable) {
            n->braced_since = 0;
        } else if (!n->braced_since) {
            n->braced_since = tick;
        }
        if (tick < push) {
            return tick;
        }
        if (!n->braced_since || tick - n->braced_since < 12) {
            n->report.reason = HW_BRACED;
            return push;
        }
        n->push_at = tick;
        n->report.reason = HW_RISE;
    }
    return push + (tick - n->push_at);
}

void hw_follow(struct hw_state *state, const struct hw_reference *plan,
               const struct hw_input *input, struct hw_output *output, uint32_t tick)
{
    const float dt = 1.0f / HW_HZ;
    state->tick = tick;
    struct hw_schedule timing = hw_schedule(state->mode);
    uint32_t idx = state->tick < timing.frames ? state->tick : timing.frames - 1;
    if (state->mode == HW_ROLL) {
        idx = roll_sample(&state->nav, input, idx);
        state->tick = idx;
        state->nav.report.sample = idx;
    }
    if (state->mode == HW_STEP && idx >= HW_STAND) {
        struct hw_motion_log *r = &state->nav.report;
        if (r->obstacle_mm < 20 || r->obstacle_mm > 62) {
            r->reason = HW_HOLD;
            idx = 0;
        } else {
            r->reason = HW_OBSTACLE;
        }
    }
    const struct hw_reference *target = &plan[idx];

    memcpy(output->q, target->q, sizeof(output->q));
    memcpy(output->dq, target->dq, sizeof(output->dq));
    memcpy(output->feedforward, target->feedforward, sizeof(output->feedforward));
    if (state->mode == HW_STEP) {
        hw_survey(state, input, output);
        return;
    }
    if (state->mode == HW_JUMP || state->mode == HW_ROLL) {
        return;
    }

    /* Extract torso Euler attitude from onboard IMU quaternion. */
    float w = input->quat[0];
    float x = input->quat[1];
    float y = input->quat[2];
    float z = input->quat[3];
    float roll = (float)atan2(2.0f * (w * x + y * z), 1.0f - 2.0f * (x * x + y * y));
    float pitch = (float)asin(clampf(2.0f * (w * y - z * x), -1.0f, 1.0f));
    float yaw = (float)atan2(2.0f * (w * z + x * y), 1.0f - 2.0f * (y * y + z * z));
    if (!running(state->mode)) {
        walking_feedback(state, plan, input, output, timing, idx, roll, pitch, yaw);
        protect_ankles(output);
        return;
    }

    /* Establish a local heading independently of the course azimuth. */
    if (idx < HW_STAND - HW_HZ / 2) {
        state->heading = yaw;
    }
    if (idx < HW_HZ / 4) {
        return;
    }
    float e_roll = target->roll - roll;
    float e_pitch = target->pitch - pitch;
    float e_yaw = wrap_heading(state->heading + target->yaw - yaw);
    if (idx >= HW_STAND && idx < timing.end) {
        visual_feedback(state, input, e_yaw);
        e_yaw += state->steer * smooth((idx - HW_STAND) / 120.0f) *
                 smooth((timing.end - idx) / 160.0f);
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
        running_feedback(state, target, input, output, timing, pitch);
        lateral_recovery(state, target, output, timing, roll);
    }
    protect_ankles(output);
}

void hw_control(struct hw_state *state, const struct hw_reference *plan,
                const struct hw_input *input, struct hw_output *output)
{
    uint32_t tick = input->elapsed_us / (1000000 / HW_HZ);
    if (state->nav.enabled == 2) {
        hw_circuit(state,plan,input,output,tick);
    } else if (state->nav.enabled) {
        hw_navigate(state, plan, input, output, tick);
    } else {
        hw_follow(state, plan, input, output, tick);
    }
}
