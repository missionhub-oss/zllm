/* SPDX-License-Identifier: Apache-2.0 */
#include <math.h>
#include <string.h>
#include "walk.h"

enum { SETTLE = 42, EXCHANGE = 82, READY = HW_STAND - 36 };

void hw_set_corridor(struct hw_state *s, int32_t width_mm, int32_t bearing_mrad)
{
    s->nav.report.width_mm = width_mm;
    s->nav.report.bearing_mrad = bearing_mrad;
}

void hw_motion_report(const struct hw_state *s, struct hw_motion_log *report)
{
    *report = s->nav.report;
    if (!s->nav.enabled) {
        report->active = s->mode;
        report->stage = HW_ACTION;
        report->sample = s->tick;
    }
}

/* Sweep the second beam across the blind area under the head camera. */
void hw_survey(struct hw_state *s, const struct hw_input *in, struct hw_output *out)
{
    enum { BEGIN = 91, REVERSE = 238, END = 408 };
    struct hw_navigation *n = &s->nav;
    if (s->tick >= BEGIN && s->tick < END) {
        float duration = s->tick < REVERSE ? REVERSE - BEGIN : REVERSE - END;
        float phase = (s->tick - (s->tick < REVERSE ? (float)BEGIN : (float)END)) / duration;
        float angle = 0.09f * phase * phase * (3.0f - 2.0f * phase);
        float rate = 0.54f * HW_HZ * phase * (1.0f - phase) / duration;
        for (int j = 2; j < 12; j += 6) {
            out->q[j] += angle;
            out->dq[j] += rate;
        }
    }
    if (s->tick < BEGIN || s->tick >= HW_STAND || in->range_us == n->scan_us) {
        return;
    }
    if (in->range_us - n->scan_us > 30000) {
        n->height[0] = n->height[1] = 0;
    }
    n->scan_us = in->range_us;
    const float *q = in->quat;
    float vertical = 1.0f - 2.0f * (q[1] * q[1] + q[2] * q[2]);
    float forward = 2.0f * (q[0] * q[2] - q[1] * q[3]);
    const uint16_t *d = in->range_mm;
    int rise = 0;
    if (d[0] && d[1] && d[2] && in->elapsed_us - in->range_us < 30000) {
        float near = d[0] * (0.997564f * vertical - 0.069756f * forward);
        float middle = d[1] * (0.987688f * vertical + 0.156434f * forward);
        float far = d[2] * (0.927184f * vertical + 0.374607f * forward);
        rise = (int)roundf(0.5f * (near + far) - middle);
    }
    /* Reject isolated readings and keep the highest sustained obstacle. */
    int supported = rise < n->height[0] ? rise : n->height[0];
    supported = supported < n->height[1] ? supported : n->height[1];
    if (supported > n->report.obstacle_mm) {
        n->report.obstacle_mm = supported;
    }
    n->height[0] = n->height[1];
    n->height[1] = rise;
}

static void decide(struct hw_state *s, uint32_t now)
{
    struct hw_navigation *n = &s->nav;
    struct hw_motion_log *r = &n->report;
    const struct hw_view *v = &s->view;
    float grade = 0.5f * (s->near_grade + s->far_grade);
    r->grade_mrad = (int32_t)roundf(grade * 1000);
    if (!v->sequence || now - v->captured_us > 300000) {
        r->reason = HW_STALE;
        r->request = 0;
        n->good = 0;
        return;
    }
    if (n->image == v->sequence) {
        return;
    }
    n->image = v->sequence;
    if (r->width_mm > 0) {
        n->width = n->width ? n->width + 0.16f * (r->width_mm - n->width) : r->width_mm;
        r->filtered_mm = (int32_t)roundf(n->width);
        n->open_us = now;
    }
    if (fabsf(grade) > 0.055f) {
        if (!n->bad) {
            n->bad = now;
        }
    } else {
        n->bad = 0;
    }
    if (n->bad && now - n->bad > 240000) {
        r->reason = HW_INCLINE;
        n->caution_until = now + 1250000;
    } else if (s->clearance > 0.004f && v->hazard == HW_RIDGE && v->range_mm < 500) {
        r->reason = HW_OBSTACLE;
        n->caution_until = now + 800000;
    }
    /* A narrowing corridor needs enough braking distance for a complete stride. */
    n->widest = r->active ? fmaxf(n->width, n->widest - 0.16f) : n->width;
    float threshold = r->active ? fmaxf(1750, fminf(1990, 0.91f * n->widest)) : 1750;
    if (r->active && n->width < threshold && n->width >= 1750 && now >= n->caution_until) {
        r->reason = HW_NARROW;
        n->caution_until = now + 750000;
    }
    if (now < n->caution_until || now - n->open_us > 2300000 || n->width < threshold) {
        n->good = 0;
        r->request = 0;
        if (now >= n->caution_until) {
            r->reason = now - n->open_us > 2300000 ? HW_STALE : HW_NARROW;
        }
    } else if (n->width > 1920) {
        if (!n->good) {
            n->good = now;
        }
        if (now - n->good > 650000 && now - n->open_us < 350000) {
            r->reason = HW_OPEN;
            r->request = 1;
        }
    } else {
        n->good = 0;
    }
}

static const struct hw_reference *motion(const struct hw_reference *base, int run)
{
    return run ? base + HW_LONG_WALK : base;
}

/* Transfer the load with both soles down before starting the next sequence. */
static void change_support(const struct hw_reference *a, const struct hw_reference *b,
                           struct hw_output *out, uint32_t age)
{
    float t = (float)age / EXCHANGE;
    float w = t * t * (3.0f - 2.0f * t);
    float dw = 6.0f * t * (1.0f - t) * HW_HZ / EXCHANGE;
    for (int j = 0; j < HW_AXES; ++j) {
        float d = b->q[j] - a->q[j];
        out->q[j] += d * w;
        out->dq[j] += d * dw;
        out->feedforward[j] += w * (b->feedforward[j] - a->feedforward[j]);
    }
}

void hw_navigate(struct hw_state *s, const struct hw_reference *plan, const struct hw_input *in,
                 struct hw_output *out, uint32_t tick)
{
    struct hw_navigation *n = &s->nav;
    struct hw_motion_log *r = &n->report;
    struct hw_schedule time = hw_schedule(s->mode);
    const struct hw_reference *path = motion(plan, r->active);
    uint32_t delta = tick - n->last_tick;
    n->last_tick = tick;
    n->local += delta;
    decide(s, in->elapsed_us);
    if (r->stage == HW_CRUISE) {
        /* Only join matching left support phases. Preserve the last complete stride. */
        uint32_t period = 2 * time.ticks;
        uint32_t foot = n->local >= HW_LEAD ? (n->local - HW_LEAD) % period : period;
        if (n->local > HW_LEAD + 3u * time.ticks && foot < delta) {
            int finish = tick + 7 * HW_HZ >= HW_AUTO_FRAMES;
            if (finish || (r->active != r->request && tick - n->since >= 4 * HW_HZ)) {
                r->stage = finish ? HW_FINISH : HW_BRAKE;
                n->local = HW_LEAD + (time.steps - 2) * time.ticks + foot;
            } else if (n->local >= HW_LEAD + (uint32_t)(time.steps - 6) * time.ticks) {
                n->local = HW_LEAD + 8 * time.ticks + foot;
            }
        }
    }
    if (r->stage == HW_BRAKE && n->local >= time.end + SETTLE) {
        r->stage = HW_TRANSFER_LOAD;
        n->change_tick = tick;
    }
    if (r->stage == HW_TRANSFER_LOAD && tick - n->change_tick >= EXCHANGE) {
        r->active = !r->active;
        r->stage = HW_CRUISE;
        r->switches++;
        n->since = tick;
        n->local = READY;
        /* Restart phase filters without resetting the inertial origin or camera clock. */
        float heading = s->heading;
        struct hw_view view = s->view;
        memset(s, 0, offsetof(struct hw_state, nav));
        s->heading = heading;
        s->view = view;
        s->mode = r->active ? HW_TRACK_RUN : HW_TRACK_WALK;
        path = motion(plan, r->active);
        time = hw_schedule(s->mode);
    }
    r->sample = n->local < time.frames ? n->local : time.frames - 1;
    hw_follow(s, path, in, out, r->sample);
    if (r->stage == HW_TRANSFER_LOAD) {
        change_support(path + r->sample, motion(plan, !r->active) + READY, out,
                       tick - n->change_tick);
    }
}

void hw_circuit(struct hw_state *s, const struct hw_reference *plan, const struct hw_input *in,
                struct hw_output *out, uint32_t tick)
{
    const uint32_t walking = HW_STEP_FRAMES;
    const uint32_t jumping = walking + HW_AUTO_FRAMES;
    const uint32_t rolling = jumping + HW_JUMP_FRAMES;
    struct hw_motion_log *r = &s->nav.report;
    if (tick < walking || (r->active == HW_STEP && r->reason == HW_HOLD)) {
        s->mode = HW_STEP;
        r->active = HW_STEP;
        r->stage = HW_ACTION;
        r->sample = tick < walking ? tick : walking - 1;
        hw_follow(s, plan, in, out, r->sample);
    } else if (tick < jumping) {
        if (r->stage == HW_ACTION) {
            r->active = 0;
            r->stage = HW_CRUISE;
            s->mode = HW_TRACK_WALK;
        }
        hw_navigate(s, plan + walking, in, out, tick - walking);
    } else {
        uint32_t first = tick < rolling ? jumping : rolling;
        s->mode = tick < rolling ? HW_JUMP : HW_ROLL;
        r->active = s->mode;
        r->stage = HW_ACTION;
        r->sample = tick - first;
        hw_follow(s, plan + first, in, out, r->sample);
    }
}
