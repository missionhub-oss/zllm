/* SPDX-License-Identifier: Apache-2.0 */
#include "engine.h"

void hw_select_speed(struct session *r, uint32_t now)
{
    struct hw_state *s = &r->s;
    struct hw_navigation *n = &s->nav;
    struct hw_motion_log *log = &n->report;
    const struct hw_view *v = &s->view;
    float grade = .5f * (s->near_grade + s->far_grade);
    log->grade_mrad = (int32_t)roundf(1000.f * grade);
    if (!v->sequence || now - v->captured_us > HW_VIEW_TIMEOUT_US) {
        log->reason = HW_STALE;
        log->request = 0;
        n->good = 0;
    } else if (n->image != v->sequence) {
        n->image = v->sequence;
        if (log->width_mm > 0) {
            n->width = n->width ? n->width + .16f * (log->width_mm - n->width) : log->width_mm;
            log->filtered_mm = (int32_t)roundf(n->width);
            n->open_us = now;
        }
        if (fabsf(grade) > .05f) {
            if (!n->bad)
                n->bad = now;
        } else
            n->bad = 0;
        if (n->bad && now - n->bad > 140000) {
            log->reason = HW_INCLINE;
            n->caution_until = now + 1300000;
        } else if (s->clearance > .004f && v->hazard == HW_RIDGE && v->range_mm < 560) {
            log->reason = HW_OBSTACLE;
            n->caution_until = now + 790000;
        }
        n->widest = r->run ? fmaxf(n->width, n->widest - .2f) : n->width;
        float brake = r->run ? fmaxf(1750.f, fminf(1990.f, .91f * n->widest)) : 1750.f;
        if (now < n->caution_until || now - n->open_us > 1100000 || n->width < brake) {
            log->request = 0;
            n->good = 0;
            if (now >= n->caution_until)
                log->reason = now - n->open_us > 1100000 ? HW_STALE : HW_NARROW;
        } else if (n->width > 1920) {
            if (!n->good)
                n->good = now;
            if (now - n->good > 470000 && now - n->open_us < 260000) {
                log->request = 1;
                log->reason = HW_OPEN;
            }
        } else
            n->good = 0;
    }
    if (r->run != log->request &&
        (now - n->since > 3000000 || (!log->request && log->reason == HW_INCLINE))) {
        r->run = log->request;
        n->since = now;
    }
}
void hw_look(struct session *r, const struct hw_input *in, float home)
{
    struct hw_state *s = &r->s;
    const struct hw_view *v = &s->view;
    const struct hw_motion_log *m = &s->nav.report;
    float target = 0, rise = 0;
    if (v->sequence && in->elapsed_us - v->captured_us <= HW_VIEW_TIMEOUT_US) {
        if (s->nav.enabled && (m->width_mm || m->bearing_mrad)) {
            float aim = m->bearing_mrad * .001f - home;
            if (!m->width_mm && fabsf(home) > .22f && aim * home < 0)
                aim = 1.2f * home;
            target = clip(aim, -.23, .23);
        } else if (v->pairs >= 5) {
            float aim = v->direction_mrad * .001f - home + v->center_mm * .0005f;
            target = clip(aim, -.16, .16);
        }
        if (v->captured_us != s->previous_frame_us) {
            uint32_t gap = v->captured_us - s->previous_frame_us;
            if (gap <= HW_VIEW_TIMEOUT_US && v->hazard == HW_RIDGE && v->range_mm < 620 &&
                s->ridge_mm > 0 && v->range_mm <= s->ridge_mm + 25 &&
                v->range_mm >= s->ridge_mm - 130) {
                s->clearance_until = in->elapsed_us + 1100000;
            }
            s->ridge_mm = v->hazard == HW_RIDGE ? v->range_mm : 0;
            s->previous_frame_us = v->captured_us;
        }
        if (in->elapsed_us < s->clearance_until)
            rise = .006f;
        else if (v->surface == HW_ROUGH)
            rise = .002f;
    }
    s->steer += (float)clip(.014f * (target - s->steer), -.0007, .0007);
    s->clearance += (float)clip(.075f * (rise - s->clearance), -.00017, .00017);
}
void hw_proprioception(struct session *r, const struct hw_input *in, float pitch, float yaw)
{
    struct odometry *o = &r->odometry;
    float span = 0, weight = 0;
    for (int j = 0; j < 8; j++) {
        float force = .25f * fmaxf(in->pressure[j] - 32, 0);
        o->load[j] += .52f * (force - o->load[j]);
    }
    for (int side = 0; side < 2; side++) {
        float heel = o->load[2 * side], toe = o->load[2 * side + 1];
        float f = heel + toe;
        int j = side * 6 + 2;
        double h = pitch + in->q[j], k = h + (double)in->q[j + 1], a = k + (double)in->q[j + 2];
        float leg = .15 * sin(h) + .16 * sin(k) + .10 * sin(a);
        float foot = cos(a);
        float lever = (.146f * toe - .074f * heel) / fmaxf(f, 1);
        float dx = leg - o->x[side] - lever * (foot - o->cs[side]);
        if (f > 15 && o->support[side] && fabsf(dx) < .011f) {
            span += f * dx;
            weight += f;
        }
        o->x[side] = leg;
        o->cs[side] = foot;
        o->support[side] = f > 15;
    }
    if (r->s.tick - r->epoch < HW_STAND)
        return;
    float next = weight > 0 ? span / weight * HW_HZ : o->speed;
    o->speed += .047f * (next - o->speed);
    o->x_m += (float)((double)next * cos(yaw) / HW_HZ);
}
