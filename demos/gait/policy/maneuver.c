/* SPDX-License-Identifier: Apache-2.0 */
#include "engine.h"
static void observe_bar(struct session *r, const struct hw_input *in)
{
    struct hw_navigation *n = &r->s.nav;
    if (!in->range_us || n->scan_us == in->range_us)
        return;
    n->scan_us = in->range_us;
    const float *q = in->quat;
    double z = 1.f - 2.f * (q[1] * q[1] + q[2] * q[2]);
    double p = 2.f * (q[0] * q[2] - q[1] * q[3]);
    const uint16_t *d = in->range_mm;
    float hit = .105 * z + .18 * p + .001 * d[1] * (.156434 * z - .987688 * p);
    float a = d[0] * (.997564 * z - .069756 * p);
    float b = d[1] * (.987688 * z + .156434 * p);
    float c = d[2] * (.927184 * z + .374607 * p);
    int rise = (int)roundf(.5f * (a + c) - b);
    int height = rise;
    for (int i = 0; i < 2; i++)
        if (height > n->height[i])
            height = n->height[i];
    n->height[0] = n->height[1];
    n->height[1] = rise;
    if (height > n->report.obstacle_mm && d[1] > 0) {
        n->report.obstacle_mm = height;
        r->x_obstacle = hit;
    }
    if (hit > .236f || r->scan > .113f)
        r->scan_back = 1;
}
void hw_probe(struct session *r, const struct hw_input *in, struct hw_output *out)
{
    struct hw_state *s = &r->s;
    struct engine *e = &r->engine;
    struct hw_motion_log *m = &s->nav.report;
    m->active = HW_STEP;
    m->stage = HW_ACTION;
    m->sample = s->tick;
    if (s->tick > HW_HZ / 4) {
        if (!r->accepted) {
            observe_bar(r, in);
            if (r->scan_back && m->obstacle_mm >= 18 && m->obstacle_mm <= 62) {
                struct goal *g = &e->goal;
                double reach = clip((double)r->x_obstacle + .074 + .055, .31, .355);
                e->course.distance = reach;
                e->course.clearance = .001 * m->obstacle_mm + g->step_margin;
                g->duration = g->step_span;
                e->course.foot[0].span = HW_HZ * g->duration;
                g->walking_speed = reach / g->duration;
                g->duty = g->step_transfer;
                g->correct_dx = 0;
                g->correct_v = 0;
                g->toe = 0;
                g->heel = 0;
                g->arms = .09;
                g->sway = -.034;
                g->turn = 0;
                e->course.launch = s->tick + HW_HZ * 1.60;
                e->course.foot[0].start = e->course.launch;
                r->accepted = 1;
                m->reason = HW_OBSTACLE;
            } else if ((int)s->tick >= e->ready - CHUNK * PERIOD) {
                r->accepted = -1;
                m->reason = HW_HOLD;
                e->course.launch = INFINITY;
                e->ready=INT32_MAX;
            }
        }
        float goal = r->scan_back || r->accepted ? 0 : .12;
        float increment = clip((goal - r->scan) * .062f, -.001, .001);
        r->scan += increment;
        out->q[2] += r->scan;
        out->q[8] += r->scan;
        out->dq[2] += increment * HW_HZ;
        out->dq[8] += increment * HW_HZ;
    }
}
