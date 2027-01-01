/* SPDX-License-Identifier: Apache-2.0 */
#include "engine.h"
enum { WARM = 305 };
static double delta_t = PERIOD / (double)HW_HZ;
static void correct(struct forecast *w, double rate)
{
    double c = .438 / (9.81 * delta_t * delta_t);
    int last = POINTS - 1;
    for (int i = 0; i <= last; i++) {
        double k = 1 + ((i == 0 || i == last) ? 1 : 2) * c;
        vec r = w->b[i].error;
        if (i) {
            k -= c * w->diag[i - 1];
            r = add(r, mul(w->delta[i - 1], c));
        }
        w->diag[i] = c / k;
        w->delta[i] = mul(r, 1. / k);
    }
    for (int i = last; i >= 0; i--) {
        if (i != last)
            w->delta[i] = add(w->delta[i], mul(w->delta[i + 1], w->diag[i]));
        struct aim *g = &w->b[i].goal;
        g->position = add(g->position, mul(w->delta[i], rate));
    }
}
static void height(struct forecast *w, double reach)
{
    for (int i = 0; i < POINTS; i++) {
        struct body *b = w->b + i;
        double bound = b->goal.position.z - (b->reach - reach) * 1.04;
        w->diag[i] = fmin(w->height[i], bound);
        b->goal.position.z = w->diag[i];
    }
    int n = 2 * square(.027 / delta_t) + .5;
    for (int p = 0; p < n; p++) {
        double prev = w->b[0].goal.position.z;
        for (int i = 1; i < POINTS - 1; i++) {
            double z = w->b[i].goal.position.z;
            w->b[i].goal.position.z =
                fmin(.50 * z + .25 * (prev + w->b[i + 1].goal.position.z), w->diag[i]);
            prev = z;
        }
    }
}
static void unpack(const struct body *b, struct hw_reference *r)
{
    r->yaw = b->goal.tilt.z;
    r->pitch = b->goal.tilt.y;
    r->roll = b->goal.tilt.x;
    r->left_load = b->goal.load;
    for (int i = 0; i < HW_AXES; i++) {
        r->q[i] = round(b->q[i] * 1e6) * 1e-6;
        r->dq[i] = round(b->dq[i] * 1e5) * 1e-5;
        r->feedforward[i] = round(b->tau[i] * 1e4) * 1e-4;
    }
}
void engine_restart(struct engine *e, const struct goal *g, int tick, int run)
{
    e->goal = *g;
    e->slot = 0;
    e->ready = tick + WARM;
    e->valid = 0;
    struct course *c = &e->course;
    c->stop = -1;
    c->count = 1;
    c->distance = g->distance;
    c->finish = INFINITY;
    c->clearance = 0;
    c->lean = 0;
    c->launch = tick + HW_LEAD;
    c->foot[0] = (struct stride){c->launch, HW_HZ * (run ? g->run_period : g->duration), 0, run};
    __atomic_store_n(&e->work.stage, PLAN_IDLE, __ATOMIC_RELEASE);
}
void engine_start(struct engine *e, const struct goal *g, int tick, int run)
{
    engine_restart(e, g, tick, run);
    struct body *b = e->work.b;
    struct bones *p = e->work.bones;
    *b = (struct body){0};
    targets(e, b, tick);
    place(b);
    pose_all(b, p);
    dynamics(b, b, b, p, p, p, delta_t);
    b->goal.position = add(b->goal.position, b->error);
    place(b);
    pose_all(b, p);
    dynamics(b, b, b, p, p, p, delta_t);
    unpack(b, &e->home);
}

static void filter(struct block *block, int tick, struct hw_reference *r)
{
    int i = (tick - block->start) / PERIOD;
    if (i < 0)
        i = 0;
    if (i >= CHUNK + BLEND)
        i = CHUNK + BLEND;
    const struct hw_reference *a = block->refs + i, *b = a + 1;
    float u = (tick - block->start - i * PERIOD) / (float)PERIOD;
    u = u < 0 ? 0 : u > 1 ? 1 : u;
    const float h = PERIOD / (float)HW_HZ;
    float v = u * (1 - u), w = 1 - u;
    for (int j = 0; j < HW_AXES; j++) {
        float d = b->q[j] - a->q[j];
        float g = h * a->dq[j] - d, l = d - h * b->dq[j];
        float f = g * w + l * u;
        r->q[j] = a->q[j] + u * d + v * f;
        r->dq[j] = (d + (w - u) * f + v * (l - g)) / h;
        r->feedforward[j] = a->feedforward[j] + u * (b->feedforward[j] - a->feedforward[j]);
    }
    r->left_load = w * a->left_load + u * b->left_load;
    r->pitch = w * a->pitch + u * b->pitch;
    r->roll = w * a->roll + u * b->roll;
    r->yaw = w * a->yaw + u * b->yaw;
}
int planner_status(const struct engine *e)
{
    return __atomic_load_n(&e->work.stage, __ATOMIC_ACQUIRE);
}
void engine_plan(struct engine *e, int tick, int run, double grade)
{
    if (planner_status(e) || tick + CHUNK * PERIOD < e->ready)
        return;
    e->work.start = e->ready;
    e->course.lean = grade * (grade > 0 ? e->goal.upslope : e->goal.downslope);
    predict(e, e->ready + (GUARD + CHUNK) * PERIOD + 1, run);
    __atomic_store_n(&e->work.stage, PLAN_QUEUED, __ATOMIC_RELEASE);
}
void engine_target(struct engine *e, int tick, struct hw_reference *out)
{
    if (tick >= e->ready && planner_status(e) == PLAN_READY) {
        e->slot = (e->slot + 1) % 3;
        e->valid++;
        e->ready += CHUNK * PERIOD;
        __atomic_store_n(&e->work.stage, PLAN_IDLE, __ATOMIC_RELEASE);
    }
    if (!e->valid) {
        *out = e->home;
        return;
    }
    struct block *current = e->blocks + e->slot;
    filter(current, tick, out);
    int dd = tick - current->start;
    if (dd >= BLEND * PERIOD)
        return;
    struct hw_reference other = e->home;
    if (e->valid > 1)
        filter(e->blocks + (e->slot + 2) % 3, tick, &other);
    float w = quintic((double)dd / (BLEND * PERIOD)), v = 1 - w;
    for (int j = 0; j < HW_AXES; j++) {
        out->q[j] = v * other.q[j] + w * out->q[j];
        out->dq[j] = v * other.dq[j] + w * out->dq[j];
        out->feedforward[j] = v * other.feedforward[j] + w * out->feedforward[j];
    }
    out->left_load = v * other.left_load + w * out->left_load;
    out->roll = v * other.roll + w * out->roll;
    out->pitch = v * other.pitch + w * out->pitch;
    out->yaw = v * other.yaw + w * out->yaw;
}
void engine_advance(struct engine *e, void (*checkpoint)(void))
{
    struct forecast *w = &e->work;
    if (planner_status(e) != PLAN_QUEUED)
        return;
    __atomic_store_n(&e->work.stage, PLAN_BUSY, __ATOMIC_RELEASE);
    struct body *b = w->b;
    struct bones *p = w->bones;
    for (int i = 0; i < POINTS; i++) {
        if (checkpoint)
            checkpoint();
        targets(e, b + i, w->start + (i - GUARD) * PERIOD);
        struct aim *a = &b[i].goal;
        w->height[i] = a->position.z;
        b[i].error = mix(a->pressure[1], a->pressure[0], a->load);
        b[i].error.x -= .01;
        b[i].error.z = 0;
        if (e->course.clearance > 0)
            b[i].error.x = 0;
    }
    if (checkpoint)
        checkpoint();
    correct(w, 1.);
    for (int i = 0; i < POINTS; i++) {
        w->height[i] += b[i].goal.position.x * e->course.lean;
        b[i].goal.position.z = w->height[i];
    }
    for (int pass = 0; pass <= 4; pass++) {
        if (pass < 4) {
            for (int i = 0; i < POINTS; i++) {
                if (checkpoint)
                    checkpoint();
                place(b + i);
            }
            if (checkpoint)
                checkpoint();
            height(w, e->goal.reach);
        }
        for (int i = 0; i < POINTS; i++) {
            if (checkpoint)
                checkpoint();
            place(b + i);
            pose_all(b + i, p + i);
        }
        for (int i = 1; i < POINTS - 1; i++) {
            if (checkpoint)
                checkpoint();
            dynamics(b + i, b + i - 1, b + i + 1, p + i, p + i - 1, p + i + 1, delta_t);
            if (e->course.clearance > 0)
                b[i].error.x = 0;
        }
        b[0].error = b[1].error;
        b[POINTS - 1].error = b[POINTS - 2].error;
        if (checkpoint)
            checkpoint();
        if (pass < 4)
            correct(w, e->goal.gain);
    }
    struct block *block = e->blocks + (e->slot + 1) % 3;
    block->start = w->start;
    for (int i = 0; i < CHUNK + BLEND + 2; i++)
        unpack(b + GUARD + i, block->refs + i);
    __atomic_store_n(&e->work.stage, PLAN_READY, __ATOMIC_RELEASE);
}
