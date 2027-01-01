/* SPDX-License-Identifier: Apache-2.0 */
#include "engine.h"
enum flight { READY, GATHER, EXTEND, FLOAT, CATCH, STAND, DONE };
static double bend(double compression)
{
    double length = clip(.31 - compression, .135, .3095);
    return acos(clip((length * length - .15 * .15 - .16 * .16) / (.3 * .16), -.999, .999));
}
static void limbs(struct hw_output *t, double hip, double knee, double ankle, double arm,
                  double elbow, double spread, double twist)
{
    for (int side = 0; side < 2; side++) {
        double sign = side ? -1. : 1.;
        int j = 6 * side + 2, k = 12 + 5 * side;
        t->q[j] = hip;
        t->q[j + 1] = knee;
        t->q[j + 2] = ankle;
        t->q[k] = -arm * sign;
        t->q[k + 1] = spread * sign;
        t->q[k + 2] = twist * sign;
        t->q[k + 3] = elbow * sign;
    }
}
static void set_target(struct session *r, int phase, double rate)
{
    struct dynamics *a = &r->action;
    a->phase = phase;
    a->start = r->s.tick;
    a->steady = 0;
    a->origin = a->prev;
    double distance = 0;
    for (int i = 0; i < HW_AXES; i++)
        distance = fmax(distance, fabs(a->origin.q[i] - a->target.q[i]));
    a->duration = fmax(.032, 1.5 * distance / rate);
}
static void shape(struct session *r, struct hw_output *out)
{
    struct dynamics *a = &r->action;
    double u = clip((r->s.tick - a->start) / (a->duration * HW_HZ), 0, 1);
    double pos = smooth(u), speed = 6 * u * (1. - u) / a->duration;
    *out = a->target;
    for (int j = 0; j < HW_AXES; j++) {
        double delta = a->target.q[j] - a->origin.q[j];
        out->q[j] = (double)a->origin.q[j] + delta * pos;
        out->dq[j] = delta * speed;
    }
    a->prev = *out;
}
static int stable(struct dynamics *a, int ok, int n)
{
    a->steady = ok ? a->steady + 1 : 0;
    return a->steady >= n;
}
static void sense_load(struct session *r, const struct hw_input *in)
{
    struct dynamics *a = &r->action;
    const float *q = in->quat;
    double up = 1. - 2. * (double)(q[1] * q[1] + q[2] * q[2]);
    double nose = 2.f * (q[0] * q[2] - q[1] * q[3]);
    double angle = atan2(nose, up);
    double change = angle - a->pitch;
    if (change > 3.14159265)
        change -= 6.28318531;
    if (change < -3.14159265)
        change += 6.28318531;
    a->pitch = angle;
    a->turn -= change;
    a->omega += .42 * ((double)in->gyro[1] - a->omega);
    a->knee = (in->q[3] + in->q[9]) * .5f;
    a->knee_rate = (in->dq[3] + in->dq[9]) * .5f;
    hw_proprioception(r, in, a->pitch, 0.);
    float *pad = r->odometry.load;
    a->normal = pad[0] + pad[1] + pad[2] + pad[3];
    a->hands = pad[4] + pad[5] + pad[6] + pad[7];
    a->hip = -.5f * (in->q[2] + in->q[8]);
    a->arm = .5f * (in->q[17] - in->q[12]);
    a->yaw = .5f * (in->q[14] - in->q[19]);
    if (a->phase == READY)
        a->weight += .04 * (a->normal - a->weight);
    if (a->phase) {
        a->thrust = fmax(a->thrust, a->normal);
    }
}
static int ready(struct session *r)
{
    struct dynamics *a = &r->action;
    return stable(a,
                  a->weight > 95 && fabs(a->omega) < .16 && fabs(a->pitch) < .12 &&
                      fabs(a->normal - a->weight) < .18 * a->weight && a->knee < .25,
                  20) &&
           r->s.tick - r->epoch >= HW_STAND;
}
static void jump(struct session *r, struct hw_output *out)
{
    struct dynamics *a = &r->action;
    const struct goal *g = &r->engine.goal;
    const struct hw_reference *home = &r->engine.home;
    double height = g->jump;
    double takeoff = sqrt(2 * 9.81 * height);
    double lower = bend(g->compression * height);
    double reach = g->arm_reach * takeoff;
    double fraction = clip((a->normal / fmax(a->weight, 85.) - .12) / .74, 0., 1.);
    switch (a->phase) {
    case READY:
        memcpy(&a->prev, home, sizeof(a->prev));
        a->target = a->prev;
        if (ready(r)) {
            double knee = lower;
            double ankle = clip(-g->bend_ratio * knee, -.74, 0);
            double lean = g->lean_back * takeoff;
            limbs(&a->target, -lean - ankle - knee, knee, ankle, -.04 * reach, .48 * reach,
                  home->q[13], 0);
            set_target(r, GATHER, g->gather);
        } else {
            *out = a->prev;
            return;
        }
        break;
    case GATHER:
        if (stable(a, a->knee > lower - .154 && fabs(a->knee_rate) < 1.16 && fraction > .64, 8)) {
            a->thrust = 0;
            double knee = g->extension;
            double toe = atan2(height * .65, g->toe_lever);
            limbs(&a->target, -g->drive_hip, knee, toe, reach, .30 * reach, home->q[13], 0);
            set_target(r, EXTEND, g->launch_speed * takeoff);
        }
        break;
    case EXTEND:
        if (a->knee < g->release ||
            (a->thrust > 1.1 * a->weight && fraction < .10 && a->knee < lower * .62)) {
            double knee = bend(g->compression * height * g->follow);
            double ankle = -.45 * knee;
            limbs(&a->target, -.205 * takeoff - ankle - knee, knee, ankle, reach * .87, .64 * reach,
                  home->q[13], 0);
            set_target(r, FLOAT, g->tuck_speed);
        }
        break;
    case FLOAT:
        if (stable(a, fraction < .12, 4))
            a->contact = 1;
        if (a->contact && a->knee > lower * .62 && (a->knee_rate < 5.0 || fraction > .35)) {
            double knee = bend(height * g->landing);
            double ankle = -g->landing_ratio * knee;
            limbs(&a->target, -g->landing_lean - ankle - knee, knee, ankle, reach * g->landing_arm,
                  reach, home->q[13], 0);
            set_target(r, CATCH, g->settle);
        }
        break;
    case CATCH:
        if (stable(a, fraction > .62 && fabs(a->knee_rate) < .8 && fabs(a->omega) < .5, 20)) {
            memcpy(&a->target, home, sizeof(a->target));
            set_target(r, STAND, g->restore);
        }
        break;
    case STAND:
        if (stable(a,
                   a->knee < .24 && fraction > .8 && fabs(a->pitch) < .11 && fabs(a->omega) < .15,
                   42)) {
            a->phase = DONE;
            a->done = 1;
        }
        break;
    }
    shape(r, out);
    if (a->phase == CATCH || a->phase == STAND) {
        float balance =
            clip(g->j_feedback * (a->pitch - (double)home->pitch + .15 * a->omega) * fraction, -.10, .10);
        out->q[4] += balance;
        out->q[10] += balance;
    }
}
enum roll_phase {
    ROCK = 10,
    KICK,
    CURL,
    INVERT,
    ROLL_OVER,
    REACH,
    STABILIZE,
    BRACE,
    PRESS,
    SWEEP,
    LAND,
    RISE
};
static const double hip_limit = 1.882, raise_limit = 1.563, elbow_limit = 1.562, twist_limit = .772,
                    ankle_limit = .77, spread_limit = 1.299;
static double interpolate(double a, double b, double u)
{
    return a + (b - a) * smooth(u);
}
static void balance(struct session *r, struct hw_output *out)
{
    struct dynamics *a = &r->action;
    const struct goal *g = &r->engine.goal;
    double support = clip((a->normal / a->weight - .05) / .49, 0, 1);
    double pitch = -out->q[2] - out->q[3] - out->q[4];
    double omega = -out->dq[2] - out->dq[3] - out->dq[4];
    double lean = a->pitch - pitch - g->recovery_offset * smooth(a->knee);
    double rate = a->omega - omega;
    double error = g->recovery_p * lean + g->recovery_d * rate;
    double weight = support * smooth((a->turn - g->recovery_on + .21) / .24);
    a->adjust += g->recovery_speed * (clip(weight * error, -.152, .15) - a->adjust);
    for (int side = 0; side < 2; side++) {
        out->q[side * 6 + 4] += (float)a->adjust;
        out->q[side * 6 + 2] += (float)(g->recovery_hip * a->adjust);
        out->q[12 + side * 5] += (side ? -1 : 1) * (float)a->adjust;
    }
}
static void guard(struct session *r, struct hw_output *out)
{
    struct dynamics *a = &r->action;
    const struct goal *g = &r->engine.goal;
    double theta = clip(a->turn - .043 * a->omega, 0, 3.14);
    double u = (theta - g->brace_from) / (g->brace_to - g->brace_from);
    double span = interpolate(g->rock_splay, g->brace_spread, u);
    double flexion = interpolate(g->rock_elbow, g->brace_bend, u);
    double angle = interpolate(g->rock_guard, g->brace_arm, u);
    double yaw = interpolate(-g->rock_align, -g->brace_yaw, u);
    double goal[4] = {-raise_limit * angle, spread_limit * span, twist_limit * yaw,
                      elbow_limit * flexion};
    for (int j = 0; j < 4; j++) {
        double speed = clip((goal[j] - a->sh[j]) * 34, -4.0, 4.0);
        a->velocity[j] += clip(speed - a->velocity[j], -.30, .30);
        a->sh[j] += a->velocity[j] / HW_HZ;
        out->q[12 + j] = a->sh[j];
        out->q[17 + j] = -a->sh[j];
        out->dq[12 + j] = a->velocity[j];
        out->dq[17 + j] = -a->velocity[j];
    }
    a->prev = *out;
}
static void tumble(struct session *r, const struct hw_input *in, struct hw_output *out)
{
    struct dynamics *a = &r->action;
    const struct goal *g = &r->engine.goal;
    const struct hw_reference *home = &r->engine.home;
    double knee, arm;
    switch (a->phase) {
    case READY:
        memcpy(&a->prev, home, sizeof(a->prev));
        a->target = a->prev;
        if (!ready(r)) {
            *out = a->prev;
            return;
        }
        knee = bend(g->rock);
        limbs(&a->target, -knee * g->rock_fraction, knee, knee * g->rock_foot,
              raise_limit * g->rock_guard, elbow_limit * g->rock_elbow,
              spread_limit * g->rock_splay, -twist_limit * g->rock_align);
        set_target(r, ROCK, g->rock_rate);
        break;
    case ROCK:
        if (a->turn > g->fall && a->knee > bend(g->rock) * .91) {
            for (int j = 0; j < 4; j++) {
                a->sh[j] = a->prev.q[12 + j];
                a->velocity[j] = a->prev.dq[12 + j];
            }
            limbs(&a->target, -g->pike_leg * hip_limit, g->pike_knee, -g->pike_foot * ankle_limit,
                  raise_limit * g->brace_arm, elbow_limit * g->brace_bend,
                  spread_limit * g->brace_spread, -twist_limit * g->brace_yaw);
            set_target(r, KICK, g->pike_rate);
        }
        break;
    case KICK:
        if (a->turn >= g->fold && a->knee < .76 && a->hip > 1.5) {
            knee = bend(g->fold_knee);
            limbs(&a->target, -g->pike_leg * hip_limit, knee, knee * .1, raise_limit * g->brace_arm,
                  elbow_limit * g->brace_bend, spread_limit * g->brace_spread,
                  -twist_limit * g->brace_yaw);
            set_target(r, CURL, g->fold_rate);
        }
        break;
    case CURL:
        if (a->turn > g->apex && a->hands > 15) {
            knee = bend(g->apex_knee);
            arm = g->apex_arm;
            limbs(&a->target, -hip_limit, knee, -.05, raise_limit * arm,
                  elbow_limit * g->apex_elbow, spread_limit, -twist_limit * g->brace_yaw);
            set_target(r, INVERT, g->apex_rate);
        }
        break;
    case INVERT:
        if (a->turn >= g->flip && a->hands > 20) {
            knee = bend(g->flip_knee);
            limbs(&a->target, -hip_limit, knee, 0, raise_limit * g->flip_arm, elbow_limit,
                  spread_limit, twist_limit * g->flip_yaw);
            set_target(r, ROLL_OVER, g->flip_rate);
        }
        break;
    case ROLL_OVER:
        if (a->turn > 3.625 && a->yaw > .36) {
            knee = bend(.039);
            arm = raise_limit * .49;
            limbs(&a->target, -hip_limit * .78, knee, 0, arm, elbow_limit * .72, home->q[13], 0);
            set_target(r, REACH, 7.);
        }
        break;
    case REACH:
        if (a->turn > 4.15 && a->normal > 18) {
            knee = bend(.052);
            limbs(&a->target, -hip_limit, knee, .15, knee * .60, elbow_limit, .14, 0);
            set_target(r, STABILIZE, 5.);
        }
        break;
    case STABILIZE:
        if (stable(a,
                   a->turn > 3.93 && a->turn < 4.54 && a->hands > .54 * a->weight &&
                       a->normal > 5 && fabs(a->omega) < .23 && fabs(a->knee_rate) < .23,
                   32)) {
            knee = bend(g->platform);
            limbs(&a->target, -hip_limit * g->platform_hip, knee, 0, g->palm * raise_limit,
                  g->palm_bend * elbow_limit, g->palm_clear, 0);
            set_target(r, BRACE, g->load_rate);
        }
        break;
    case BRACE:
        if (stable(a,
                   a->turn > 3.93 && a->turn < 4.54 && a->hands > .62 * a->weight &&
                       a->knee < .61 && fabs(a->omega) < .28 && fabs(a->knee_rate) < .24 &&
                       a->arm > 1.,
                   28)) {
            limbs(&a->target, -hip_limit * g->push_hip, .025, -g->push_foot * ankle_limit,
                  g->press * raise_limit, g->press_flex * elbow_limit, home->q[13], 0);
            set_target(r, PRESS, g->press_rate);
        }
        break;
    case PRESS:
        if (a->knee < .07 && (double)(in->q[4] + in->q[10]) < -2. * g->press_end &&
            a->hands > .36 * a->weight) {
            limbs(&a->target, -hip_limit * g->sweep_hip, .055, g->drive_toe * ankle_limit,
                  raise_limit, g->sweep_bend * elbow_limit, g->sweep_roll, 0);
            set_target(r, SWEEP, g->sweep_rate);
        }
        break;
    case SWEEP:
        if (a->normal > a->weight * .25 && a->hands < a->weight * g->shift_off)
            a->contact = 1;
        if (a->contact && a->hands < a->weight * g->shift_off && a->omega < -g->roll_speed &&
            a->turn > g->launch_angle) {
            knee = bend(g->catch_flex);
            double ankle = -knee * g->cushion;
            limbs(&a->target, -knee - ankle - g->catch_lean, knee, ankle,
                  g->hand_catch * raise_limit, g->hand_fold * elbow_limit, home->q[13], 0);
            set_target(r, LAND, g->catch_rate);
        }
        break;
    case LAND:
        if (a->turn > g->stand_on && a->knee > .86) {
            memcpy(&a->target, home, sizeof(a->target));
            set_target(r, RISE, g->stand_rate);
        }
        break;
    case RISE:
        if (stable(a,
                   a->turn > 6.1 && a->turn < 6.45 && a->normal > a->weight * .63 &&
                       a->knee < .25 && fabs(a->omega) < .15,
                   48))
            a->done = 1;
        break;
    }
    shape(r, out);
    if (a->phase == KICK || a->phase == CURL)
        guard(r, out);
    if (a->phase == LAND || a->phase == RISE)
        balance(r, out);
}
void hw_act(struct session *r, const struct hw_input *in, struct hw_output *out)
{
    struct hw_motion_log *m = &r->s.nav.report;
    sense_load(r, in);
    if (r->task == HW_ROLL)
        tumble(r, in, out);
    else
        jump(r, out);
    m->active = r->task;
    m->stage = r->action.done ? HW_FINISH : HW_ACTION;
    m->request = r->action.phase;
    m->sample = r->s.tick - r->epoch;
}
