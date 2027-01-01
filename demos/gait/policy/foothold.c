/* SPDX-License-Identifier: Apache-2.0 */
#include "engine.h"
static const double pi = 3.141592653589793;
static double blend(double x, double y, double a)
{
    return x + (y - x) * a;
}
void settings(struct goal *c)
{
    *c = (struct goal){
        .walking_speed = .562,
        .running_speed = .19 / .268,
        .width = .046,
        .heel = .115,
        .toe = .25,
        .early = .175,
        .late = .32,
        .raise = .019,
        .height = .391,
        .bob = .015,
        .head = .065,
        .sway = -.022,
        .turn = .036,
        .arms = .2,
        .cop = .025,
        .travel = .158,
        .lateral = .034,
        .edge = .65,
        .duration = .38,
        .run_period = .268,
        .duty = .18,
        .reach = .3088,
        .gain = .62,
        .stage = .34,
        .swing_peak = .07,
        .upslope = 1.1,
        .downslope = .70,
        .rays = .65,
        .trim = .018,
        .bank = .27,
        .tip = 1.0,
        .fraction = .34,
        .long_gain = .68,
        .capture = 1.6,
        .toe_bias = .025,
        .ankle_up = .28,
        .hip_up = -.17,
        .assist = .6,
        .running_grade = .04,
        .rise = .105,
        .floor = .010,
        .launch = .38,
        .pressure = .09,
        .correct_dx = .68,
        .correct_v = .165,
        .step_span = 1.12,
        .step_padding = .08,
        .step_lift = .32,
        .step_margin = .039,
        .step_height = .413,
        .step_transfer = .08,
        .step_cop = .045,
        .step_slope = 2.74,
        .step_dip = .047,
        .step_wide = .126,
        .step_lean = .102,
        .step_roll = .089,
        .twist_rate = .78,
        .step_mid = -.25,
        .step_latch = .11,
        .step_hike = .21,
        .step_elevate = .043,
        .step_ramp = .225,
        .step_height_shift = .51,
        .step_rear = .072,
        .step_tilt = .035,
        .jump = .061,
        .compression = 1.426,
        .lean_back = .203,
        .bend_ratio = .47,
        .launch_speed = 15.97,
        .toe_lever = .148,
        .arm_reach = .80,
        .extension = .12,
        .drive_hip = .29,
        .release = .38,
        .follow = .85,
        .tuck_speed = 20.,
        .landing = .76,
        .landing_ratio = .38,
        .landing_lean = .107,
        .landing_arm = .98,
        .settle = 2.,
        .restore = 1.91,
        .gather = 4.57,
        .j_feedback = .1,
        .rock = .0913,
        .rock_fraction = .390,
        .rock_foot = .050,
        .rock_rate = 4.10,
        .rock_guard = .978,
        .rock_elbow = .82,
        .rock_splay = .818,
        .rock_align = .418,
        .fall = .9665,
        .pike_knee = .299,
        .pike_leg = .999,
        .pike_foot = .944,
        .pike_rate = 12.,
        .fold = 1.486,
        .fold_knee = .144,
        .fold_rate = 8.65,
        .brace_arm = .612,
        .brace_yaw = .961,
        .brace_bend = .668,
        .brace_spread = .981,
        .brace_from = 1.269,
        .brace_to = 2.687,
        .apex = 2.914,
        .apex_knee = .0878,
        .apex_arm = .543,
        .apex_rate = 4.067,
        .apex_elbow = .848,
        .flip = 3.38,
        .flip_rate = 13.06,
        .flip_knee = .04,
        .flip_arm = 1.,
        .flip_yaw = 1.,
        .platform = .008,
        .platform_hip = .932,
        .palm = .84,
        .palm_bend = .49,
        .palm_clear = -.085,
        .load_rate = 2.5,
        .push_hip = .927,
        .push_foot = .973,
        .press = .905,
        .press_flex = .733,
        .press_rate = 5.175,
        .drive_toe = .612,
        .sweep_hip = .999,
        .sweep_bend = .702,
        .sweep_roll = -.037,
        .sweep_rate = 7.5,
        .shift_off = .25,
        .catch_rate = 22.73,
        .catch_flex = .058,
        .cushion = .411,
        .catch_lean = .10,
        .hand_catch = .374,
        .hand_fold = .219,
        .stand_rate = 2.41,
        .stand_on = 6.03,
        .launch_angle = 4.32,
        .press_end = .749,
        .roll_speed = 1.55,
        .recovery_p = .72,
        .recovery_d = .105,
        .recovery_hip = .42,
        .recovery_offset = .02,
        .recovery_speed = .18,
        .recovery_on = 5.88,
    };
}
static int select_step(const struct course *c, int tick)
{
    int lo = c->count > STEP_HISTORY ? c->count - STEP_HISTORY : 0;
    int hi = c->count;
    while (hi - lo > 1) {
        int mid = (lo + hi) / 2;
        if (stride_at(c,mid)->start <= tick)
            lo = mid;
        else
            hi = mid;
    }
    return lo;
}
static double position(const struct course *c, int k)
{
    if (k <= 0)
        return 0;
    return stride_at(c,k >= c->count ? c->count - 1 : k)->x;
}
static double jog_at(const struct course *c, int j)
{
    return stride_at(c,j < 0 ? 0 : j >= c->count ? c->count - 1 : j)->jog;
}
static void append(struct engine *e, int run)
{
    struct course *c = &e->course;
    const struct goal *g = &e->goal;
    int k = c->count;
    struct stride *f = &c->foot[k % STEP_HISTORY];
    const struct stride *prev = stride_at(c,k-1);
    double t = prev->start + prev->span;
    double j = prev->jog + clip(run - prev->jog, -g->stage, g->stage);
    if (c->stop >= 0)
        j = prev->jog;
    double duration = blend(g->duration, g->run_period, j);
    double v = blend(g->walking_speed, g->running_speed, j);
    double delta = v * duration;
    double available = c->distance - prev->x;
    if (c->stop < 0 && available < 4.1 * delta) {
        int left = (int)ceil(available / delta - 1e-4);
        if (left <= 1) {
            c->stop = k;
            c->finish = t + duration * HW_HZ;
            delta = available;
        } else {
            delta = available / left;
        }
    } else if (c->stop > 0)
        delta = 0;
    *f = (struct stride){t, duration * HW_HZ, prev->x + delta, j};
    c->count++;
}
static double heel_factor(const struct course *c, int k)
{
    return k <= 0 ? 0. : c->stop >= 0 && k == c->stop + 1 ? .45 : 1.;
}
static double toe_factor(const struct course *c, int k)
{
    return k < 0 ? .38 : c->stop >= 0 && k >= c->stop ? 0. : 1.;
}
static void geometry(const struct engine *e, struct aim *out, int tick)
{
    const struct course *c = &e->course;
    const struct goal *g = &e->goal;
    int k = select_step(c, tick);
    if (c->stop >= 0 && k > c->stop + 1)
        k = c->stop + 1;
    const struct stride *f = stride_at(c,k);
    double u = (tick - f->start) / f->span;
    double phase = clip(u, 0, 1), s = k + u;
    double left = c->stop < 0 ? 100. : c->stop + 1. - s;
    double wgt = blend(f->jog, jog_at(c, k + 1), smooth(phase));
    double D = g->duty;
    double env = quintic((s + .65) / 1.24) * quintic((left + .65) / 1.24);
    double pulse = quintic((s - .06) / .94) * quintic((left + .06) / .94);
    double moving = quintic(s) * quintic(left);
    double wa = pi * (s - D * .5);
    double footload = quintic(phase / D);
    if (k == 0)
        footload = .5 + .5 * quintic((s + .68) / (.68 + D));
    if (c->stop >= 0 && c->stop == k - 1)
        footload = .5 * quintic(u / (.68 + D));
    double walk = (k & 1) ? 1 - footload : footload;
    double contact = .115;
    double runload =
        quintic(.5 + phase / (2 * contact)) * quintic(.5 + (1 - phase) / (2 * contact));
    if (k == 0 && phase < contact)
        runload = .5 + .5 * quintic((s + .75) / (.75 + contact));
    if (k == c->stop && phase > 1 - contact)
        runload = .5 + .5 * quintic((left - .25) / (.75 + contact));
    if (c->stop >= 0 && k == c->stop + 1)
        runload = .5;
    out->load = blend(walk, (k & 1) ? 1 - runload : runload, wgt);
    double re = quintic((s + .75) / .84) * quintic((left + .75) / .84);
    double walk_height = .409 + env * (g->height - .409) + moving * g->bob * square(sin(wa));
    double b = cos(2 * pi * s);
    double run_height =
        .409 + (.396 - .409) * re + moving * .017 * (b - 1 + .055 * (cos(4 * pi * s) - 1));
    out->position = (vec){0, 0, blend(walk_height, run_height, wgt)};
    out->tilt = (vec){g->sway * pulse * cos(wa - .45) * (1. - wgt),
                      blend(.035 + (g->head - .035) * env, .035 + .030 * re, wgt),
                      g->turn * pulse * cos(wa + .19) * (1. - wgt)};
    if (c->clearance > 0) {
        double middle = s - 1. - .5 * D;
        double crouch = exp(-square(middle / g->step_wide));
        double phase_shift = g->step_mid * middle * exp(-square(middle / g->step_latch));
        out->position.x = c->distance * (.5 + .5 * tanh(g->step_slope * middle) - phase_shift);
        out->position.z = .409 + (g->step_height - .409) * env - g->step_dip * crouch;
        double rise = exp(-square((middle - g->step_height_shift) / g->step_ramp));
        out->position.z += g->step_elevate * rise;
        out->tilt.y -= g->step_lean * exp(-square((middle + .105) / .186));
        out->tilt.x = g->step_roll * exp(-square((middle + .161) / .24)) + g->step_hike * rise;
    }
    out->bend = blend(.29 + env * .005, .29 + re * .72, wgt);
    for (int i = 0; i < 2; i++) {
        double sign = i ? -1 : 1;
        out->arm[i] = blend(.035 * sign + env * g->arms * cos(wa - .09),
                            sign * (.035 + .22 * re) +
                                .235 * cos(pi * s) * quintic(s + 1) * quintic(left + 1),
                            wgt);
        int a = i == (k & 1) ? k : k - 1;
        double t = s - a;
        int first = a;
        double j = jog_at(c, a);
        double touchdown = j * .21;
        double off = 1. + blend(D, -.21, jog_at(c, a + 1));
        double width = blend(g->width, .05, wgt);
        double x = position(c, a), px = x + .036, pz = 0, angle = 0;
        int swinging = 0;
        if (t < touchdown && a > 0) {
            first = a - 2;
            swinging = 1;
        }
        if (t > off && (c->stop < 0 || a < c->stop)) {
            swinging = 1;
        }
        if (swinging) {
            double start = first + 1 + blend(D, -.21, jog_at(c, first + 1));
            double end = first + 2 + .21 * jog_at(c, first + 2);
            if (first < 0)
                start = fmax(start, 0.);
            if (first >= c->stop - 1 && c->stop >= 0)
                end = fmin(end, first + 2.);
            double v = clip((s - start) / (end - start), 0, 1);
            double arch = square(sin(pi * v));
            double x0 = position(c, first), x1 = position(c, first + 2);
            double on = toe_factor(c, first), finish = heel_factor(c, first + 2);
            double toe = on * g->toe, heel = finish * g->heel;
            double swingj = blend(jog_at(c, first + 1), jog_at(c, first + 2), smooth(v));
            double phi = toe * (1. - quintic((v - .18) / .55)) - heel * quintic((v - .55) / .45) +
                         g->swing_peak * arch * sin(2 * pi * v);
            double xa = x0 + .146 * (1 - cos(toe)) + .1 * sin(toe);
            double xb = x1 - .074 * (1 - cos(heel)) - .1 * sin(heel);
            double ax = xa + (xb - xa) * quintic(v);
            px = ax + .036 * cos(phi) - .100 * sin(phi);
            pz = .11 * hypot(sin(phi), .027 * arch) + g->raise * arch * (1 + .13 * sin(2 * pi * v));
            angle = phi;
            if (c->clearance > 0) {
                double a = i ? g->step_padding : g->step_rear;
                px = x0 + .036 + (x1 - x0) * quintic((v - a) / (1. - 2 * a));
                pz = c->clearance * quintic(v / g->step_lift) * quintic((1. - v) / g->step_lift);
                angle = 0;
            }
            if (swingj > 0.) {
                double amp = (first < 0 || first + 1 == c->stop) ? .55 : 1.;
                double r = amp * arch * (.25 * sin(2 * pi * v) + .2);
                double axr = x0 + (x1 - x0) * quintic(v - .135 * v * square(1 - v));
                double h = .1 + amp * (.037 * arch + .084 * arch * (1. - arch));
                h = fmax(h, .1 * cos(r) + fmax(-.074 * sin(r), .146 * sin(r)) + .008 * amp * arch);
                h += .004 * amp * quintic((v - .14) / .16) * quintic((.59 - v) / .24);
                px = blend(px, axr + .036 * cos(r) - .1 * sin(r), swingj);
                pz = blend(pz, h - .036 * sin(r) - .10 * cos(r), swingj);
                angle = blend(angle, r, swingj);
            }
        } else {
            double gtoe = toe_factor(c, a) * g->toe * quintic((t - off + g->late) / g->late);
            double gheel = heel_factor(c, a) * g->heel * (1. - quintic((t - touchdown) / g->early));
            angle = (gtoe - gheel) * (1. - wgt);
            double pivot = angle > 0 ? .11 : -.11;
            px += pivot * (1. - cos(angle));
            pz = pivot * sin(angle);
        }
        if (c->clearance > 0) {
            if (!i && s > 1. + D)
                angle = g->step_tilt * quintic((s - 1. - D) / .16) * quintic((1.51 - s) / .23);
            double radius = i ? -.11 : .11;
            px += radius * (1. - cos(angle));
            pz += radius * sin(angle);
        }
        out->foot[i] = (vec){px, sign * width, pz};
        out->angle[i] = (vec){0, angle, 0};
        double forward = g->cop + g->travel * (t - .5 * (1 + D)) / (1 + D);
        if (a < 0)
            forward = .01;
        if (a == 0)
            forward = .01 + .1 * quintic((t - .25) / .98);
        if (a == c->stop && c->stop >= 0)
            forward = g->cop - g->travel * .5 + (.012 - g->cop + g->travel * .5) * quintic(t);
        if (c->stop >= 0 && a > c->stop)
            forward = .012;
        if (c->clearance > 0) {
            double approach = quintic((s - .37) / .78);
            double depart = quintic((s - 1.09) / .67);
            forward = .01 + (a == 0   ? g->step_cop * approach
                             : a == 1 ? -g->step_cop * (1. - depart)
                                      : 0.);
        }
        if (angle > 0)
            forward += g->edge * (.146 - forward) * smooth(angle / .12);
        if (angle < 0)
            forward += g->edge * (-.074 - forward) * smooth(-angle / .12);
        double running = position(c, k) + .02 + .025 * (quintic(phase) - .5);
        if (i != (k & 1) && !(k == 0 && phase < .5) &&
            !(k >= c->stop && c->stop >= 0 && phase > .5)) {
            running = position(c, k + (phase < .5 ? -1 : 1)) + .02 + .025 * (phase < .5 ? .5 : -.5);
        }
        if (k == c->stop + 1 && c->stop >= 0)
            running = position(c, c->stop) + .01;
        out->pressure[i] = (vec){blend(x + forward, running - (1 - re) * .01, wgt),
                                 sign * blend(g->lateral, .045, wgt), 0};
    }
    if (c->clearance > 0)
        out->tilt.z = g->twist_rate * (out->foot[1].x - out->foot[0].x);
    double m = c->lean;
    if (fabs(m) > .0001) {
        double cs = 1. / sqrt(1. + m * m), sn = m * cs;
        for (int i = 0; i < 2; i++) {
            vec v = out->foot[i];
            out->foot[i].x = cs * v.x - sn * v.z;
            out->foot[i].z = sn * v.x + cs * v.z;
            out->pressure[i].z = sn * out->pressure[i].x;
            out->pressure[i].x *= cs;
            out->angle[i].y -= m * g->tip;
        }
        out->tilt.y += g->bank * m;
    }
}
void sample_stride(struct course *c, int tick, int *number, double *phase, double *jog)
{
    int j = select_step(c, tick);
    *number = j;
    const struct stride *step = stride_at(c,j);
    *phase = (tick - step->start) / step->span;
    *jog = blend(step->jog, jog_at(c, j + 1), smooth(*phase));
}
void targets(struct engine *e, struct body *b, int tick)
{
    geometry(e, &b->goal, tick);
}
void predict(struct engine *e, int until, int run)
{
    const struct course *c=&e->course;
    while (stride_at(c,c->count-1)->start < until && (c->stop<0 || c->count<=c->stop+1))
        append(e, run);
}
