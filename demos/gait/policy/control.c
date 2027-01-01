/* SPDX-License-Identifier: Apache-2.0 */
#include "engine.h"

size_t hw_state_size(void)
{
    return sizeof(struct session);
}

/* Recording budgets limit the test. They never advance the controller. */
uint32_t hw_set_mode(struct session *session, uint32_t mode)
{
    struct hw_state *s = &session->s;
    session->task = mode == HW_CIRCUIT ? HW_STEP : mode;
    s->mode = mode;
    s->nav.enabled = mode == HW_AUTO || mode == HW_CIRCUIT;
    session->run = mode == HW_RUN || mode == HW_TRACK_RUN;
    settings(&session->settings);
    unsigned int seconds;
    switch (mode) {
    case HW_WALK:
        seconds = 18;
        session->settings.distance = 5.84;
        break;
    case HW_RUN:
        seconds = 16;
        session->settings.distance = 6.08;
        break;
    case HW_TRACK_WALK:
    case HW_TRACK_RUN:
        seconds = session->run ? 34 : 42;
        session->settings.distance = 18.;
        break;
    case HW_AUTO:
    case HW_CIRCUIT:
        seconds = mode == HW_AUTO ? 74 : 108;
        session->settings.distance = 35.6;
        break;
    case HW_JUMP:
        seconds = 8;
        break;
    case HW_STEP:
        seconds = 9;
        break;
    case HW_ROLL:
        seconds = 12;
        break;
    default:
        return 0;
    }
    return seconds * HW_HZ + 1;
}
int hw_use_compass(uint32_t mode)
{
    return mode != HW_RUN && mode != HW_TRACK_RUN;
}
void hw_set_view(struct hw_state *s, const struct hw_view *v)
{
    s->view = *v;
}
void hw_set_corridor(struct hw_state *s, int32_t w, int32_t a)
{
    s->nav.report.width_mm = w;
    s->nav.report.bearing_mrad = a;
}
void hw_motion_report(const struct hw_state *s, struct hw_motion_log *log)
{
    *log = s->nav.report;
}
#ifndef __ZEPHYR__
uint32_t hw_initial(struct session *s, unsigned int mode, struct hw_reference *ref)
{
    uint32_t frames = hw_set_mode(s, mode);
    hw_boot(s);
    *ref = s->engine.home;
    return frames;
}
#endif
static float outside(float v, float limit)
{
    return v - (float)clip(v, -limit, limit);
}
static float wrap(float x)
{
    if (x > 3.14159265f)
        x -= 6.2831853f;
    if (x < -3.14159265f)
        x += 6.2831853f;
    return x;
}
static void sense(struct session *r, const struct hw_input *in, float pitch)
{
    struct hw_state *s = &r->s;
    struct goal *g = &r->engine.goal;
    if (!in->range_us || in->range_us == s->range_us)
        return;
    s->range_us = in->range_us;
    float x[4], z[4];
    for (int i = 0; i < 4; i++) {
        float a = (-4 + 13 * i) * .0174532925f - pitch + .003f * in->gyro[1];
        x[i] = in->range_mm[i] * sin(a);
        z[i] = -in->range_mm[i] * cos(a);
    }
    float near = (z[2] - z[0]) / fmaxf(150, x[2] - x[0]);
    float far = (z[3] - z[1]) / fmaxf(180, x[3] - x[1]);
    int a = z[0] < -440 && z[0] > -720 && z[2] < -420 && z[2] > -730 && fabsf(near) < .205f;
    int b = z[1] < -445 && z[1] > -730 && z[3] < -410 && z[3] > -740 && fabsf(far) < .205f;
    if (!a || fabsf(near - far) > .12f)
        near = b ? far : 0;
    if (!b)
        far = near;
    s->near_grade += (float)g->fraction * (near - s->near_grade);
    s->far_grade += (float)g->fraction * (far - s->far_grade);
    float value = s->near_grade + (float)g->rays * (s->far_grade - s->near_grade);
    s->grade = clip(outside(value, g->trim), -.17, .17);
}
static void ankle_lift(double h, double k, double z, float a[3])
{
    double dx = -.15 * sin(h) - .16 * sin(h + k);
    double dz = .15 * cos(h) + .16 * cos(h + k);
    double angle = acos(clip(cos(k) + z * (z - 2. * dz) / .048, -1., 1.));
    a[0] = atan2(-dx, dz - z) - atan2(.16 * sin(angle), .15 + .16 * cos(angle)) - h;
    a[1] = angle - k;
    a[2] -= a[0] + a[1];
}
static void feedback(struct session *r, const struct hw_input *in, struct hw_output *out)
{
    struct hw_state *s = &r->s;
    const struct hw_reference *t = r->ref + 2;
    memcpy(out, t, sizeof(*out));
    float w = in->quat[0], x = in->quat[1], y = in->quat[2], z = in->quat[3];
    float roll = (float)atan2(2 * (w * x + y * z), 1 - 2 * (x * x + y * y));
    float pitch = (float)asin(clip(2 * (w * y - z * x), -1, 1));
    sense(r, in, pitch);
    float yaw = (float)atan2(2 * (w * z + x * y), 1 - 2 * (y * y + z * z));
    uint32_t age = s->tick - r->epoch;
    if (age < HW_STAND - 150)
        s->heading = yaw;
    hw_proprioception(r, in, pitch, wrap(yaw - s->heading));
    if (age < 65)
        return;
    float p = pitch - t[-1].pitch, b = roll - t[-1].roll;
    float h = wrap(yaw - s->heading - t[-1].yaw);
    float dr = .5f * HW_HZ * (t[0].roll - t[-2].roll);
    float dp = .5f * HW_HZ * (t[0].pitch - t[-2].pitch);
    float dh = .5f * HW_HZ * (t[0].yaw - t[-2].yaw);
    float wr = in->gyro[0] - dr + dh * t[-1].pitch;
    float wp = in->gyro[1] - dp - dh * t[-1].roll;
    float wh = in->gyro[2] - dh + dp * t[-1].roll;
    s->body_pitch += .17f * (p - s->body_pitch);
    s->pitch_rate += .18f * (wp - s->pitch_rate);
    s->body_roll += .17f * (b - s->body_roll);
    s->roll_rate += .18f * (wr - s->roll_rate);
    int step;
    double phase, jog;
    struct course *c = &r->engine.course;
    sample_stride(c, s->tick, &step, &phase, &jog);
    if (phase < 0) {
        step = (int)floor(phase);
        phase -= step;
    }
    if (r->task != HW_STEP) {
        if (s->nav.report.active != (jog > .50))
            s->nav.report.switches++;
        s->nav.report.active = jog > .50;
        s->nav.report.stage = (jog > .01 && jog < .99) ? HW_TRANSFER_LOAD : HW_CRUISE;
        if (s->tick >= c->finish)
            s->nav.report.stage = HW_FINISH;
        s->nav.report.sample = age;
    }
    float fade =
        smooth((s->tick - c->launch + 46) / 120.) * smooth((c->finish + 45 - s->tick) / 110.);
    const struct goal *g = &r->engine.goal;
    if (age >= HW_STAND && r->task != HW_STEP) {
        hw_look(r, in, wrap(s->heading - yaw));
        h -= fade * s->steer;
        if (s->nav.enabled)
            hw_select_speed(r, in->elapsed_us);
    }
    if (phase > .205 && phase < .67) {
        int j = (step & 1) * 6 + 2;
        float leg = pitch + in->q[j], des = t[-1].pitch + t[-1].q[j];
        float error = .15 * (sin(leg) - sin(des)) +
                      .16 * (sin(leg + in->q[j + 1]) - sin(des + t[-1].q[j + 1]));
        s->pitch_i += .11f * ((float)clip(error, -.12, .12) - s->pitch_i);
        float foot = leg + in->q[j + 1] + in->q[j + 2];
        s->sole_grade += .06f * ((float)clip(-foot, -.16, .16) - s->sole_grade);
    }
    float deficit = clip(-(float)g->capture * outside(s->pitch_i, .012f), -.16, .16);
    float angle = outside(s->sole_grade, .022f);
    s->preview_offset += (float)clip(.12f * (angle - s->preview_offset), -.004, .004);
    double correction = s->preview_offset;
    float floor = s->grade;
    double forward = fmaxf(0, floor);
    double flight = (double)fade * jog;
    float error_speed = outside((float)g->walking_speed - r->odometry.speed, .085f);
    float fx = outside(s->body_pitch + .10f * s->pitch_rate, .032f);
    float fy = outside(s->body_roll + .10f * s->roll_rate, .032f);
    float pitch_fb = clip(-.74f * fx, -.18, .18);
    float velocity_adjust = clip((float)g->correct_v * error_speed, -.09, .09);
    float steady = smooth((s->tick - c->launch) / 210.) * smooth((c->finish - s->tick - 40) / 110.);
    pitch_fb += (float)g->correct_dx * deficit + steady * velocity_adjust;
    float run_fb =
        (float)clip(-(float)g->long_gain * fx, -.15, .15) +
        (float)g->launch * (float)clip(-pitch - .04f, 0, .14) + deficit;
    float blend = (float)jog;
    s->stance_error += .15f * ((1 - blend) * pitch_fb + blend * run_fb - s->stance_error);
    s->lateral_step += .15f * ((float)clip(-.75f * fy, -.17, .17) - s->lateral_step);
    const float *pad = r->odometry.load;
    float total = pad[0] + pad[1] + pad[2] + pad[3];
    for (int i = 0; i < 2; i++) {
        int k = i * 6, j = k + 2;
        float load = i ? 1.f - t->left_load : t->left_load;
        if (total > 40)
            load += (float)g->pressure * fade * ((pad[2 * i] + pad[2 * i + 1]) / total - load);
        int swing = i != (step & 1);
        float transfer = swing ? smooth((phase - .7) / .3) : smooth(1 - phase / .6);
        float shift = fade * (1 - load + .30f * load * transfer) * s->stance_error;
        s->held_roll[i] = load < .25f ? s->lateral_step : .97f * s->held_roll[i];
        float lateral = s->held_roll[i] * fade;
        float hip_roll = load * (float)clip(.12f * b + .010f * wr, -.065, .065) + lateral;
        float hip_yaw =
            1.2f * (float)clip(load * (.15f * h + .015f * wh) - (1.f - load) * .35f * h, -.085, .085);
        out->q[k] += .70710678f * (hip_roll + hip_yaw);
        out->q[k + 1] += .70710678f * (hip_roll - hip_yaw);
        float ankle = .25f * b + .065f * s->roll_rate + .022f * wr;
        out->q[k + 5] += load * (float)clip(ankle, -.145, .145) - lateral;
        float hip = .43f * p + .018f * wp + .018f * s->pitch_rate;
        float sole = .79f * p + .090f * s->pitch_rate + .022f * wp;
        out->q[j] += .82f * load * (float)clip(hip, -.135, .135) + shift;
        out->q[j + 2] += .82f * load * (float)clip(sole, -.15, .15) - shift;
        double u = swing ? phase : (phase < .5 ? phase + 1. : phase - 1.);
        double toe = -g->toe_bias * flight * smooth((u - .13) / .28) * smooth((.78 - u) / .24);
        double envelope = correction > 0
                              ? (swing ? smooth((phase - .38) / .55) : smooth(1. - phase / .52))
                              : (swing ? smooth(1. - phase / .62) : smooth((phase - .47) / .52));
        double lift = flight * (g->rise * fabs(correction) * envelope +
                               g->floor * smooth((fabs(phase - .5) - .15) / .25) *
                                   smooth((s->tick - c->launch) / 120.));
        if (swing)
            lift += (double)(fade * s->clearance) * smooth((phase - .08) / .34) * smooth((.92 - phase) / .22);
        float delta[3] = {flight * g->hip_up * (double)floor, 0,
                          toe - flight * (g->assist * correction + g->ankle_up * forward)};
        if (lift > 0)
            ankle_lift(t->q[j] + t->pitch, t->q[j + 1], lift, delta);
        for (int z = 0; z < 3; z++) {
            out->q[j + z] += delta[z];
            out->dq[j + z] += .5f * HW_HZ * (delta[z] - s->leg_offset[i][z]);
            s->leg_offset[i][z] = delta[z];
        }
        out->q[j + 2] = clip(out->q[j + 2], -.745, .745);
        out->q[j + 3] = clip(out->q[j + 3], -.23, .23);
    }
}
void hw_boot(struct session *r)
{
    if (!r->started) {
        engine_start(&r->engine, &r->settings, 0, r->run);
        r->engine.paused = r->task == HW_JUMP || r->task == HW_ROLL;
        r->ref[2] = r->engine.home;
        r->started = 1;
    }
}
static void mission(struct session *r, const struct hw_input *in)
{
    struct hw_state *s = &r->s;
    if (s->mode != HW_CIRCUIT || r->task == HW_ROLL)
        return;
    struct engine *e = &r->engine;
    const struct odometry *o = &r->odometry;
    int level = fabsf(in->gyro[0]) + fabsf(in->gyro[1]) < .27f &&
                fabsf(in->quat[1]) + fabsf(in->quat[2]) < .095f;
    int quiet = level && o->support[0] && o->support[1] && fabsf(o->speed) < .065f;
    int arrived = e->course.finish < s->tick && (double)o->x_m > .78 * e->course.distance;
    int complete = r->task == HW_JUMP ? r->action.done : arrived;
    int hold = r->task == HW_AUTO ? 4 : 5;
    r->settled = quiet && complete ? r->settled + 1 : 0;
    if (r->settled < hold * HW_HZ)
        return;
    int work = planner_status(e);
    if (work != PLAN_IDLE && work != PLAN_READY)
        return;
    int next = r->task == HW_STEP ? HW_AUTO : r->task == HW_AUTO ? HW_JUMP : HW_ROLL;
    r->task = next;
    r->epoch = s->tick;
    r->run = 0;
    r->settled = 0;
    struct hw_view view = s->view;
    int width = s->nav.report.width_mm, bearing = s->nav.report.bearing_mrad;
    *s = (struct hw_state){.tick = r->epoch, .mode = HW_CIRCUIT, .view = view};
    s->nav.enabled = 1;
    s->nav.since = in->elapsed_us;
    hw_set_corridor(s, width, bearing);
    r->action = (struct dynamics){0};
    r->odometry = (struct odometry){0};
    engine_restart(e, &r->settings, s->tick, 0);
    e->paused = next == HW_JUMP || next == HW_ROLL;
    r->ref[0] = r->ref[1] = r->ref[2] = e->home;
}
void hw_control(struct session *r, const struct hw_input *in, struct hw_output *out)
{
    struct hw_state *s = &r->s;
    unsigned int tick = in->elapsed_us / 4000;
    s->tick = tick;
    if (!r->started)
        hw_boot(r);
    mission(r, in);
    if (r->engine.paused) {
        hw_act(r, in, out);
        return;
    }
    r->ref[0] = r->ref[1];
    r->ref[1] = r->ref[2];
    engine_target(&r->engine, tick, &r->ref[2]);
    feedback(r, in, out);
    if (r->task == HW_STEP)
        hw_probe(r, in, out);
    for (int j = 0; j < HW_AXES; ++j) {
        if (fabsf(out->dq[j]) < .00002f)
            out->dq[j] = 0;
    }
    struct engine *e = &r->engine;
    struct course *c = &e->course;
    if (planner_status(e) != 0 || tick + CHUNK * PERIOD < (unsigned)e->ready)
        return;
    if (tick > c->finish + HW_STAND) {
        e->ready = INT32_MAX;
        return;
    }
    double j, phase;
    int stride;
    sample_stride(c, tick, &stride, &phase, &j);
    if (r->task != HW_STEP && c->stop < 0 && stride > 1) {
        const struct stride *f = stride_at(c,stride);
        double spacing = f->x - stride_at(c,stride-1)->x;
        double position = f->x + (phase - .5) * spacing;
        if (c->distance - stride_at(c,c->count-1)->x > 5. * spacing) {
            double slip = clip(position - (double)r->odometry.x_m, -.55, .55);
            c->distance += .24 * (e->goal.distance + slip - c->distance);
        }
    }
    engine_plan(&r->engine, tick, r->run,
                (r->task == HW_STEP ? 0 : (double)s->grade) *
                    (1. - j * (1. - r->engine.goal.running_grade)));
#ifndef __ZEPHYR__
    engine_advance(&r->engine, NULL);
#endif
}
