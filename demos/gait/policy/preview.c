/* SPDX-License-Identifier: Apache-2.0 */
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <mujoco/mujoco.h>
#include "walk.h"

enum { NQ = 29, NV = 28 };
static struct hw_schedule timing;
static int last;
static const double dt = 1.0 / HW_HZ;
static const double stride = 0.192;
static const double half_width = 0.057;
static const double cop_y_amp = 0.050;
static const double foot_half_len = 0.11;
static const double pi = 3.141592653589793;
static const double deg2rad = 3.141592653589793 / 180.0;

struct pose {
    double q[NQ];
    double foot[2][3];
    double foot_pitch[2];
    double cop[2], error[2], load;
};

static struct pose path[HW_MAX_FRAMES];
static struct hw_reference reference[HW_MAX_FRAMES];
static int sole[2], axis[HW_AXES];

static double clip(double value, double low, double high)
{
    return fmin(high, fmax(low, value));
}

static double smooth(double u)
{
    u = clip(u, 0, 1);
    return u * u * u * (10 + u * (6 * u - 15));
}

static void place_rocker(double x_flat, double pitch, double out_xz[2])
{
    if (pitch < 0.0) {
        double x_heel = x_flat - foot_half_len;
        out_xz[0] = x_heel + foot_half_len * cos(pitch);
        out_xz[1] = foot_half_len * sin(-pitch);
    } else if (pitch > 0.0) {
        double x_toe = x_flat + foot_half_len;
        out_xz[0] = x_toe - foot_half_len * cos(pitch);
        out_xz[1] = foot_half_len * sin(pitch);
    } else {
        out_xz[0] = x_flat;
        out_xz[1] = 0.0;
    }
}

static void ankle_from_sole(double sx, double sz, double th, double out_axz[2])
{
    double c = cos(th), s = sin(th);
    out_axz[0] = sx - (0.036 * c - 0.100 * s);
    out_axz[1] = sz - (-0.036 * s - 0.100 * c);
}

static void sole_from_ankle(double ax, double az, double th, double out_sxz[2])
{
    double c = cos(th), s = sin(th);
    out_sxz[0] = ax + (0.036 * c - 0.100 * s);
    out_sxz[1] = az + (-0.036 * s - 0.100 * c);
}

static double min_ankle_z(double th, double rounding)
{
    double c = cos(th), s = sin(th);
    double z_heel = 0.074 * s - 0.100 * c;
    double z_toe = -0.146 * s - 0.100 * c;
    return 0.5 * (hypot(z_heel - z_toe, rounding) - z_heel - z_toe);
}

static void targets(int i)
{
    struct pose *p = path + i;
    struct hw_reference *ref = reference + i;
    double t = (i - HW_STAND - HW_TRANSFER) / (double)timing.ticks;
    int k = (int)clip(floor(t), 0, timing.steps);
    double phase = clip(t - k, 0, 1);
    int stance = k % 2;
    int sw = 1 - stance;
    double envelope = smooth(t + 1) * smooth(timing.steps + 2 - t);
    double walk_env = smooth((t + 0.7) / 0.7) * smooth((timing.steps + 1.7 - t) / 0.7);
    const double ds = 0.040;
    double u = clip((phase - ds) / (1.0 - 2.0 * ds), 0, 1);
    double before = k ? (k - 1) * stride : 0;
    double after = k < timing.steps ? (k + 1) * stride : k * stride;

    /* Extend weight transfer beyond the geometric contact crossover. */
    const double transfer = 0.092;
    double left = smooth(0.5 + phase / (2 * transfer)) * smooth(0.5 + (1 - phase) / (2 * transfer));
    if (k == 0 && phase < transfer) {
        left = 0.5 + 0.5 * smooth((t + 0.6) / (0.6 + transfer));
    }
    if (k == timing.steps && phase > 1 - transfer) {
        left = 0.5 + 0.5 * smooth((timing.steps + 1.6 - t) / (0.6 + transfer));
    }
    p->load = stance ? 1 - left : left;

    /* Carry a finite angular velocity through toe off. */
    const double hs_angle = -5.0 * deg2rad;
    const double to_angle = 10.0 * deg2rad;
    const double hs_tail = ds + 0.08;
    const double hs_span = ds + hs_tail;
    const double to_start = 0.725;
    const double to_span = (1.0 - to_start) + ds;
    const double liftoff = 0.83;
    const double gain = to_angle / smooth(liftoff);

    double st_pitch = 0.0;
    if (k > 0 && phase < hs_tail) {
        st_pitch = hs_angle * (1.0 - smooth((ds + phase) / hs_span));
    } else if (k < timing.steps && phase > to_start) {
        st_pitch = gain * smooth(liftoff * (phase - to_start) / to_span);
    }

    double st_xz[2];
    place_rocker(k * stride + 0.036, st_pitch, st_xz);

    double sw_pitch = 0.0;
    double sw_xz[2] = {before + 0.036, 0.0};
    if (t < 0.0) {
        place_rocker(before + 0.036, 0.0, sw_xz);
    } else if (t > timing.steps + 1.0) {
        place_rocker(after + 0.036, 0.0, sw_xz);
    } else if (phase <= ds) {
        if (k > 0) {
            sw_pitch = gain * smooth(liftoff * ((1.0 - to_start) + phase) / to_span);
            place_rocker(before + 0.036, sw_pitch, sw_xz);
        } else {
            place_rocker(before + 0.036, 0.0, sw_xz);
        }
    } else if (phase >= 1.0 - ds) {
        if (k < timing.steps) {
            sw_pitch = hs_angle * (1.0 - smooth((phase - (1.0 - ds)) / hs_span));
            place_rocker(after + 0.036, sw_pitch, sw_xz);
        } else {
            place_rocker(after + 0.036, 0.0, sw_xz);
        }
    } else {
        double th0 = (k > 0) ? to_angle : 0.0;
        double th1 = (k < timing.steps) ? hs_angle : 0.0;
        double s0[2], s1[2], a0[2], a1[2];
        place_rocker(before + 0.036, th0, s0);
        place_rocker(after + 0.036, th1, s1);
        ankle_from_sole(s0[0], s0[1], th0, a0);
        ankle_from_sole(s1[0], s1[1], th1, a1);

        double full = k > 0 && k < timing.steps ? 1.0 : 0.32;
        double v = 1.0 - u;
        double slope = k > 0 ? gain * 30 * pow(liftoff, 3) * pow(1 - liftoff, 2) *
                                  (1 - 2 * ds) / to_span : 0;
        double tangent = slope * u * v * v * v;
        double early = u * u * pow(v, 7) / (pow(2.0 / 9, 2) * pow(7.0 / 9, 7));
        double middle = pow(4 * u * v, 3);
        sw_pitch = th0 + (th1 - th0) * smooth(u * (1.5 - 0.5 * u)) + tangent +
                   full * deg2rad * (20 * early - 3 * middle);

        /* Accelerate the ankle over the second half so the knee extends before landing. */
        double ux = u + (-0.18 + (0.22 + 0.18) * u) * u * (1 - u);
        double ax = a0[0] + (a1[0] - a0[0]) * smooth(ux) + a0[1] * tangent;
        double arch = pow(sin(pi * u), 2);
        ax -= arch * full * 0.004 * (1 - u);
        double az = min_ankle_z(sw_pitch, 0.015 * arch) + 0.022 * pow(arch, 0.65);
        sole_from_ankle(ax, az, sw_pitch, sw_xz);
    }

    p->foot[stance][0] = st_xz[0];
    p->foot[stance][2] = st_xz[1];
    p->foot_pitch[stance] = st_pitch;
    p->foot[sw][0] = sw_xz[0];
    p->foot[sw][2] = sw_xz[1];
    p->foot_pitch[sw] = sw_pitch;
    p->foot[0][1] = half_width;
    p->foot[1][1] = -half_width;

    /* Forward CoP progression along stance foot for natural late-stance hip extension. */
    double cop_st = k * stride + 0.010 + (-0.010 + 0.053 * smooth(phase)) * walk_env;
    double cop_sw = phase < 0.5 ? (before + 0.010 + (0.053 - 0.010) * walk_env)
                                : (after + 0.010 - 0.010 * walk_env);
    p->cop[0] = left * cop_st + (1.0 - left) * cop_sw;
    p->cop[1] = (2.0 * p->load - 1.0) * cop_y_amp;

    /* Allow the pelvis to rise during single support without locking the knees. */
    double z_stand = 0.4096;
    double s_ph = sin(pi * phase);
    double s2 = s_ph * s_ph;
    double z_walk = 0.400 + (0.410 - 0.400) * (s2 * (2.0 - s2));
    p->q[2] = z_stand + (z_walk - z_stand) * walk_env;

    double pitch = 0.035;
    p->q[3] = cos(0.5 * pitch);
    p->q[4] = 0.0;
    p->q[5] = sin(0.5 * pitch);
    p->q[6] = 0.0;

    ref->left_load = (float)p->load;
    ref->pitch = (float)pitch;
    ref->roll = 0.0f;
    ref->yaw = 0.0f;

    for (int side = 0; side < 2; ++side) {
        double sign = side ? -1 : 1;
        double *arm = p->q + 7 + 5 * side;
        double *leg = p->q + 17 + 6 * side;
        arm[0] = sign * 0.035 + 0.205 * cos(pi * t) * envelope;
        arm[1] = -sign * 0.155;
        arm[3] = sign * 0.29;
        leg[2] = -0.15;
        leg[3] = 0.30;
        leg[4] = -0.17;
    }
}

/* Overlapping swings leave time for both feet to clear the ground. */
static void flight_foot(struct pose *p, int step, double time)
{
    const double spacing = 0.190, lead = 0.21;
    int side = 1 - (step & 1);
    double begin = step ? step - lead : 0;
    double end = step < timing.steps ? step + 1 + lead : step + 1;
    double u = clip((time - begin) / (end - begin), 0, 1);
    double arch = sin(pi * u) * sin(pi * u);
    double x0 = fmax(0, step - 1) * spacing;
    double x1 = fmin(timing.steps, step + 1) * spacing;
    double amp = step == 0 || step == timing.steps ? 0.55 : 1.0;
    double angle = amp * arch * (0.25 * sin(2 * pi * u) + 0.20);
    /* Unload the rear foot before accelerating the ankle forward. */
    double progress = u - 0.135 * u * (1 - u) * (1 - u);
    double ax = x0 + (x1 - x0) * smooth(progress);
    double az = 0.100 + amp * (0.037 * arch + 0.021 * 4 * arch * (1 - arch));
    az = fmax(az, min_ankle_z(angle, 0.0) + 0.008 * amp * arch);
    /* Keep the outer toe clear as the trailing foot starts to swing. */
    az += 0.004 * amp * smooth((u - 0.14) / 0.16) * smooth((0.59 - u) / 0.24);
    double sole_xz[2];
    sole_from_ankle(ax, az, angle, sole_xz);
    p->foot[side][0] = sole_xz[0];
    p->foot[side][1] = side ? -0.050 : 0.050;
    p->foot[side][2] = sole_xz[1];
    p->foot_pitch[side] = angle;
}

static void running_targets(int i)
{
    struct pose *p = path + i;
    struct hw_reference *ref = reference + i;
    const double spacing = 0.190, transfer = 0.115;
    double t = (i - HW_STAND - HW_TRANSFER) / (double)timing.ticks;
    int k = (int)clip(floor(t), 0, timing.steps);
    double phase = clip(t - k, 0, 1);
    int stance = k & 1;
    double env = smooth((t + 0.75) / 0.84) * smooth((timing.steps + 1.75 - t) / 0.84);
    double bounce = smooth(t) * smooth(timing.steps + 1 - t);
    double arms = smooth(t + 1) * smooth(timing.steps + 2 - t);
    p->foot[stance][0] = spacing * k + 0.036;
    p->foot[stance][1] = stance ? -0.050 : 0.050;
    if (phase < 0.5 && k > 0) {
        flight_foot(p, k - 1, t);
    } else if (phase >= 0.5 && k < timing.steps) {
        flight_foot(p, k + 1, t);
    }
    flight_foot(p, k, t);
    double load = smooth(0.5 + phase / (2 * transfer)) *
                  smooth(0.5 + (1 - phase) / (2 * transfer));
    if (k == 0 && phase < transfer) {
        load = 0.5 + 0.5 * smooth((t + 0.75) / (0.75 + transfer));
    }
    if (k == timing.steps && phase > 1 - transfer) {
        load = 0.5 + 0.5 * smooth((timing.steps + 1.75 - t) / (0.75 + transfer));
    }
    p->load = stance ? 1 - load : load;
    double offset = 0.025 * (smooth(phase) - 0.5);
    double st_x = spacing * k + 0.020 + offset;
    double sw_x = spacing * (phase < 0.5 ? k - 1 : k + 1) + 0.020 +
                  0.025 * (phase < 0.5 ? 0.5 : -0.5);
    if ((k == 0 && phase < 0.5) || (k == timing.steps && phase > 0.5)) {
        sw_x = st_x;
    }
    p->cop[0] = load * st_x + (1 - load) * sw_x + (1 - env) * (-0.010 - offset);
    p->cop[1] = (2 * p->load - 1) * 0.045;

    /* Compress during support and extend before toe off. */
    double pitch = 0.035 + env * 0.030;
    double h = 0.396 + 0.017 * (cos(2 * pi * t) - 1 + 0.055 * (cos(4 * pi * t) - 1));
    p->q[2] = 0.4096 + (0.396 - 0.4096) * env + bounce * (h - 0.396);
    p->q[3] = cos(0.5 * pitch);
    p->q[5] = sin(0.5 * pitch);
    ref->pitch = (float)pitch;
    ref->left_load = (float)p->load;
    for (int side = 0; side < 2; ++side) {
        double sign = side ? -1 : 1;
        double *arm = p->q + 7 + 5 * side;
        double *leg = p->q + 17 + 6 * side;
        arm[0] = sign * (0.035 + env * 0.22) + 0.235 * cos(pi * t) * arms;
        arm[1] = -sign * 0.155;
        arm[3] = sign * (0.29 + 0.72 * env);
        leg[2] = -0.15;
        leg[3] = 0.30;
        leg[4] = -0.17;
    }
}

/* Track both sole poses with target foot pitch using damped 6-axis Jacobian. */
static double inverse_kinematics(const mjModel *m, mjData *d, struct pose *p)
{
    double worst = 0;
    mju_copy(d->qpos, p->q, NQ);
    for (int pass = 0; pass < 24; ++pass) {
        mj_fwdPosition(m, d);
        worst = 0;
        for (int side = 0; side < 2; ++side) {
            int site = sole[side];
            const double *r = d->site_xmat + 9 * site;
            double c = cos(p->foot_pitch[side]), s = sin(p->foot_pitch[side]);
            double rd[9] = {c, 0, s, 0, 1, 0, -s, 0, c};
            double err[6], jac[6 * NV], mat[36], rhs[6], change[6];
            mju_sub3(err, p->foot[side], d->site_xpos + 3 * site);
            err[3] = err[4] = err[5] = 0;
            for (int col = 0; col < 3; ++col) {
                double rc[3] = {r[col], r[3 + col], r[6 + col]};
                double dc[3] = {rd[col], rd[3 + col], rd[6 + col]};
                double cr[3];
                mju_cross(cr, rc, dc);
                err[3] += 0.5 * cr[0];
                err[4] += 0.5 * cr[1];
                err[5] += 0.5 * cr[2];
            }
            double en = mju_norm(err, 6);
            worst = fmax(worst, en);
            if (en < 1e-9) {
                continue;
            }
            mj_jacSite(m, d, jac, jac + 3 * NV, site);
            for (int a = 0; a < 6; ++a) {
                int j = axis[side * 6 + a];
                rhs[a] = 0;
                for (int b = 0; b < 6; ++b) {
                    int z = axis[side * 6 + b];
                    double v = (a == b) ? 1e-7 : 0;
                    for (int row = 0; row < 6; ++row) {
                        v += jac[row * NV + j] * jac[row * NV + z];
                    }
                    mat[6 * a + b] = v;
                }
                for (int row = 0; row < 6; ++row) {
                    rhs[a] += jac[row * NV + j] * err[row];
                }
            }
            mju_cholFactor(mat, 6, 1e-12);
            mju_cholSolve(change, mat, rhs, 6);
            for (int a = 0; a < 6; ++a) {
                int qi = 1 + axis[side * 6 + a];
                d->qpos[qi] += clip(change[a], -0.22, 0.22);
                if (a == 3 && d->qpos[qi] < 0.015) {
                    d->qpos[qi] = 0.015;
                }
            }
        }
        if (worst < 1e-9) {
            break;
        }
    }
    mju_copy(p->q, d->qpos, NQ);
    return worst;
}

/* Split the required ground wrench between the two scheduled contacts. */
static void inverse_dynamics(const mjModel *m, mjData *d, int i)
{
    struct pose *p = &path[i];
    struct hw_reference *ref = &reference[i];
    double prev[NV], next[NV], tau[NV], moment[3];
    mju_copy(d->qpos, p->q, NQ);
    mj_differentiatePos(m, prev, dt, path[i ? i - 1 : 0].q, p->q);
    mj_differentiatePos(m, next, dt, p->q, path[i < last ? i + 1 : last].q);
    for (int j = 0; j < NV; ++j) {
        d->qvel[j] = (prev[j] + next[j]) * 0.5;
        d->qacc[j] = (next[j] - prev[j]) / dt;
    }
    mj_fwdPosition(m, d);
    mj_comVel(m, d);
    mj_rne(m, d, 1, tau);
    mju_rotVecQuat(moment, tau + 3, p->q + 3);
    double body_weight = m->body_subtreemass[1] * -m->opt.gravity[2];
    p->error[0] = ((p->cop[0] - p->q[0]) * tau[2] + moment[1] + p->q[2] * tau[0]) / body_weight;
    p->error[1] = ((p->cop[1] - p->q[1]) * tau[2] - moment[0] + p->q[2] * tau[1]) / body_weight;
    double net[3] = {0};
    for (int side = 0; side < 2; ++side) {
        double lever[3], tmp[3];
        mju_sub3(lever, p->foot[side], p->q);
        mju_cross(tmp, lever, tau);
        mju_addToScl3(net, tmp, side ? 1 - p->load : p->load);
    }
    mju_subFrom3(moment, net);
    for (int side = 0; side < 2; ++side) {
        double jac[6 * NV];
        mj_jacSite(m, d, jac, jac + 3 * NV, sole[side]);
        double weight = side ? 1 - p->load : p->load;
        for (int j = 6; j < NV; ++j) {
            for (int r = 0; r < 3; ++r) {
                tau[j] -= weight * (jac[r * NV + j] * tau[r] +
                                    jac[(r + 3) * NV + j] * moment[r]);
            }
        }
    }
    for (int a = 0; a < HW_AXES; ++a) {
        int j = axis[a];
        ref->q[a] = (float)p->q[j + 1];
        ref->dq[a] = (float)d->qvel[j];
        ref->feedforward[a] = (float)(tau[j] + m->dof_armature[j] * d->qacc[j]);
    }
}

/* Invert the linear pendulum operator for an entire finite walk, including stops. */
static void correct_pelvis(int axis_index)
{
    double diagonal[HW_MAX_FRAMES], delta[HW_MAX_FRAMES];
    const double lambda = 0.45 / (9.81 * dt * dt);
    for (int i = 0; i <= last; ++i) {
        double denom = 1 + (i == 0 || i == last ? 1 : 2) * lambda;
        double b = path[i].error[axis_index];
        if (i > 0) {
            denom -= lambda * diagonal[i - 1];
            b += lambda * delta[i - 1];
        }
        diagonal[i] = lambda / denom;
        delta[i] = b / denom;
    }
    for (int i = last; i >= 0; --i) {
        if (i < last) {
            delta[i] += diagonal[i] * delta[i + 1];
        }
        path[i].q[axis_index] += delta[i] * 0.65;
    }
}

/* Cap walking pelvis height along the straight-leg compass arc while keeping standing straight. */
static void adjust_pelvis_z(const double z_nominal[HW_MAX_FRAMES])
{
    const double eps = 0.00048;
    double bounds[HW_MAX_FRAMES];
    for (int i = 0; i <= last; ++i) {
        struct pose *p = path + i;
        double z_lim = z_nominal[i];
        for (int side = 0; side < 2; ++side) {
            double axz[2];
            ankle_from_sole(p->foot[side][0], p->foot[side][2], p->foot_pitch[side], axz);
            double dx = p->q[0] - axz[0];
            double dy = (side ? -1 : 1) * p->q[1];
            double l_eff = 0.30925 - 0.06 * dx * dx;
            double rem = l_eff * l_eff - dx * dx;
            double z_side = axz[1] + sqrt(fmax(0.04, rem)) - (dy + 0.046) * dy / 0.85;
            double diff = (z_lim - z_side) / eps;
            double sm = diff > 20.0 ? z_side : (diff < -20.0 ? z_lim : z_lim - eps * log(1.0 + exp(diff)));
            z_lim = sm;
        }
        p->q[2] = z_lim;
        bounds[i] = z_lim + 0.00020;
    }
    for (int sm = 0; sm < 60; ++sm) {
        double tmp[HW_MAX_FRAMES];
        tmp[0] = path[0].q[2];
        tmp[last] = path[last].q[2];
        for (int i = 1; i < last; ++i) {
            tmp[i] = 0.25 * path[i - 1].q[2] + 0.50 * path[i].q[2] + 0.25 * path[i + 1].q[2];
        }
        for (int i = 1; i < last; ++i) {
            path[i].q[2] = tmp[i];
        }
    }
    /* Spread corrections in time to avoid impulses when the limiting leg changes. */
    for (int i = 0; i <= last; ++i) {
        double excess = path[i].q[2] - bounds[i];
        if (excess > 0) {
            for (int j = i - 36; j <= i + 36; ++j) {
                if (j >= 0 && j <= last) {
                    path[j].q[2] -= excess * exp(-(j-i) * (j-i) / 128.0);
                }
            }
        }
    }
}

int main(int argc, char **argv)
{
    if (argc != 4 || strlen(argv[3]) != 1 || argv[3][0] < '0' ||
        argv[3][0] >= '0' + HW_MOTIONS) {
        fprintf(stderr, "Usage: preview scene.xml reference.bin mode\n");
        return 2;
    }
    int mode = argv[3][0] - '0';
    int running = mode == HW_RUN || mode == HW_TRACK_RUN;
    timing = hw_schedule(mode);
    last = (int)timing.frames - 1;
    char error[1024];
    mjModel *m = mj_loadXML(argv[1], NULL, error, sizeof(error));
    if (!m || m->nq != NQ || m->nv != NV || m->nu != HW_AXES) {
        fprintf(stderr, "%s\n", m ? "Unexpected model topology" : error);
        return 1;
    }
    m->opt.disableflags |= mjDSBL_CONTACT | mjDSBL_CONSTRAINT;
    mjData *d = mj_makeData(m);
    sole[0] = mj_name2id(m, mjOBJ_SITE, "left_sole");
    sole[1] = mj_name2id(m, mjOBJ_SITE, "right_sole");
    if (sole[0] < 0 || sole[1] < 0) {
        return 1;
    }
    for (int j = 0; j < HW_AXES; ++j) {
        axis[j] = 6 + (j + 10) % HW_AXES;
    }
    static double z_nominal[HW_MAX_FRAMES];
    for (int i = 0; i <= last; ++i) {
        if (running) {
            running_targets(i);
        } else {
            targets(i);
        }
        z_nominal[i] = path[i].q[2];
        path[i].error[1] = path[i].cop[1];
        path[i].error[0] = path[i].cop[0] / 0.65;
    }
    correct_pelvis(0);
    correct_pelvis(1);
    adjust_pelvis_z(z_nominal);
    int passes = running ? 9 : 16;
    for (int pass = 0; pass < passes; ++pass) {
        double ik = 0, zmp = 0;
        int bad = 0;
        for (int i = 0; i <= last; ++i) {
            if (pass == 0 && i > 0) {
                memcpy(path[i].q + 17, path[i - 1].q + 17, 12 * sizeof(double));
            }
            double residual = inverse_kinematics(m, d, path + i);
            if (residual > ik) {
                ik = residual;
                bad = i;
            }
        }
        for (int i = 0; i <= last; ++i) {
            inverse_dynamics(m, d, i);
            zmp = fmax(zmp, mju_norm(path[i].error, 2));
        }
        printf("preview %d   max pose residual %.7f   normalized moment residual %.6f m\n", pass, ik, zmp);
        if (!isfinite(zmp) || ik > 0.002) {
            const struct pose *p = path + bad;
            fprintf(stderr, "IK frame %d: pelvis (%g %g %g) L=(%g %g %g p=%g) R=(%g %g %g p=%g)\n",
                    bad, p->q[0], p->q[1], p->q[2], p->foot[0][0], p->foot[0][1],
                    p->foot[0][2], p->foot_pitch[0], p->foot[1][0], p->foot[1][1],
                    p->foot[1][2], p->foot_pitch[1]);
            return 1;
        }
        if (pass < passes - 1) {
            correct_pelvis(0);
            correct_pelvis(1);
            if (pass < 7) {
                adjust_pelvis_z(z_nominal);
            }
        }
    }
    for (int i = 0; i <= last; ++i) {
        for (int a = 0; a < HW_AXES; ++a) {
            int j = m->dof_jntid[axis[a]];
            double q = reference[i].q[a];
            if (!isfinite(q) || !isfinite(reference[i].dq[a]) ||
                !isfinite(reference[i].feedforward[a]) ||
                (m->jnt_limited[j] && (q < m->jnt_range[2*j] - 1e-5 ||
                                      q > m->jnt_range[2*j + 1] + 1e-5))) {
                fprintf(stderr, "Unreachable reference at sample %d joint %d\n", i, a);
                return 1;
            }
        }
    }
    mj_deleteData(d);
    mj_deleteModel(m);
    FILE *out = fopen(argv[2], "wb");
    if (!out || fwrite(reference, sizeof(*reference), timing.frames, out) != timing.frames ||
        fclose(out)) {
        perror("reference");
        return 1;
    }
    return 0;
}
