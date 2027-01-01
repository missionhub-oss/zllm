/* SPDX-License-Identifier: Apache-2.0 */
#include "body.h"
struct inertial {
    int parent;
    double mass, rotor;
    vec hinge, axis, center, sx, sy, sz;
};
#include "inertia.h"

/* The two oblique hip axes meet at the hip centre. The hinge direction B of
   the pitch joints is perpendicular to the foot length X and to both leg links. */
double leg(double q[6], vec foot, mat axes, int side)
{
    double sign = side ? -1. : 1.;
    const double h = .05586145, k = .7071067811865475;
    vec joint = {-h, .080 * sign, h};
    vec X = axes.x;
    vec A = sub(foot, apply(axes, (vec){.036, 0, -.050}));
    vec D = sub(A, joint);
    vec K = sub(D, mul(X, dot(X, D)));
    double inv = 1 / sqrt(fmax(1e-6, dot(K, K)));
    K = mul(K, inv);
    double t = clip(-.023 * sign * inv, -.99, .99);
    vec B = add(mul(cross(X, K), sqrt(1 - t * t)), mul(K, t));
    double st = (B.x + B.z) * k;
    double v = (B.z - B.x) * k, n = 1 / sqrt(fmax(1e-8, v * v + B.y * B.y));
    double sr = v * n, cr = B.y * n;
    q[0] = atan2(v, B.y);
    q[1] = asin(clip(st, -1., 1.));
    vec V = {cr * k, sr, -cr * k};
    vec U = cross(V, B);
    vec ex = mul(add(U, V), k), ez = mul(sub(U, V), k);
    double pitch = atan2(-dot(ez, X), dot(ex, X));
    q[5] = atan2(-dot(B, axes.z), dot(B, axes.y));
    vec hip = add(joint, mul(V, h / k));
    vec ankle = add(A, mul(cross(X, B), .05));
    vec diff = sub(ankle, hip);
    double x = dot(ex, diff), z = dot(ez, diff);
    const double a = .15, b = .16;
    double d = x * x + z * z;
    double ck = clip((d - a * a - b * b) / (2 * a * b), -.99, .99992);
    double sk = sqrt(1. - ck * ck);
    q[3] = atan2(sk, ck);
    q[2] = atan2(-x, -z) - atan2(b * sk, a + b * ck);
    q[4] = pitch - q[2] - q[3];
    return sqrt(d);
}

void place(struct body *b)
{
    struct aim *p = &b->goal;
    mat basis = euler(p->tilt);
    b->reach = 0;
    for (int i = 0; i < 2; ++i) {
        vec foot = reverse(basis, sub(p->foot[i], p->position));
        double reach = leg(b->q + 6 * i, foot, rel(basis, euler(p->angle[i])), i);
        b->reach = fmax(reach, b->reach);
        double sign = i ? -1. : 1.;
        double *arm = b->q + 12 + 5 * i;
        arm[0] = p->arm[i];
        arm[1] = -.155 * sign;
        arm[2] = 0;
        arm[3] = p->bend * sign;
        arm[4] = 0;
    }
}

void pose_all(const struct body *b, struct bones *S)
{
    struct aim const *p = &b->goal;
    mat world[23];
    vec base[23];
    world[0] = euler(p->tilt);
    base[0] = p->position;
    S->cog[0] = (pose){add(base[0], apply(world[0], links[0].center)), world[0]};
    for (int j = 1; j <= HW_AXES; j++) {
        const struct inertial *m = links + j;
        int h = m->parent;
        mat B = world[h];
        vec pos = add(base[h], apply(B, m->hinge));
        S->hinge[j - 1] = pos;
        S->axis[j - 1] = apply(B, m->axis);
        world[j] = product(B, rot(m->axis, b->q[j - 1]));
        base[j] = sub(pos, apply(world[j], m->hinge));
        S->cog[j] = (pose){add(base[j], apply(world[j], m->center)), world[j]};
    }
}
static vec accel(vec a, vec b, vec c, double idt2)
{
    return mul(add(sub(a, b), sub(c, b)), idt2);
}

void dynamics(struct body *b, const struct body *l, const struct body *r, const struct bones *P,
              const struct bones *L, const struct bones *R, double dt)
{
    double idt2 = 1 / (dt * dt);
    vec f[23], m[23];
    vec base = b->goal.position;
    for (int j = 0; j < 23; ++j) {
        const pose *p = P->cog + j, *u = L->cog + j, *v = R->cog + j;
        const struct inertial *w = links + j;
        vec a = accel(u->p, p->p, v->p, idt2);
        a.z += 9.81;
        f[j] = mul(a, w->mass);
        mat dd = {accel(u->r.x, p->r.x, v->r.x, idt2), accel(u->r.y, p->r.y, v->r.y, idt2),
                  accel(u->r.z, p->r.z, v->r.z, idt2)};
        vec angular = add(cross(p->r.x, apply(dd, w->sx)), cross(p->r.y, apply(dd, w->sy)));
        angular = add(angular, cross(p->r.z, apply(dd, w->sz)));
        m[j] = add(angular, cross(sub(p->p, base), f[j]));
    }
    for (int j = 22; j > 0; --j) {
        int h = links[j].parent;
        f[h] = add(f[h], f[j]);
        m[h] = add(m[h], m[j]);
    }
    double load = b->goal.load;
    vec cop = mix(b->goal.pressure[1], b->goal.pressure[0], load);
    vec excess = sub(m[0], cross(sub(cop, base), f[0]));
    b->force = f[0];
    b->moment = excess;
    b->error = (vec){excess.y / (mass * 9.81), -excess.x / (mass * 9.81), 0};
    for (int j = 0; j < 22; j++) {
        vec center = sub(P->hinge[j], base);
        vec moment = sub(m[j + 1], cross(center, f[j + 1]));
        if (j < 12) {
            int side = j / 6;
            vec projected = add(excess, cross(sub(b->goal.pressure[side], P->hinge[j]), f[0]));
            moment = sub(moment, mul(projected, side ? 1 - load : load));
        }
        double alpha = (l->q[j] + r->q[j] - 2 * b->q[j]) * idt2;
        b->tau[j] = dot(moment, P->axis[j]) + links[j + 1].rotor * alpha;
        b->dq[j] = (r->q[j] - l->q[j]) * (.5 / dt);
    }
}
