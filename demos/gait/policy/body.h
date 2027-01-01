/* SPDX-License-Identifier: Apache-2.0 */
#ifndef GAIT_BODY_H
#define GAIT_BODY_H
#include <math.h>
#include <stdint.h>
#include <string.h>
#include "walk.h"

typedef struct {
    double x, y, z;
} vec;
typedef struct {
    vec x, y, z;
} mat;
typedef struct {
    vec p;
    mat r;
} pose;
static inline vec add(vec a, vec b)
{
    return (vec){a.x + b.x, a.y + b.y, a.z + b.z};
}
static inline vec sub(vec a, vec b)
{
    return (vec){a.x - b.x, a.y - b.y, a.z - b.z};
}
static inline vec mul(vec a, double s)
{
    return (vec){a.x * s, a.y * s, a.z * s};
}
static inline double dot(vec a, vec b)
{
    return a.x * b.x + a.y * b.y + a.z * b.z;
}
static inline vec cross(vec a, vec b)
{
    return (vec){a.y * b.z - a.z * b.y, a.z * b.x - a.x * b.z, a.x * b.y - a.y * b.x};
}
static inline vec apply(mat a, vec b)
{
    return add(add(mul(a.x, b.x), mul(a.y, b.y)), mul(a.z, b.z));
}
static inline vec reverse(mat a, vec b)
{
    return (vec){dot(a.x, b), dot(a.y, b), dot(a.z, b)};
}
static inline mat product(mat a, mat b)
{
    return (mat){apply(a, b.x), apply(a, b.y), apply(a, b.z)};
}
static inline mat rel(mat a, mat b)
{
    return (mat){reverse(a, b.x), reverse(a, b.y), reverse(a, b.z)};
}
static inline mat rot(vec a, double rad)
{
    double cs = cos(rad), sn = sin(rad), d = 1. - cs;
    return (mat){{cs + d * a.x * a.x, d * a.y * a.x + sn * a.z, d * a.z * a.x - sn * a.y},
                 {d * a.x * a.y - sn * a.z, cs + d * a.y * a.y, d * a.z * a.y + sn * a.x},
                 {d * a.x * a.z + sn * a.y, d * a.y * a.z - sn * a.x, cs + d * a.z * a.z}};
}
static inline mat euler(vec r)
{
    double a = cos(r.x), b = sin(r.x), c = cos(r.y), d = sin(r.y), e = cos(r.z), f = sin(r.z);
    return (mat){{e * c, f * c, -d},
                 {e * d * b - f * a, f * d * b + e * a, c * b},
                 {e * d * a + f * b, f * d * a - e * b, c * a}};
}
static inline double clip(double a, double lo, double hi)
{
    return a < lo ? lo : a > hi ? hi : a;
}
static inline double square(double a)
{
    return a * a;
}
static inline double smooth(double a)
{
    a = clip(a, 0, 1);
    return a * a * (3. - 2. * a);
}
static inline double quintic(double a)
{
    a = clip(a, 0, 1);
    return a * a * a * (10. + a * (6. * a - 15.));
}
static inline vec mix(vec a, vec b, double s)
{
    return add(mul(a, 1. - s), mul(b, s));
}
struct aim {
    vec position, tilt;
    vec foot[2], angle[2], pressure[2];
    double load, arm[2], bend;
};
struct body {
    struct aim goal;
    double q[HW_AXES], dq[HW_AXES], tau[HW_AXES];
    double reach;
    vec error, force, moment;
};
struct bones {
    pose cog[HW_AXES + 1];
    vec hinge[HW_AXES], axis[HW_AXES];
};
double leg(double q[6], vec a, mat axes, int side);
void place(struct body *b);
void pose_all(const struct body *b, struct bones *poses);
void dynamics(struct body *b, const struct body *l, const struct body *r, const struct bones *P,
              const struct bones *L, const struct bones *R, double dt);
#endif
