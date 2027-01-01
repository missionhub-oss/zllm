/* SPDX-License-Identifier: Apache-2.0 */
#include <math.h>
#include <stdio.h>
#include <string.h>
#include "walk.h"

/* Symmetric joint targets in degrees. Time is measured in control periods. */
struct key {
    double tick;
    double hip, knee, ankle, shoulder, elbow, spread, yaw;
};

#define POINTS(curve) (curve), (int)(sizeof(curve) / sizeof((curve)[0]))

static const struct key jump[] = {
    {.tick = 0},
    {.tick = 14},
    {124, -59.64, 88, -41.36, -2, 24, -8.88, 0},
    {138, -59.64, 88, -41.36, -2, 24, -8.88, 0},
    {168, -16.85, 7, 15, 50, 15, -8.88, 0},
    {192, -58.10, 82, -36.90, 43.5, 32, -8.88, 0},
    {259, -46, 63, -24, 49, 50, -8.88, 0},
    {297, -46, 63, -24, 49, 50, -8.88, 0},
    {.tick = 500},
    {.tick = 521},
};

/* Legs tuck while the forearms reach around the camera housing. */
static const struct key tuck[] = {
    {.tick = 0},
    {.tick = 9},
    {135, -28, 97.07, 6.76, 0, 0, 0, 0},
    {187.18, -100.78, 1, -19.09, 0, 0, 0, 0},
    {262.49, -102.19, 114.65, 12.54, 0, 0, 0, 0},
    {338, -107, 78, -3, 0, 0, 0, 0},
    {390, -84, 58, 0, 0, 0, 0, 0},
};

static const struct key brace[] = {
    {.tick = 0},
    {.tick = 9},
    {145.86, 0, 0, 0, 81.6, 56.94, 60.43, -10.67},
    {231.86, 0, 0, 0, 44.21, 58.33, 74, -42.84},
    {307, 0, 0, 0, 55.72, 81.71, 74, -36.11},
    {359.15, 0, 0, 0, 62.02, 89, 74, 3.66},
};

enum { INVERT = 307, PLANT = 719 };
static const struct key support[] = {
    {.tick = INVERT},
    {368.89, -107, 78, -3, 89, 89, 74, 44},
    {446.42, -84, 58, 0, 43, 65, -8.88, 0},
    {483.42, -107.29, 66.93, 10, 40.66, 89, 8.11, 0},
    {PLANT, -107.29, 66.93, 10, 40.66, 89, 8.11, 0},
};

/* Transfer load onto the toes before extending the hips. */
static const struct key recover[] = {
    {PLANT, -107.29, 66.93, 10, 40.66, 89, 8.11, 0},
    {724, -107.29, 66.93, 10, 40.66, 89, 8.11, 0},
    {846, -100.36, 26.42, -.97, 75.15, 43.81, -4.81, 0},
    {HW_PUSH, -100.36, 26.42, -.97, 75.15, 43.81, -4.81, 0},
    {1025.92, -101.72, 1, -44, 89, 68.78, -7.76, 0},
    {1084.99, -108, 4, 29.46, 87.55, 66.77, -4.30, 0},
    {1102.99, -61, 77, -30, 41, 24, -8.88, 0},
    {1164.99, -61, 77, -30, 41, 24, -8.88, 0},
    {.tick = 1374.99},
    {.tick = 1394.99},
};

static double position(const struct key *k, int axis, float home)
{
    if (k->knee == 0 && k->hip == 0 && k->elbow == 0) {
        return home;
    }
    const double rad = 3.141592653589793 / 180.0;
    if (axis < 12) {
        switch (axis % 6) {
        case 2:
            return rad * k->hip;
        case 3:
            return rad * k->knee;
        case 4:
            return rad * k->ankle;
        default:
            return home;
        }
    }
    double sign = axis < 17 ? 1 : -1;
    switch ((axis - 12) % 5) {
    case 0:
        return -sign * rad * k->shoulder;
    case 1:
        return sign * rad * k->spread;
    case 2:
        return sign * rad * k->yaw;
    case 3:
        return sign * rad * k->elbow;
    default:
        return home;
    }
}

/* Monotone Hermite slopes prevent overshoot at a reversal or a held pose. */
static double slope(const struct key *k, int j, float home)
{
    double value = position(k, j, home);
    double h0 = k->tick - k[-1].tick, h1 = k[1].tick - k->tick;
    double a = (value - position(k - 1, j, home)) / h0;
    double b = (position(k + 1, j, home) - value) / h1;
    if (a * b <= 0.0) {
        return 0;
    }
    double w0 = 2 * h1 + h0, w1 = h1 + 2 * h0;
    return (w0 + w1) / (w0 / a + w1 / b);
}

static void sample(const struct key *keys, int count, const struct hw_reference *home, int tick,
                   struct hw_reference *out, int first, int end)
{
    if (tick < keys[0].tick || tick >= keys[count - 1].tick) {
        return;
    }
    int i = 0;
    while (keys[i + 1].tick < tick) {
        ++i;
    }
    const struct key *k = keys + i;
    double h = k[1].tick - k->tick;
    double s = (tick - k->tick) / h;
    for (int j = first; j < end; ++j) {
        float zero = home->q[j];
        double a = position(k, j, zero), b = position(k + 1, j, zero);
        double u = i ? h * slope(k, j, zero) : h * home->dq[j] / HW_HZ;
        double v = i + 2 < count ? h * slope(k + 1, j, zero) : 0;
        double c = u + v - 2 * (b - a), d = b - a - u - c;
        out->q[j] = (float)(a + s * (u + s * (d + s * c)));
        out->dq[j] = (float)((u + s * (2 * d + s * 3 * c)) * HW_HZ / h);
    }
}

/* Shift momentum towards the forearms before the base leaves the floor. */
static void tuck_impulse(struct hw_reference *out, int tick, int axis, double peak, double end,
                         const double degrees[4])
{
    if (tick <= 147 || tick >= end) {
        return;
    }
    double duration = tick < peak ? peak - 147 : peak - end;
    double phase = (tick - (tick < peak ? 147 : end)) / duration;
    double f = phase * phase * (3.0 - 2.0 * phase);
    double df = 6.0 * HW_HZ * phase * (1 - phase) / duration;
    for (int j = 0; j < 4; ++j) {
        for (int side = 0; side < 2; ++side) {
            int k = axis + j + side * (axis < 12 ? 6 : 5);
            double delta = degrees[j] * (3.141592653589793 / 180);
            if (side && axis >= 12) {
                delta = -delta;
            }
            out->q[k] = (float)(out->q[k] + f * delta);
            out->dq[k] = (float)(out->dq[k] + df * delta);
        }
    }
}

static int generate(const char *name, int mode, const struct hw_reference *home)
{
    FILE *dest = fopen(name, "wb");
    if (!dest) {
        return 1;
    }
    struct hw_reference rest = *home;
    memset(rest.dq, 0, sizeof(rest.dq));
    struct hw_reference join = rest;
    sample(POINTS(tuck), &rest, INVERT, &join, 0, 12);
    sample(POINTS(brace), &rest, INVERT, &join, 12, HW_AXES);
    for (uint32_t i = 0; i < hw_schedule(mode).frames; ++i) {
        struct hw_reference target = rest;
        int tick = (int)i - HW_STAND;
        if (tick >= 0) {
            if (mode == HW_JUMP) {
                sample(POINTS(jump), &rest, tick, &target, 0, HW_AXES);
            } else if (tick < INVERT) {
                sample(POINTS(tuck), &rest, tick, &target, 0, 12);
                sample(POINTS(brace), &rest, tick, &target, 12, HW_AXES);
                tuck_impulse(&target, tick, 2, 168, 296.51, (double[]){-4, 15, -16, 0});
                tuck_impulse(&target, tick, 12, 235, 303, (double[]){-4.84, 0, .64, -5});
            } else if (tick < PLANT) {
                sample(POINTS(support), &join, tick, &target, 0, HW_AXES);
            } else {
                sample(POINTS(recover), &rest, tick, &target, 0, HW_AXES);
            }
        }
        if (fwrite(&target, sizeof(target), 1, dest) != 1) {
            fclose(dest);
            return 1;
        }
    }
    return fclose(dest) != 0;
}

int main(int argc, char **argv)
{
    if (argc != 4) {
        fprintf(stderr, "Usage: actions standing.bin jump.bin roll.bin\n");
        return 2;
    }
    struct hw_reference home;
    FILE *source = fopen(argv[1], "rb");
    if (!source) {
        return 1;
    }
    size_t got = fread(&home, sizeof(home), 1, source);
    if (fclose(source) || !got) {
        return 1;
    }
    return generate(argv[2], HW_JUMP, &home) || generate(argv[3], HW_ROLL, &home);
}
