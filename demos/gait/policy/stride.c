/* SPDX-License-Identifier: Apache-2.0 */
#include <math.h>
#include <stdio.h>
#include <string.h>
#include "walk.h"

/* Joint angles, joint moments, left load fraction and torso pitch, roll, yaw. */
enum {
    AXES = 14, CHANNELS = 2 * AXES + 4, KNOTS = 25, EDGE = 40, PERIOD = 2 * HW_WALK_TICKS,
    CAPACITY = 2 * EDGE + HW_TRACK_STEPS * KNOTS,
};
typedef double knot[CHANNELS];
static knot cycle[3][KNOTS], launch[EDGE], brake[EDGE];
static knot path[CAPACITY], rate[CAPACITY];
static struct hw_reference plan[HW_MAX_FRAMES];

static void mirror(knot out, const knot in)
{
    static const int sign[] = {-1, -1, 1, 1, 1, -1};
    for (int b = 0; b < AXES * 2; b += AXES) {
        for (int i = 0; i < 12; i++) {
            out[b + i] = sign[i % 6] * in[b + (i + 6) % 12];
        }
        out[b + 12] = in[b + 13];
        out[b + 13] = in[b + 12];
    }
    out[28] = 1.0 - in[28];
    out[29] = in[29];
    out[30] = -in[30];
    out[31] = -in[31];
}

static void append(int first, int steps, int initial, int surface)
{
    for (int k = 0; k < steps; ++k) {
        for (int j = 0; j < KNOTS; ++j) {
            double *dest = path[first + k * KNOTS + j];
            if ((k + initial) % 2) {
                mirror(dest, cycle[surface][j]);
            } else {
                memcpy(dest, cycle[surface][j], sizeof(knot));
            }
        }
    }
}

/* Solve the clamped cubic spline equations on a uniform phase grid. */
static void derivatives(int n)
{
    double upper[CAPACITY] = {0};
    memset(rate, 0, n * sizeof(knot));
    for (int i = 1; i < n - 1; ++i) {
        double diagonal = 4.0 - upper[i - 1];
        upper[i] = 1.0 / diagonal;
        for (int j = 0; j < CHANNELS; ++j) {
            double rhs = 3.0 * (path[i + 1][j] - path[i - 1][j]);
            rate[i][j] = (rhs - rate[i - 1][j]) / diagonal;
        }
    }
    for (int i = n - 2; i > 0; --i) {
        for (int j = 0; j < CHANNELS; ++j) {
            rate[i][j] -= upper[i] * rate[i + 1][j];
        }
    }
}

static void sample(double t, int n, double *value, double *velocity, double rate_scale)
{
    if (t <= 0.0 || t >= n - 1) {
        memcpy(value, path[t <= 0.0 ? 0 : n - 1], sizeof(knot));
        memset(velocity, 0, AXES * sizeof(double));
        return;
    }
    int k = (int)t;
    double f = t - k;
    for (int j = 0; j < CHANNELS; ++j) {
        double delta = path[k + 1][j] - path[k][j];
        double a = rate[k][j], b = rate[k + 1][j];
        double c = a + b - 2.0 * delta, d = delta - a - c;
        value[j] = path[k][j] + f * (a + f * (d + f * c));
        if (j < AXES) {
            velocity[j] = (a + f * (2.0 * d + f * 3.0 * c)) * rate_scale * HW_HZ / HW_WALK_TICKS;
        }
    }
}

static void decode(struct hw_reference *r, const knot value, const double *velocity, int offset)
{
    *r = (struct hw_reference){0};
    for (int i = 0; i < AXES; i++) {
        int j = i == 13 ? 17 : i;
        int sign = i == 12 ? -1 : 1;
        r->q[j] = (float)(sign * value[i]);
        r->dq[j] = (float)(sign * velocity[i]);
        r->feedforward[j] = (float)(sign * value[AXES + i]);
    }
    if (!offset) {
        r->q[13] = -0.155f;
        r->q[18] = 0.155f;
        r->q[15] = 0.29f;
        r->q[20] = -0.29f;
    }
    r->left_load = (float)(offset ? value[28] : fmin(1.0, fmax(0.0, value[28])));
    r->pitch = (float)value[29];
    r->roll = (float)value[30];
    r->yaw = (float)value[31];
}

static int save(const char *file, int n)
{
    FILE *f = fopen(file, "wb");
    if (!f) {
        return 1;
    }
    size_t count = fwrite(plan, sizeof(*plan), n, f);
    return fclose(f) != 0 || count != (size_t)n;
}

static int walk(const char *file, unsigned int mode)
{
    struct hw_schedule schedule = hw_schedule(mode);
    int n = EDGE - 1 + (schedule.steps - 1) * KNOTS;
    if (schedule.steps % 2 || n + EDGE > CAPACITY || schedule.frames > HW_MAX_FRAMES) {
        return 1;
    }
    memcpy(path, launch, (EDGE - 1) * sizeof(knot));
    append(EDGE - 1, schedule.steps - 1, 1, 0);
    memcpy(path + n, brake, sizeof(brake));
    n += EDGE;
    derivatives(n);
    for (uint32_t i = 0; i < schedule.frames; ++i) {
        int tick = (int)i - HW_STAND - HW_TRANSFER;
        double phase = (double)tick * KNOTS / schedule.ticks + EDGE - 1 - KNOTS;
        knot value;
        double velocity[AXES];
        sample(phase, n, value, velocity, KNOTS);
        decode(plan + i, value, velocity, 0);
    }
    return save(file, schedule.frames);
}

static int grades(const char *file)
{
    /* Use the middle cycle, separated from both clamped ends by two periods. */
    enum { N = KNOTS * 10 };
    knot flat[PERIOD];
    double speed[PERIOD][AXES];
    for (int surface = 0; surface < 3; ++surface) {
        append(0, 10, 0, surface);
        derivatives(N);
        for (int i = 0; i < PERIOD; ++i) {
            double phase = 4 * KNOTS + (double)i * KNOTS / HW_WALK_TICKS;
            knot value;
            double velocity[AXES];
            sample(phase, N, value, velocity, KNOTS);
            if (!surface) {
                memcpy(flat[i], value, sizeof(knot));
                memcpy(speed[i], velocity, sizeof(velocity));
                continue;
            }
            for (int j = 0; j < CHANNELS; ++j) {
                value[j] -= flat[i][j];
            }
            for (int j = 0; j < AXES; ++j) {
                velocity[j] -= speed[i][j];
            }
            decode(plan + (surface - 1) * PERIOD + i, value, velocity, 1);
        }
    }
    return save(file, 2 * PERIOD);
}

static int cross_bar(const char *source, const char *dest)
{
    enum { POINTS = 77, INTERVAL = 9 };
    FILE *fp = fopen(source, "rb");
    if (!fp) {
        return 1;
    }
    int ok = fread(path, sizeof(knot), POINTS, fp) == POINTS && fgetc(fp) == EOF;
    if (fclose(fp) || !ok) {
        return 1;
    }
    derivatives(POINTS);
    struct hw_schedule schedule = hw_schedule(HW_STEP);
    for (uint32_t i = 0; i < schedule.frames; ++i) {
        knot value;
        double velocity[AXES];
        double t = ((int)i - HW_STAND) / (double)INTERVAL;
        sample(t, POINTS, value, velocity, (double)HW_WALK_TICKS / INTERVAL);
        decode(plan + i, value, velocity, 0);
    }
    return save(dest, schedule.frames);
}

int main(int argc, char **argv)
{
    if (argc == 4 && !strcmp(argv[1], "step")) {
        return cross_bar(argv[2], argv[3]);
    }
    if (argc != 5) {
        fprintf(stderr, "Usage: stride knots.bin short.bin long.bin grades.bin\n");
        return 2;
    }
    FILE *fp = fopen(argv[1], "rb");
    if (!fp) {
        perror(argv[1]);
        return 1;
    }
    int ok = fread(cycle, sizeof(cycle), 1, fp) == 1 &&
             fread(launch, sizeof(launch), 1, fp) == 1 &&
             fread(brake, sizeof(brake), 1, fp) == 1 && fgetc(fp) == EOF && !ferror(fp);
    if (fclose(fp) || !ok) {
        fprintf(stderr, "Invalid walk profile\n");
        return 1;
    }
    return walk(argv[2], HW_WALK) || walk(argv[3], HW_TRACK_WALK) || grades(argv[4]);
}
