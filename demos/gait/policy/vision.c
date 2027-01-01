/* SPDX-License-Identifier: Apache-2.0 */
#include <math.h>
#include <stdlib.h>
#include "walk.h"

struct pose {
    float cp, sp, cr, sr, height;
};

struct point {
    float x, y;
};

/* Use the inertial vertical and the near range beams at the time of exposure. */
static struct pose level(const struct hw_input *in)
{
    const float *q = in->quat;
    float sx = 2.0f * (q[0] * q[1] + q[2] * q[3]);
    float cx = 1.0f - 2.0f * (q[1] * q[1] + q[2] * q[2]);
    float cp = fmaxf(0.5f, sqrtf(sx * sx + cx * cx));
    float sp = 2.0f * (q[0] * q[2] - q[1] * q[3]);
    float height = 0.39f;
    if (in->range_us && in->elapsed_us - in->range_us < 30000) {
        float a = 0.001f * in->range_mm[0] * (0.997564f * cx - 0.069756f * sp);
        float b = 0.001f * in->range_mm[1] * (0.987688f * cx + 0.156434f * sp);
        float hip = (fabsf(a - b) < 0.035f ? 0.75f * a + 0.25f * b : b)
                    - 0.18f * cx + 0.105f * sp;
        if (hip > 0.32f && hip < 0.46f) {
            height = hip;
        }
    }
    return (struct pose){cp, sp, cx / cp, sx / cp, height + 0.389f * cx - 0.076f * sp};
}

/* Calibrated pinhole, 70 degree vertical field, 38 degree mounting pitch. */
static struct point ground(struct pose a, int col, int row)
{
    float u = (79.5f - col) / 85.68888f;
    float v = (59.5f - row) / 85.68888f;
    float forward = 0.788011f + v * 0.615661f;
    float up = -0.615661f + v * 0.788011f;
    float vertical = a.cr * up + a.sr * u;
    float depth = a.height / fmaxf(0.10f, a.sp * forward - a.cp * vertical);
    return (struct point){
        0.076f * a.cp + 0.389f * a.sp * a.cr + depth * (a.cp * forward + a.sp * vertical),
        -0.389f * a.sr + depth * (a.cr * u - a.sr * up),
    };
}

static int brightness(const uint8_t *p)
{
    return p[0] + p[1] + p[2];
}

static int contrast(const uint8_t *a, const uint8_t *b)
{
    int r = a[0] - b[0], g = a[1] - b[1], blue = a[2] - b[2];
    return abs(r) + abs(g) + abs(blue) + abs(r - g) + abs(blue - g);
}

/* Search from the periphery for an abrupt change relative to the local background. */
static int edge(const uint8_t *line, int col, int step)
{
    for (int i = 2; i < HW_WIDTH / 2 - 4; i += 2) {
        int x = col + step * i;
        const uint8_t *p = line + 3 * x;
        const uint8_t *q = p - 6 * step;
        int score = contrast(p, q);
        if (score > 36 + (brightness(p) + brightness(q)) / 12) {
            int prev = contrast(p - 3 * step, q);
            return prev * 2 >= score ? x - step : x;
        }
    }
    return -1;
}

/* Fit the centre of the corridor without assuming a lane width or paint colour. */
static void lane(const uint8_t *rgb, struct pose a, struct hw_view *view)
{
    struct point mid[16];
    int count = 0;
    for (int row = 16; row <= 76; row += 4) {
        const uint8_t *line = rgb + row * HW_WIDTH * 3;
        int l = edge(line, 0, 1), r = edge(line, HW_WIDTH - 1, -1);
        if (l < 0 || r < 0 || r - l < 36) {
            continue;
        }
        struct point left = ground(a, l, row), right = ground(a, r, row);
        float width = left.y - right.y;
        if (width < 0.90f || width > 2.85f) {
            continue;
        }
        mid[count++] = (struct point){0.5f * (left.x + right.x), 0.5f * (left.y + right.y)};
    }
    if (count < 5) {
        return;
    }
    float best = 0, intercept = 0, gradient = 0;
    for (int i = 0; i < count / 2; i += 2) {
        for (int j = count - 1; j >= count / 2; j -= 2) {
            float span = mid[i].x - mid[j].x;
            if (span < 0.42f) {
                continue;
            }
            float slope = (mid[i].y - mid[j].y) / span;
            float offset = mid[i].y - slope * mid[i].x;
            if (fabsf(slope) > 0.45f || fabsf(offset) > 0.75f) {
                continue;
            }
            float support = 0;
            for (int k = 0; k < count; ++k) {
                float e = mid[k].y - offset - slope * mid[k].x;
                support += fmaxf(0, 0.055f - fabsf(e));
            }
            if (support > best) {
                gradient = slope;
                intercept = offset;
                best = support;
            }
        }
    }
    if (!best) {
        return;
    }
    float x = 0, y = 0, xx = 0, xy = 0;
    int n = 0;
    for (int i = 0; i < count; ++i) {
        float u = mid[i].x, v = mid[i].y;
        if (fabsf(v - intercept - gradient * u) < 0.047f) {
            x += u;
            y += v;
            xx += u * u;
            xy += u * v;
            ++n;
        }
    }
    float spread = n * xx - x * x;
    if (n >= 5 && spread > 0.015f * n * n) {
        float slope = (n * xy - x * y) / spread;
        float offset = (y - x * slope) / n;
        view->pairs = n;
        view->center_mm = (int32_t)roundf(1000.0f * offset);
        view->direction_mrad = (int32_t)roundf(1000.0f * slope);
    }
}

/* Search outwards for bright ground borders before the tops of rails and walls. */
static void insert(float values[], int n, float value)
{
    while (n && values[n-1] > value) {
        values[n] = values[n-1];
        --n;
    }
    values[n] = value;
}

int32_t hw_corridor(const uint8_t *rgb, const struct hw_input *sample, int32_t *bearing)
{
    struct pose pose = level(sample);
    float widths[13], slopes[13], single[13];
    int count = 0, partial = 0;
    *bearing = 0;
    for (int row = 20; row <= 68; row += 4) {
        const uint8_t *line = rgb + row * HW_WIDTH * 3;
        int edge_col[2] = {0};
        for (int side = 0; side < 2; ++side) {
            int step = side ? 1 : -1;
            int best = 0;
            for (int i = 16; i <= 75; ++i) {
                int col = HW_WIDTH / 2 + i * step;
                const uint8_t *p = line + 3 * col;
                int level = brightness(p);
                if (level <= 380) {
                    continue;
                }
                int rise = level - brightness(p - 12 * step);
                if (rise <= 73) {
                    continue;
                }
                int fall = level - brightness(p + 12 * step);
                int score = rise + (fall > 0 ? 2 * fall : 0);
                if (score > best) {
                    edge_col[side] = col;
                    best = score;
                }
                if (rise > 100 && fall > 90) {
                    break;
                }
            }
        }
        if (!edge_col[0] || !edge_col[1]) {
            /* Guide away from the visible edge without inferring a safe running width. */
            if (edge_col[0] || edge_col[1]) {
                int side = edge_col[0] ? 0 : 1;
                struct point edge = ground(pose, edge_col[side], row);
                float aim = (edge.y + (side ? 0.90f : -0.90f)) / fmaxf(0.6f,edge.x);
                insert(single, partial++, aim);
            }
            continue;
        }
        struct point left = ground(pose, edge_col[0], row);
        struct point right = ground(pose, edge_col[1], row);
        float w = left.y - right.y;
        if (w < 0.90f || w > 2.70f) {
            continue;
        }
        insert(widths, count, w);
        insert(slopes, count, (left.y + right.y) / fmaxf(1.0f, left.x + right.x));
        ++count;
    }
    if (count < 3) {
        if (partial >= 4) {
            *bearing = (int32_t)roundf(1000.0f * atanf(single[partial / 2]));
        }
        return 0;
    }
    *bearing = (int32_t)roundf(1000.0f * atanf(slopes[count/2]));
    return (int32_t)roundf(1000.0f * widths[count/2]);
}

/* A narrow ridge has two opposing edges with similar neighbours on both sides.
 * A single edge only indicates a boundary. Neither observation gives height. */
static void hazards(const uint8_t *rgb, struct pose a, struct hw_view *view)
{
    const int stride = HW_WIDTH * 3;
    int boundary = 0;
    for (int row = 114; row >= 36; --row) {
        const uint8_t *line = rgb + row * stride;
        int ridge = 0, change = 0;
        for (int col = 68; col <= 92; col += 4) {
            const uint8_t *p = line + 3 * col;
            const uint8_t *above = p - 3 * stride, *below = p + 3 * stride;
            int bg = contrast(above, below);
            int limit = 45 + (brightness(above) + brightness(below)) / 9;
            change += bg > limit;
            ridge += bg < limit / 2 && contrast(p, above) > limit + bg;
        }
        if (ridge >= 4) {
            int variation = 0;
            for (int col = 68; col <= 92; col += 4) {
                const uint8_t *p = line + col * 3;
                variation += contrast(p, p + 9) > 210;
                variation += contrast(p - 3 * stride, p - 3 * stride + 9) > 210;
                variation += contrast(p + 3 * stride, p + 3 * stride + 9) > 210;
            }
            if (variation > 3) {
                continue;
            }
            view->hazard = HW_RIDGE;
            view->row = row;
            break;
        }
        if (!boundary && change >= 6) {
            boundary = row;
        }
    }
    if (!view->row && boundary) {
        view->hazard = HW_BOUNDARY;
        view->row = boundary;
    }
    if (view->row) {
        view->range_mm = (int32_t)roundf(1000.0f * ground(a, 80, view->row).x);
    }
}

static void surface(const uint8_t *rgb, struct hw_view *view)
{
    int texture = 0, valid = 0;
    for (int row = 76; row <= 104; row += 4) {
        const uint8_t *line = rgb + row * HW_WIDTH * 3;
        for (int col = 56; col <= 104; col += 4) {
            const uint8_t *p = line + col * 3;
            int light = brightness(p);
            if (light > 36 && light < 735) {
                texture += contrast(p, p + 6) > 16 + light / 16;
                ++valid;
            }
        }
    }
    if (valid >= 70) {
        view->votes = texture;
        view->surface = texture * 3 > valid ? HW_ROUGH :
                        (texture * 9 > valid ? HW_TEXTURED : HW_SMOOTH);
    }
}

void hw_see(const uint8_t *pixels, const struct hw_input *sample, struct hw_view *view)
{
    struct pose a = level(sample);
    *view = (struct hw_view){.sequence = view->sequence, .captured_us = view->captured_us};
    lane(pixels, a, view);
    hazards(pixels, a, view);
    surface(pixels, view);
}
