/* SPDX-License-Identifier: Apache-2.0 */
#ifndef GAIT_VISION_H
#define GAIT_VISION_H

#include <stdint.h>

enum {
    HW_WIDTH = 160, HW_HEIGHT = 120, HW_RGB_BYTES = HW_HEIGHT * HW_WIDTH * 3,
    HW_VIEW_TIMEOUT_US = 120000,
};
enum hw_surface { HW_UNKNOWN, HW_SMOOTH, HW_TEXTURED, HW_ROUGH };
enum hw_hazard { HW_CLEAR, HW_RIDGE, HW_BOUNDARY };

struct hw_view {
    uint32_t sequence;
    uint32_t captured_us;
    int32_t center_mm;
    int32_t direction_mrad;
    int32_t pairs;
    int32_t surface;
    int32_t hazard;
    int32_t range_mm;
    int32_t row;
    int32_t votes;
};

struct hw_input;
void hw_see(const uint8_t *pixels, const struct hw_input *sample, struct hw_view *view);
int32_t hw_corridor(const uint8_t *pixels, const struct hw_input *sample, int32_t *bearing);

#endif
