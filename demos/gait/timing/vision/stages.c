/* SPDX-License-Identifier: Apache-2.0 */
#include "stages.h"
/* Expose the private stages only in this measurement firmware. */
#include "vision.c"

void process_road(const uint8_t *rgb, const struct hw_input *sample, struct hw_view *view)
{
    lane(rgb, level(sample), view);
    surface(rgb, view);
}

void process_obstacles(const uint8_t *rgb, const struct hw_input *sample, struct hw_view *view)
{
    hazards(rgb, level(sample), view);
}
