/* SPDX-License-Identifier: Apache-2.0 */
#ifndef GAIT_BENCH_STAGES_H
#define GAIT_BENCH_STAGES_H

#include "walk.h"

void process_road(const uint8_t *rgb, const struct hw_input *sample, struct hw_view *view);
void process_obstacles(const uint8_t *rgb, const struct hw_input *sample, struct hw_view *view);

#endif
