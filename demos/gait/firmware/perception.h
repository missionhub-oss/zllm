/* SPDX-License-Identifier: Apache-2.0 */
#ifndef GAIT_PERCEPTION_H
#define GAIT_PERCEPTION_H

#include "link.h"

int perception_start(int survey);
bool perception_busy(void);
bool perception_pending(void);
void perception_sample(const struct hw_input *input, struct camera_log *log);

#endif
