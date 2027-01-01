/* SPDX-License-Identifier: Apache-2.0 */
#ifndef GAIT_PLANNER_H
#define GAIT_PLANNER_H

#include "engine.h"

int planner_start(struct engine *engine);
void planner_wake(struct engine *engine);
bool planner_missed(struct engine *engine, uint32_t tick);
void planner_report(void);
#endif
