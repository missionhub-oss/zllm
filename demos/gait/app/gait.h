/* SPDX-License-Identifier: Apache-2.0 */
#ifndef ZLLM_GAIT_APP_H
#define ZLLM_GAIT_APP_H

#include "walk.h"

enum camera_mode { CAMERA_OFF, CAMERA_MONITOR, CAMERA_ASSIST };

struct gait_request {
    uint32_t motion;
    enum camera_mode camera;
};

struct gait_app {
    struct hw_state state;
    const struct hw_reference *reference;
    uint32_t frames;
    int compass;
    enum camera_mode camera;
};

struct hw_view;
int gait_select(struct gait_request *request, const char *motion, const char *camera);
uint32_t gait_reference_count(void);
int gait_begin(struct gait_app *app, const struct gait_request *request,
               const struct hw_reference *references);
void gait_step(struct gait_app *app, const struct hw_input *sample,
               const struct hw_view *view, struct hw_output *command);

#endif
