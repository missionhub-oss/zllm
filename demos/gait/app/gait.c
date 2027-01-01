/* SPDX-License-Identifier: Apache-2.0 */
#include <errno.h>
#include <string.h>
#include "gait.h"

#ifdef HW_MOTION_API
static const char *const motions[HW_MOTIONS] = {
    "walk", "run", "track_walk", "track_run",
#ifdef HW_AUTO_API
    "auto", "jump", "step", "roll", "circuit",
#endif
};

#ifndef HW_PLANNER_API
static uint32_t reference_offset(uint32_t motion)
{
    uint32_t offset = 0;
#ifdef HW_AUTO_API
    /* Shared subranges let the circuit reuse each physical reference exactly once. */
    static const uint32_t order[] = {
        HW_WALK, HW_RUN, HW_STEP, HW_TRACK_WALK, HW_TRACK_RUN, HW_JUMP, HW_ROLL
    };
    if (motion == HW_AUTO) {
        motion = HW_TRACK_WALK;
    } else if (motion == HW_CIRCUIT) {
        motion = HW_STEP;
    }
    for (size_t i = 0; i < sizeof(order) / sizeof(order[0]); ++i) {
        if (order[i] == motion) {
            break;
        }
        offset += hw_schedule(order[i]).frames;
    }
#else
    for (uint32_t i = 0; i < motion; ++i) {
        offset += hw_schedule(i).frames;
    }
#endif
    return offset;
}
#endif
#else
static const char *const motions[] = {"walk"};
#endif

int gait_select(struct gait_request *request, const char *motion, const char *camera)
{
    struct gait_request selected = {0};
    size_t n = sizeof(motions) / sizeof(motions[0]);
    while (selected.motion < n && strcmp(motion, motions[selected.motion])) {
        ++selected.motion;
    }
    if (selected.motion == n) {
        return -EINVAL;
    }
    if (!strcmp(camera, "assist")) {
        selected.camera = CAMERA_ASSIST;
    } else if (!strcmp(camera, "monitor")) {
        selected.camera = CAMERA_MONITOR;
    } else if (strcmp(camera, "off")) {
        return -EINVAL;
    }
#ifndef HW_VISION_API
    if (selected.camera != CAMERA_OFF) {
        return -ENOTSUP;
    }
#endif
    *request = selected;
    return 0;
}

uint32_t gait_reference_count(void)
{
#ifdef HW_PLANNER_API
    return 0;
#elif defined(HW_MOTION_API)
    return reference_offset(HW_MOTIONS);
#else
    return HW_FRAMES;
#endif
}

int gait_begin(struct gait_app *app, const struct gait_request *request,
               const struct hw_reference *references)
{
    if (request->motion >= sizeof(motions) / sizeof(motions[0]) ||
        (unsigned int)request->camera > CAMERA_ASSIST) {
        return -EINVAL;
    }
#ifdef HW_PLANNER_API
    (void)references;
    app->camera = request->camera;
    app->frames = hw_set_mode(&app->session,request->motion);
    hw_boot(&app->session);
#else
    *app = (struct gait_app){.camera = request->camera, .reference = references};
    struct hw_state *state = gait_state(app);
#ifdef HW_MOTION_API
    app->frames = hw_set_mode(state, request->motion);
    app->reference += reference_offset(request->motion);
#else
    (void)state;
    app->frames = HW_FRAMES;
#endif
#endif
#ifdef HW_COMPASS_API
    app->compass = hw_use_compass(request->motion);
#endif
    return 0;
}

void gait_step(struct gait_app *app, const struct hw_input *sample,
               const struct hw_view *view, struct hw_output *command)
{
#ifdef HW_VISION_API
    if (app->camera == CAMERA_ASSIST && view) {
        hw_set_view(gait_state(app), view);
    }
#else
    (void)view;
#endif
#ifdef HW_PLANNER_API
    hw_control(&app->session, sample, command);
#else
    hw_control(gait_state(app), app->reference, sample, command);
#endif
}
