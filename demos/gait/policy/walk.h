/* SPDX-License-Identifier: Apache-2.0 */
#ifndef ZLLM_GAIT_POLICY_H
#define ZLLM_GAIT_POLICY_H

#include <stddef.h>
#include <stdint.h>
#include "vision.h"

enum {
    HW_AXES = 22,
    HW_HZ = 250,
    HW_STAND = 2 * HW_HZ,
    HW_TRANSFER = 64,
    HW_WALK = 0,
    HW_RUN = 1,
    HW_TRACK_WALK = 2,
    HW_TRACK_RUN = 3,
    HW_AUTO = 4,
    HW_JUMP = 5,
    HW_STEP = 6,
    HW_ROLL = 7,
    HW_CIRCUIT = 8,
    HW_MOTIONS = 9,
    HW_TRACK_STEPS = 86,
    HW_TRACK_RUN_STEPS = 100,
    HW_WALK_TICKS = 110,
    HW_RUN_TICKS = 67,
    HW_LEAD = HW_STAND + HW_TRANSFER,
    HW_REST = HW_STAND + 2 * HW_TRANSFER + 4 * HW_HZ + 1,
    HW_LONG_WALK = HW_REST + (HW_TRACK_STEPS + 1) * HW_WALK_TICKS,
    HW_LONG_RUN = HW_REST + (HW_TRACK_RUN_STEPS + 1) * HW_RUN_TICKS,
    HW_AUTO_FRAMES = HW_LONG_WALK + HW_LONG_RUN,
    HW_JUMP_FRAMES = 8 * HW_HZ + 1,
    HW_STEP_FRAMES = 9 * HW_HZ + 1,
    HW_PUSH = 973,
    HW_ROLL_FRAMES = 12 * HW_HZ + 1,
    HW_MAX_FRAMES = HW_STEP_FRAMES + HW_AUTO_FRAMES + HW_JUMP_FRAMES + HW_ROLL_FRAMES,
};

#define HW_MOTION_API 1
#define HW_RANGE_API 1
#define HW_COMPASS_API 1
#define HW_VISION_API 1
#define HW_AUTO_API 1

struct hw_schedule {
    int ticks;
    int steps;
    uint32_t end;
    uint32_t frames;
};

static inline struct hw_schedule hw_schedule(unsigned int mode)
{
    if (mode == HW_AUTO) {
        return (struct hw_schedule){0, 0, HW_AUTO_FRAMES - 4 * HW_HZ, HW_AUTO_FRAMES};
    }
    if (mode == HW_CIRCUIT) {
        return (struct hw_schedule){0, 0, HW_MAX_FRAMES - 4 * HW_HZ, HW_MAX_FRAMES};
    }
    if (mode == HW_JUMP) {
        return (struct hw_schedule){0, 0, HW_STAND + 521, HW_JUMP_FRAMES};
    }
    if (mode == HW_STEP) {
        return (struct hw_schedule){0, 0, HW_STAND + 76 * 9, HW_STEP_FRAMES};
    }
    if (mode == HW_ROLL) {
        return (struct hw_schedule){0, 0, HW_STAND + 1395, HW_ROLL_FRAMES};
    }
    int run = mode == HW_RUN || mode == HW_TRACK_RUN;
    int ticks = run ? HW_RUN_TICKS : HW_WALK_TICKS;
    int steps = mode >= HW_TRACK_WALK ? (run ? HW_TRACK_RUN_STEPS : HW_TRACK_STEPS)
                                      : (run ? 32 : 28);
    uint32_t end = HW_STAND + 2 * HW_TRANSFER + (steps + 1) * ticks;
    return (struct hw_schedule){ticks, steps, end, end + 4 * HW_HZ + 1};
}

/* Joint order is left leg, right leg, left arm, right arm. All units are SI. */
struct hw_reference {
    float q[HW_AXES];
    float dq[HW_AXES];
    float feedforward[HW_AXES];
    float left_load;
    float pitch;
    float roll;
    float yaw;
};

struct hw_input {
    float q[HW_AXES];
    float dq[HW_AXES];
    float current[HW_AXES];
    float quat[4];
    float gyro[3];
    float accel[3];
    float voltage;
    uint32_t elapsed_us;
    uint16_t range_mm[4];
    uint32_t range_us;
};

struct hw_output {
    float q[HW_AXES];
    float dq[HW_AXES];
    float feedforward[HW_AXES];
};

enum hw_stage { HW_CRUISE, HW_BRAKE, HW_TRANSFER_LOAD, HW_FINISH, HW_ACTION };
enum hw_reason {
    HW_START, HW_OPEN, HW_NARROW, HW_INCLINE, HW_OBSTACLE, HW_STALE, HW_HOLD,
    HW_BRACED, HW_RISE
};

struct hw_motion_log {
    int32_t width_mm, filtered_mm, grade_mrad, active, request, stage, reason;
    uint32_t switches, sample;
    int32_t bearing_mrad, obstacle_mm;
};

struct hw_navigation {
    struct hw_motion_log report;
    uint32_t enabled, last_tick, local, since, image, open_us, caution_until;
    uint32_t change_tick, good, bad;
    float width, widest;
    uint32_t scan_us;
    int32_t height[2];
    uint32_t braced_since, push_at;
};

struct hw_state {
    uint32_t tick;
    uint32_t mode;
    float roll_i;
    float pitch_i;
    float yaw_i;
    float heading;
    float body_pitch;
    float pitch_rate;
    float roll_rate;
    float sole_grade;
    float grade;
    float leg_offset[2][3];
    uint32_t range_us;
    float near_grade, far_grade, preview_grade;
    float preview_offset;
    float stance_error;
    float toe_offset[2];
    float body_roll;
    float lateral_step;
    float held_roll[2];
    struct hw_view view;
    uint32_t clearance_until;
    uint32_t previous_frame_us;
    int32_t ridge_mm;
    float steer, clearance;
    struct hw_navigation nav;
};

void hw_set_corridor(struct hw_state *state, int32_t width_mm, int32_t bearing_mrad);
void hw_motion_report(const struct hw_state *state, struct hw_motion_log *report);
void hw_survey(struct hw_state *state, const struct hw_input *in, struct hw_output *out);
void hw_follow(struct hw_state *state, const struct hw_reference *plan,
               const struct hw_input *in, struct hw_output *out, uint32_t tick);
void hw_navigate(struct hw_state *state, const struct hw_reference *plan,
                 const struct hw_input *in, struct hw_output *out, uint32_t tick);
void hw_circuit(struct hw_state *state, const struct hw_reference *plan,
                const struct hw_input *in, struct hw_output *out, uint32_t tick);
void hw_set_view(struct hw_state *state, const struct hw_view *view);
uint32_t hw_set_mode(struct hw_state *state, uint32_t mode);
int hw_use_compass(uint32_t mode);
void hw_control(struct hw_state *state, const struct hw_reference *plan,
                const struct hw_input *input, struct hw_output *output);
void hw_servo(const struct hw_output *command, const double *q, const double *dq,
              double elapsed, double *torque);

#endif
