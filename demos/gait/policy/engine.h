/* SPDX-License-Identifier: Apache-2.0 */
#ifndef GAIT_ENGINE_H
#define GAIT_ENGINE_H
#include "body.h"
enum {
    PERIOD = 5,
    CHUNK = 21,
    GUARD = 36,
    POINTS = GUARD * 2 + CHUNK + 1,
    BLEND = 10,
    STEP_HISTORY = 32,
};
enum plan_stage { PLAN_IDLE, PLAN_QUEUED, PLAN_BUSY, PLAN_READY };

struct stride {
    double start, span, x, jog;
};
struct course {
    struct stride foot[STEP_HISTORY];
    int count, stop;
    double distance, finish, launch, clearance, lean;
};
static inline const struct stride *stride_at(const struct course *c, int n)
{
    return &c->foot[n % STEP_HISTORY];
}
struct goal {
    double walking_speed, running_speed, distance;
    double width, heel, toe, early, late, raise, height, bob, head, sway, turn, arms, cop, travel,
        lateral, edge;
    double duration, run_period, duty, reach, gain, stage;
    double swing_peak;
    double upslope, downslope, rays, trim, bank, tip, fraction;
    double long_gain, capture, toe_bias, ankle_up, hip_up, assist, running_grade, rise, floor,
        launch;
    double pressure, correct_dx, correct_v;
    double step_span, step_padding, step_lift, step_margin, step_height, step_transfer, step_cop;
    double step_slope, step_dip, step_wide, step_lean, step_roll;
    double twist_rate, step_mid, step_latch, step_hike, step_elevate, step_ramp, step_height_shift,
        step_rear, step_tilt;
    double jump, compression, lean_back, bend_ratio, launch_speed, toe_lever, arm_reach, extension,
        drive_hip;
    double release, follow, tuck_speed, landing, landing_ratio, landing_lean, landing_arm, settle,
        restore, gather, j_feedback;
    double rock, rock_fraction, rock_foot, rock_rate, rock_guard, rock_elbow, rock_splay,
        rock_align;
    double fall, pike_knee, pike_leg, pike_foot, pike_rate;
    double fold, fold_knee, fold_rate, brace_arm, brace_yaw, brace_bend, brace_spread, brace_from,
        brace_to;
    double apex, apex_knee, apex_arm, apex_rate, apex_elbow, flip, flip_rate, flip_knee, flip_arm,
        flip_yaw;
    double platform, platform_hip, palm, palm_bend, palm_clear, load_rate;
    double push_hip, push_foot, press, press_flex, press_rate, drive_toe, sweep_hip, sweep_bend,
        sweep_roll, sweep_rate;
    double shift_off, catch_rate, catch_flex, cushion, catch_lean, hand_catch, hand_fold,
        stand_rate, stand_on;
    double launch_angle, press_end, roll_speed;
    double recovery_p, recovery_d, recovery_hip, recovery_offset, recovery_speed, recovery_on;
};
struct block {
    int start;
    struct hw_reference refs[CHUNK + BLEND + 2];
};
struct forecast {
    struct body b[POINTS];
    struct bones bones[POINTS];
    double height[POINTS], diag[POINTS];
    vec delta[POINTS];
    int start, stage;
};
struct engine {
    struct goal goal;
    struct course course;
    struct forecast work;
    struct block blocks[3];
    struct hw_reference home;
    int slot, ready, valid, paused;
};
struct odometry {
    float load[8], x[2], cs[2], speed, x_m;
    int support[2];
};
struct dynamics {
    struct hw_output prev, origin, target;
    int phase, steady, start, contact, done;
    double duration, pitch, omega, knee, knee_rate, weight, normal, thrust, turn;
    double hands, hip, arm, yaw;
    double sh[4], velocity[4];
    double adjust;
};
struct session {
    struct hw_state s;
    struct engine engine;
    struct hw_reference ref[3];
    int started, task, run, settled;
    unsigned int epoch;
    struct goal settings;
    struct odometry odometry;
    float scan, x_obstacle;
    int scan_back, accepted;
    struct dynamics action;
};
void hw_act(struct session *r, const struct hw_input *in, struct hw_output *out);
void hw_probe(struct session *r, const struct hw_input *in, struct hw_output *out);
void hw_select_speed(struct session *r, uint32_t now);
void hw_look(struct session *r, const struct hw_input *in, float home);
void hw_proprioception(struct session *r, const struct hw_input *in, float pitch, float yaw);
void settings(struct goal *goal);
void engine_start(struct engine *e, const struct goal *goal, int tick, int mode);
void engine_restart(struct engine *e, const struct goal *goal, int tick, int run);
void engine_plan(struct engine *e, int tick, int run, double grade);
void engine_target(struct engine *e, int tick, struct hw_reference *out);
void engine_advance(struct engine *e, void (*checkpoint)(void));
void hw_boot(struct session *controller);
void targets(struct engine *, struct body *, int);
void predict(struct engine *, int, int);
int planner_status(const struct engine *e);
void sample_stride(struct course *c, int tick, int *number, double *phase, double *jog);
#endif
