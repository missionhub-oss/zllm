#ifndef HW_DRIVE_H
#define HW_DRIVE_H

#include <stddef.h>
#include <stdint.h>

#ifdef __cplusplus
extern "C" {
#endif

#define HW_DRIVE_NUM_AXES 22
#define HW_DRIVE_STEP_DT 0.0005

enum {
    HW_DRIVE_LEFT_HIP_ROLL = 0,
    HW_DRIVE_LEFT_HIP_YAW = 1,
    HW_DRIVE_LEFT_HIP_PITCH = 2,
    HW_DRIVE_LEFT_KNEE_PITCH = 3,
    HW_DRIVE_LEFT_ANKLE_PITCH = 4,
    HW_DRIVE_LEFT_ANKLE_ROLL = 5,
    HW_DRIVE_RIGHT_HIP_ROLL = 6,
    HW_DRIVE_RIGHT_HIP_YAW = 7,
    HW_DRIVE_RIGHT_HIP_PITCH = 8,
    HW_DRIVE_RIGHT_KNEE_PITCH = 9,
    HW_DRIVE_RIGHT_ANKLE_PITCH = 10,
    HW_DRIVE_RIGHT_ANKLE_ROLL = 11,
    HW_DRIVE_LEFT_SHOULDER_PITCH = 12,
    HW_DRIVE_LEFT_SHOULDER_ROLL = 13,
    HW_DRIVE_LEFT_SHOULDER_YAW = 14,
    HW_DRIVE_LEFT_ELBOW_PITCH = 15,
    HW_DRIVE_LEFT_ELBOW_ROLL = 16,
    HW_DRIVE_RIGHT_SHOULDER_PITCH = 17,
    HW_DRIVE_RIGHT_SHOULDER_ROLL = 18,
    HW_DRIVE_RIGHT_SHOULDER_YAW = 19,
    HW_DRIVE_RIGHT_ELBOW_PITCH = 20,
    HW_DRIVE_RIGHT_ELBOW_ROLL = 21
};

enum {
    HW_DRIVE_STAT_BUS_VOLTS = 0,
    HW_DRIVE_STAT_BATTERY_POWER_W = 1,
    HW_DRIVE_STAT_NET_ENERGY_J = 2,
    HW_DRIVE_STAT_SATURATED_AXES = 3
};

enum {
    HW_DRIVE_RAW_IA = 0,
    HW_DRIVE_RAW_IB = 1,
    HW_DRIVE_RAW_IC = 2,
    HW_DRIVE_RAW_VBUS = 3,
    HW_DRIVE_RAW_TEMP = 4,
    HW_DRIVE_RAW_ENCODER = 5
};

size_t hw_drive_size(void);

void hw_drive_init(void *state, double open_circuit_volts, double resistance_scale);
void hw_drive_home(void *state, const float home_rad[22]);

void hw_drive_anchor(void *state,
                     const double joint_angle[22],
                     const double bias_rad[22]);

void hw_drive_step(void *state,
                   const double target_nm[22],
                   const double joint_speed_rad_s[22],
                   double actual_nm[22],
                   double current_a[22],
                   double temp_c[22],
                   double stats[4]);

void hw_drive_feedback(const void *state,
                       double q_meas[22],
                       double dq_meas[22],
                       double iq_meas[22],
                       double bus_meas[22],
                       double temp_meas[22],
                       uint16_t raw[22][6]);

#ifdef __cplusplus
}
#endif

#endif
