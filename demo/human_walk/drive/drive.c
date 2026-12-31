#include "drive.h"

#include <math.h>
#include <stdint.h>
#include <string.h>

#define HW_PI 3.14159265358979323846
#define HW_TWO_PI 6.28318530717958647692
#define HW_SQRT3 1.73205080756887729353
#define HW_INV_SQRT3 0.57735026918962576451
#define HW_HALF_SQRT3 0.86602540378443864676

/* Multi rate timing: 2 kHz mechanical, 10 kHz FOC/encoder, 20 kHz center aligned PWM, 1 kHz NTC. */
#define HW_FOC_SUBSTEPS 5
#define HW_PWM_PER_FOC 2
#define HW_PWM_PER_STEP (HW_FOC_SUBSTEPS * HW_PWM_PER_FOC)
#define HW_FOC_DT 0.0001
#define HW_PWM_DT 0.00005
#define HW_PWM_HALF_DT 0.000025
#define HW_TEMP_SAMPLE_FOC_DIV 10U

/* B-G431B-ESC1 power stage and 12 bit ADC parameters. */
#define HW_DEADTIME_S 0.0000008
#define HW_DUTY_MIN 0.02
#define HW_DUTY_MAX 0.98
#define HW_MOD_LIMIT_RATIO 0.96
#define HW_DIODE_DROP_V 0.7
#define HW_DIODE_CURRENT_EPS_A 0.01
#define HW_INV_CONDUCTION_OHM 0.0049
#define HW_ESC_QUIESCENT_W 0.8
#define HW_ESC_SW_LOSS_W_PER_A 0.06
#define HW_SENSOR_RC_S 0.0000001
#define HW_ADC_VREF_V 3.3
#define HW_ADC_RESOLUTION 4096
#define HW_ADC_RESOLUTION_D 4096.0
#define HW_ADC_MAX_CODE 4095
#define HW_ADC_CURRENT_ZERO_CODE 2048
#define HW_ADC_CURRENT_LSB ((HW_ADC_VREF_V / HW_ADC_RESOLUTION_D) / (16.0 * 0.003))
#define HW_ADC_BUS_LSB ((HW_ADC_VREF_V / HW_ADC_RESOLUTION_D) * ((18.0 + 169.0) / 18.0))
#define HW_BUS_FILTER_ALPHA 0.2695973

/* B-G431B-ESC1 onboard NTC circuit (PB14 / ADC1_IN5): 10k NTC to 3.3V, R60=4.7k to GND, C24=100nF. */
#define HW_NTC_R25_OHM 10000.0
#define HW_NTC_BETA_K 3435.0
#define HW_NTC_T0_K 298.15
#define HW_NTC_PULLDOWN_OHM 4700.0
#define HW_NTC_FILTER_CAP_F 1.0e-7
#define HW_TEMP_FILTER_ALPHA 0.0608903 /* 10 Hz LPF at 1 kHz NTC ADC sampling */

/* AS5600 12 bit magnetic encoder on motor shaft (4096 CPR, 10 kHz I2C sampling). */
#define HW_ENCODER_CPR 4096
#define HW_ENCODER_CPR_D 4096.0
#define HW_ENC_VEL_FILTER_ALPHA 0.0608903 /* 100 Hz LPF at 10 kHz encoder rate */
/* Encoder latches at p=0 valley (25 us); current ADC at p=1 valley (75 us); next FOC midpoint at 150 us. */
#define HW_ENC_TO_CURR_DT HW_PWM_DT
#define HW_ENC_TO_APPLY_DT (HW_FOC_DT + HW_PWM_HALF_DT)

/* Shared 6S LiPo battery and common DC link parameters. */
#define HW_DEFAULT_VOC 22.2
#define HW_BUS_RESISTANCE_OHM 0.040
#define HW_BUS_CAPACITANCE_F 0.0068
#define HW_BUS_MIN_V 6.0
#define HW_BUS_CLAMP_MARGIN_V 4.0
#define HW_BUS_CLAMP_MIN_V 26.5

/* Two node thermal model (winding copper + ESC PCB) and sensor based derating limits. */
#define HW_AMBIENT_C 25.0
#define HW_CU_ALPHA_PER_K 0.00393
#define HW_WINDING_DERATE_START_C 85.0
#define HW_WINDING_DERATE_END_C 125.0
#define HW_WINDING_CUTOFF_C 135.0
#define HW_BOARD_DERATE_START_C 65.0
#define HW_BOARD_DERATE_END_C 85.0
#define HW_BOARD_CUTOFF_C 95.0
#define HW_TEMP_DERATE_MIN_FRAC 0.25
#define HW_FRICTION_SPEED_EPS 0.05

typedef enum {
    HW_ACTUATOR_6512 = 0,
    HW_ACTUATOR_5010 = 1
} HwActuatorKind;

typedef struct {
    double pole_pairs;
    double gear_ratio;
    double kt_nm_per_a;
    double flux_wb;
    double r_phase_25c_ohm;
    double l_phase_h;
    double i_limit_a;
    double foc_kp;
    double foc_ki;
    double gear_efficiency;
    double coulomb_nm;
    double viscous_nm_s_per_rad;
    double iron_loss_coeff;
    double thermal_cap_w_j_per_k;
    double thermal_res_w_amb_k_per_w;
    double thermal_res_wb_k_per_w;
    double thermal_cap_b_j_per_k;
    double thermal_res_b_amb_k_per_w;
} HwActuatorSpec;

/*
 * Berkeley Humanoid Lite 22 axis actuator table.
 * 6512 (10 axes): MAD M6C12 150KV + 15:1 cycloidal (hip roll/yaw/pitch, knee, shoulder pitch).
 * 5010 (12 axes): MAD 5010 110KV + 15:1 cycloidal (ankle pitch/roll, shoulder roll/yaw, elbow).
 */
static const HwActuatorSpec HW_SPECS[2] = {
    [HW_ACTUATOR_6512] = {
        .pole_pairs = 14.0,
        .gear_ratio = 15.0,
        .kt_nm_per_a = 0.0919,
        .flux_wb = (2.0 * 0.0919) / (3.0 * 14.0),
        .r_phase_25c_ohm = 0.1886,
        .l_phase_h = 0.0000325,
        .i_limit_a = 20.0,
        .foc_kp = 0.10210176124166828,
        .foc_ki = 5803.076923076923,
        .gear_efficiency = 0.92,
        .coulomb_nm = 0.12,
        .viscous_nm_s_per_rad = 0.035,
        .iron_loss_coeff = 1.0e-6,
        .thermal_cap_w_j_per_k = 55.0,
        .thermal_res_w_amb_k_per_w = 3.8,
        .thermal_res_wb_k_per_w = 8.0,
        .thermal_cap_b_j_per_k = 12.0,
        .thermal_res_b_amb_k_per_w = 12.0
    },
    [HW_ACTUATOR_5010] = {
        .pole_pairs = 14.0,
        .gear_ratio = 15.0,
        .kt_nm_per_a = 0.1176,
        .flux_wb = (2.0 * 0.1176) / (3.0 * 14.0),
        .r_phase_25c_ohm = 0.6193,
        .l_phase_h = 0.0000850,
        .i_limit_a = 12.0,
        .foc_kp = 0.2670353755551324,
        .foc_ki = 7285.882352941177,
        .gear_efficiency = 0.92,
        .coulomb_nm = 0.08,
        .viscous_nm_s_per_rad = 0.020,
        .iron_loss_coeff = 0.6e-6,
        .thermal_cap_w_j_per_k = 32.0,
        .thermal_res_w_amb_k_per_w = 5.6,
        .thermal_res_wb_k_per_w = 9.0,
        .thermal_cap_b_j_per_k = 12.0,
        .thermal_res_b_amb_k_per_w = 12.0
    }
};

static const uint8_t HW_AXIS_KIND[HW_DRIVE_NUM_AXES] = {
    HW_ACTUATOR_6512, /* left_hip_roll */
    HW_ACTUATOR_6512, /* left_hip_yaw */
    HW_ACTUATOR_6512, /* left_hip_pitch */
    HW_ACTUATOR_6512, /* left_knee_pitch */
    HW_ACTUATOR_5010, /* left_ankle_pitch */
    HW_ACTUATOR_5010, /* left_ankle_roll */
    HW_ACTUATOR_6512, /* right_hip_roll */
    HW_ACTUATOR_6512, /* right_hip_yaw */
    HW_ACTUATOR_6512, /* right_hip_pitch */
    HW_ACTUATOR_6512, /* right_knee_pitch */
    HW_ACTUATOR_5010, /* right_ankle_pitch */
    HW_ACTUATOR_5010, /* right_ankle_roll */
    HW_ACTUATOR_6512, /* left_shoulder_pitch */
    HW_ACTUATOR_5010, /* left_shoulder_roll */
    HW_ACTUATOR_5010, /* left_shoulder_yaw */
    HW_ACTUATOR_5010, /* left_elbow_pitch */
    HW_ACTUATOR_5010, /* left_elbow_roll */
    HW_ACTUATOR_6512, /* right_shoulder_pitch */
    HW_ACTUATOR_5010, /* right_shoulder_roll */
    HW_ACTUATOR_5010, /* right_shoulder_yaw */
    HW_ACTUATOR_5010, /* right_elbow_pitch */
    HW_ACTUATOR_5010  /* right_elbow_roll */
};

typedef struct {
    /* Physical electrical, mechanical, and thermal plant truth (never read by FOC). */
    double phase_current[3];
    double filtered_current[3];
    double theta_mech_true;
    double theta_elec_true;
    double bias_rad;
    double home_rad;
    double temp_winding_c;
    double temp_board_c;
    double ntc_voltage_filt_v;

    /* Hardware ADC and AS5600 raw registers. */
    uint16_t raw_current_adc[3];
    uint16_t raw_vbus_adc;
    uint16_t raw_temp_adc;
    uint16_t enc_i2c_latched_raw;
    uint16_t enc_raw;
    uint8_t enc_initialized;

    /* Per axis controller state derived solely from raw registers and nominal calibration. */
    int32_t enc_n_rotations;
    double flux_offset_rad;
    double enc_pos_motor_rad;
    double enc_vel_motor_rad_s;
    double adc_current_meas[3];
    double id_meas;
    double iq_meas;
    double vbus_measured;
    double temp_board_meas_c;
    double winding_temp_est_c;
    double id_integrator;
    double iq_integrator;
    double duty[3];
} HwAxisState;

typedef struct {
    double open_circuit_volts;
    double resistance_scale;
    double bus_volts;
    double bus_clamp_volts;
    double net_energy_j;
    uint32_t foc_tick_count;
    HwAxisState axes[HW_DRIVE_NUM_AXES];
} HwDriveState;

static inline double hw_clamp(double x, double lo, double hi) {
    if (x < lo) {
        return lo;
    }
    if (x > hi) {
        return hi;
    }
    return x;
}

static inline double hw_wrap_2pi(double angle) {
    double wrapped = fmod(angle, HW_TWO_PI);
    if (wrapped < 0.0) {
        wrapped += HW_TWO_PI;
    }
    return wrapped;
}

/* B-G431B-ESC1 low side inverting PGA current sense: i_meas = -(raw - 2048) * LSB. */
static inline uint16_t hw_encode_current_adc(double current_a) {
    double code = floor((double)HW_ADC_CURRENT_ZERO_CODE - current_a / HW_ADC_CURRENT_LSB + 0.5);
    code = hw_clamp(code, 0.0, (double)HW_ADC_MAX_CODE);
    return (uint16_t)code;
}

static inline double hw_decode_current_adc(uint16_t raw_code) {
    return -((double)((int32_t)raw_code - HW_ADC_CURRENT_ZERO_CODE)) * HW_ADC_CURRENT_LSB;
}

static inline uint16_t hw_encode_bus_adc(double volts) {
    double code = floor(volts / HW_ADC_BUS_LSB + 0.5);
    code = hw_clamp(code, 0.0, (double)HW_ADC_MAX_CODE);
    return (uint16_t)code;
}

static inline double hw_decode_bus_adc(uint16_t raw_code) {
    return (double)raw_code * HW_ADC_BUS_LSB;
}

static inline double hw_ntc_resistance_ohm(double temp_c) {
    double temp_k = hw_clamp(temp_c + 273.15, 200.0, 500.0);
    return HW_NTC_R25_OHM * exp(HW_NTC_BETA_K * (1.0 / temp_k - 1.0 / HW_NTC_T0_K));
}

static inline double hw_ntc_divider_volts(double r_ntc_ohm) {
    return HW_ADC_VREF_V * (HW_NTC_PULLDOWN_OHM / (r_ntc_ohm + HW_NTC_PULLDOWN_OHM));
}

static inline uint16_t hw_encode_ntc_adc(double volts) {
    double code = floor((volts / HW_ADC_VREF_V) * HW_ADC_RESOLUTION_D + 0.5);
    code = hw_clamp(code, 0.0, (double)HW_ADC_MAX_CODE);
    return (uint16_t)code;
}

static inline double hw_decode_ntc_adc_temp_c(uint16_t raw_code) {
    double code = hw_clamp((double)raw_code, 1.0, (double)(HW_ADC_MAX_CODE - 1));
    double r_meas = HW_NTC_PULLDOWN_OHM * ((HW_ADC_RESOLUTION_D - code) / code);
    double inv_t = (1.0 / HW_NTC_T0_K) + (log(r_meas / HW_NTC_R25_OHM) / HW_NTC_BETA_K);
    return (1.0 / inv_t) - 273.15;
}

static inline uint16_t hw_encode_as5600(double motor_angle_rad) {
    double wrapped = hw_wrap_2pi(motor_angle_rad);
    long long code = (long long)floor(wrapped * (HW_ENCODER_CPR_D / HW_TWO_PI) + 0.5);
    code &= (long long)(HW_ENCODER_CPR - 1);
    return (uint16_t)code;
}

static inline double hw_thermal_curve(double temp_c,
                                      double start_c,
                                      double end_c,
                                      double cutoff_c) {
    if (temp_c >= cutoff_c) {
        return 0.0;
    }
    if (temp_c <= start_c) {
        return 1.0;
    }
    if (temp_c >= end_c) {
        return HW_TEMP_DERATE_MIN_FRAC;
    }
    double frac = (temp_c - start_c) / (end_c - start_c);
    return 1.0 - frac * (1.0 - HW_TEMP_DERATE_MIN_FRAC);
}

static inline void hw_sort8(double v[8]) {
    for (int i = 1; i < 8; ++i) {
        double key = v[i];
        int j = i - 1;
        while (j >= 0 && v[j] > key) {
            v[j + 1] = v[j];
            --j;
        }
        v[j + 1] = key;
    }
}

/* Power on AS5600 read: statically selects the initial multi turn branch once. */
static void hw_encoder_poweron_init(HwAxisState *ax, const HwActuatorSpec *spec) {
    double theta_enc_phys = ax->theta_mech_true + spec->gear_ratio * ax->bias_rad;
    uint16_t raw0 = hw_encode_as5600(theta_enc_phys);
    int32_t turns = (int32_t)llround(
        (ax->home_rad * spec->gear_ratio / HW_TWO_PI) - ((double)raw0 / HW_ENCODER_CPR_D));

    ax->enc_raw = raw0;
    ax->enc_i2c_latched_raw = raw0;
    ax->enc_n_rotations = turns;
    ax->enc_pos_motor_rad =
        (((double)raw0 / HW_ENCODER_CPR_D) + (double)turns) * HW_TWO_PI;
    ax->enc_vel_motor_rad_s = 0.0;
    ax->enc_initialized = 1;
}

/* 10 kHz controller side sensor update strictly from hardware raw registers. */
static void hw_controller_sensor_update(HwAxisState *ax, const HwActuatorSpec *spec) {
    /* Consume 12 bit AS5600 count from completed I2C transaction and unwrap turns. */
    uint16_t raw_now = ax->enc_i2c_latched_raw;
    int32_t delta_counts = (int32_t)raw_now - (int32_t)ax->enc_raw;
    if (delta_counts > (HW_ENCODER_CPR / 2)) {
        ax->enc_n_rotations -= 1;
    } else if (delta_counts < -(HW_ENCODER_CPR / 2)) {
        ax->enc_n_rotations += 1;
    }
    ax->enc_raw = raw_now;

    double pos_motor =
        (((double)ax->enc_raw / HW_ENCODER_CPR_D) + (double)ax->enc_n_rotations) * HW_TWO_PI;
    double delta_pos = pos_motor - ax->enc_pos_motor_rad;
    ax->enc_pos_motor_rad = pos_motor;

    double vel_raw_motor = delta_pos / HW_FOC_DT;
    ax->enc_vel_motor_rad_s +=
        HW_ENC_VEL_FILTER_ALPHA * (vel_raw_motor - ax->enc_vel_motor_rad_s);

    /* Decode 12 bit low side ADC phase currents and transform to dq frame. */
    double ia = hw_decode_current_adc(ax->raw_current_adc[0]);
    double ib = hw_decode_current_adc(ax->raw_current_adc[1]);
    double ic = hw_decode_current_adc(ax->raw_current_adc[2]);
    ax->adc_current_meas[0] = ia;
    ax->adc_current_meas[1] = ib;
    ax->adc_current_meas[2] = ic;

    double i_alpha = (2.0 * ia - ib - ic) / 3.0;
    double i_beta = (ib - ic) * HW_INV_SQRT3;

    double theta_e_curr = hw_wrap_2pi(
        ((ax->enc_pos_motor_rad + HW_ENC_TO_CURR_DT * ax->enc_vel_motor_rad_s) *
         spec->pole_pairs) -
        ax->flux_offset_rad);
    double s_meas = sin(theta_e_curr);
    double c_meas = cos(theta_e_curr);
    ax->id_meas = c_meas * i_alpha + s_meas * i_beta;
    ax->iq_meas = -s_meas * i_alpha + c_meas * i_beta;

    /* Controller side winding thermal observer driven solely by ADC currents, encoder speed, and NTC temp. */
    double i_sq_meas = ia * ia + ib * ib + ic * ic;
    double cu_factor = 1.0 + HW_CU_ALPHA_PER_K * (ax->winding_temp_est_c - HW_AMBIENT_C);
    if (cu_factor < 0.5) {
        cu_factor = 0.5;
    }
    double p_cu_est = i_sq_meas * spec->r_phase_25c_ohm * cu_factor;
    double omega_e_meas = ax->enc_vel_motor_rad_s * spec->pole_pairs;
    double p_iron_est = spec->iron_loss_coeff * omega_e_meas * omega_e_meas;
    double q_w_amb_est = (ax->winding_temp_est_c - HW_AMBIENT_C) / spec->thermal_res_w_amb_k_per_w;
    double q_wb_est = (ax->winding_temp_est_c - ax->temp_board_meas_c) / spec->thermal_res_wb_k_per_w;
    ax->winding_temp_est_c +=
        ((p_cu_est + p_iron_est - q_w_amb_est - q_wb_est) / spec->thermal_cap_w_j_per_k) *
        HW_FOC_DT;
}

/*
 * Run one 10 kHz FOC current controller tick for a single axis.
 * Uses only controller side measurements decoded from ADC and AS5600 raw codes
 * plus nominal firmware parameters.
 */
static int hw_foc_update(HwAxisState *ax,
                         const HwActuatorSpec *spec,
                         double target_nm) {
    int saturated = 0;

    /* Dual channel thermal protection from measured NTC board temp and ADC based winding observer. */
    double board_scale = hw_thermal_curve(
        ax->temp_board_meas_c,
        HW_BOARD_DERATE_START_C,
        HW_BOARD_DERATE_END_C,
        HW_BOARD_CUTOFF_C);
    double winding_scale = hw_thermal_curve(
        ax->winding_temp_est_c,
        HW_WINDING_DERATE_START_C,
        HW_WINDING_DERATE_END_C,
        HW_WINDING_CUTOFF_C);
    double thermal_scale = fmin(board_scale, winding_scale);

    double i_lim_eff = spec->i_limit_a * thermal_scale;
    double iq_raw = target_nm / (spec->gear_ratio * spec->kt_nm_per_a);
    double iq_ref = hw_clamp(iq_raw, -i_lim_eff, i_lim_eff);
    if (fabs(iq_raw) > i_lim_eff + 1e-12) {
        saturated = 1;
    }
    double id_ref = 0.0;

    double ed = id_ref - ax->id_meas;
    double eq = iq_ref - ax->iq_meas;

    /* Decoupling and back EMF feedforward using encoder velocity estimate only. */
    double omega_e_meas = ax->enc_vel_motor_rad_s * spec->pole_pairs;
    double vd_ff = -omega_e_meas * spec->l_phase_h * ax->iq_meas;
    double vq_ff = omega_e_meas * (spec->l_phase_h * ax->id_meas + spec->flux_wb);

    double v_bus_meas = ax->vbus_measured;
    if (v_bus_meas < HW_BUS_MIN_V) {
        v_bus_meas = HW_BUS_MIN_V;
    }
    double v_max = v_bus_meas * HW_INV_SQRT3 * HW_MOD_LIMIT_RATIO;

    /* Series PI with circular SVPWM voltage limit and back calculation anti windup. */
    double ki_step = spec->foc_kp * spec->foc_ki * HW_FOC_DT;
    double vd_unsat = spec->foc_kp * ed + ax->id_integrator + vd_ff;
    double vq_unsat = spec->foc_kp * eq + ax->iq_integrator + vq_ff;

    double v_norm = hypot(vd_unsat, vq_unsat);
    double vd = vd_unsat;
    double vq = vq_unsat;
    if (v_norm > v_max && v_norm > 1e-12) {
        double scale = v_max / v_norm;
        vd = vd_unsat * scale;
        vq = vq_unsat * scale;
        saturated = 1;
    }

    double aw_gain = 0.5;
    ax->id_integrator = hw_clamp(
        ax->id_integrator + ki_step * ed + aw_gain * (vd - vd_unsat),
        -v_max, v_max);
    ax->iq_integrator = hw_clamp(
        ax->iq_integrator + ki_step * eq + aw_gain * (vq - vq_unsat),
        -v_max, v_max);

    /* Lead angle compensation from encoder sample instant to midpoint of next 10 kHz window. */
    double theta_apply = hw_wrap_2pi(
        ((ax->enc_pos_motor_rad + HW_ENC_TO_APPLY_DT * ax->enc_vel_motor_rad_s) *
         spec->pole_pairs) -
        ax->flux_offset_rad);
    double s_app = sin(theta_apply);
    double c_app = cos(theta_apply);

    double v_alpha = c_app * vd - s_app * vq;
    double v_beta = s_app * vd + c_app * vq;

    /* Inverse Clarke with SVPWM zero sequence injection. */
    double va0 = v_alpha;
    double vb0 = -0.5 * v_alpha + HW_HALF_SQRT3 * v_beta;
    double vc0 = -0.5 * v_alpha - HW_HALF_SQRT3 * v_beta;

    double vmax_ph = fmax(va0, fmax(vb0, vc0));
    double vmin_ph = fmin(va0, fmin(vb0, vc0));
    double v_neutral = 0.5 * (vmax_ph + vmin_ph);

    double v_cmd[3] = {va0 - v_neutral, vb0 - v_neutral, vc0 - v_neutral};
    for (int p = 0; p < 3; ++p) {
        double d_raw = 0.5 + v_cmd[p] / v_bus_meas;
        if (d_raw < HW_DUTY_MIN) {
            ax->duty[p] = HW_DUTY_MIN;
            saturated = 1;
        } else if (d_raw > HW_DUTY_MAX) {
            ax->duty[p] = HW_DUTY_MAX;
            saturated = 1;
        } else {
            ax->duty[p] = d_raw;
        }
    }

    return saturated;
}

typedef struct {
    double em_torque_joint_nm;
    double avg_iq_a;
    double bus_current_a;
} HwPwmCycleResult;

static void hw_integrate_subinterval(HwAxisState *ax,
                                     const HwActuatorSpec *spec,
                                     double ts,
                                     double te,
                                     double sin_start,
                                     double cos_start,
                                     double omega_e,
                                     double v_bus,
                                     double r_winding,
                                     double r_inv,
                                     double r_total,
                                     int second_half,
                                     const double t_edge[3],
                                     const double t_edge_end[3],
                                     double *sum_em_torque,
                                     double *sum_iq,
                                     double *sum_bus_charge,
                                     double *sum_copper_j,
                                     double *sum_inv_cond_j,
                                     double *sum_sw_current) {
    double dt = te - ts;
    if (dt <= 1e-13) {
        return;
    }

    double tm = 0.5 * (ts + te);
    double dth = omega_e * tm;
    double ds;
    double dc;
    if (fabs(dth) < 0.12) {
        double d2 = dth * dth;
        ds = dth * (1.0 - d2 * (1.0 / 6.0 - d2 / 120.0));
        dc = 1.0 - d2 * (0.5 - d2 * (1.0 / 24.0 - d2 / 720.0));
    } else {
        ds = sin(dth);
        dc = cos(dth);
    }
    double sin_m = sin_start * dc + cos_start * ds;
    double cos_m = cos_start * dc - sin_start * ds;

    double v_term[3];
    double bus_weight[3];
    double old_i[3] = {ax->phase_current[0], ax->phase_current[1], ax->phase_current[2]};

    for (int p = 0; p < 3; ++p) {
        int high_on;
        int low_on;
        if (!second_half) {
            high_on = (tm < t_edge[p]);
            low_on = (tm >= t_edge_end[p]);
        } else {
            low_on = (tm < t_edge[p]);
            high_on = (tm >= t_edge_end[p]);
        }

        if (high_on) {
            v_term[p] = v_bus;
            bus_weight[p] = 1.0;
        } else if (low_on) {
            v_term[p] = 0.0;
            bus_weight[p] = 0.0;
        } else {
            /* Deadtime freewheeling through MOSFET body diodes. */
            if (old_i[p] > HW_DIODE_CURRENT_EPS_A) {
                v_term[p] = -HW_DIODE_DROP_V;
                bus_weight[p] = 0.0;
            } else if (old_i[p] < -HW_DIODE_CURRENT_EPS_A) {
                v_term[p] = v_bus + HW_DIODE_DROP_V;
                bus_weight[p] = 1.0;
            } else {
                double frac = 0.5 * (1.0 - old_i[p] / HW_DIODE_CURRENT_EPS_A);
                v_term[p] = frac * v_bus;
                bus_weight[p] = frac;
            }
        }
    }

    double v_neutral = (v_term[0] + v_term[1] + v_term[2]) / 3.0;
    double emf_amp = spec->flux_wb * omega_e;
    double back_emf[3] = {
        -emf_amp * sin_m,
        -emf_amp * (-0.5 * sin_m - HW_HALF_SQRT3 * cos_m),
        -emf_amp * (-0.5 * sin_m + HW_HALF_SQRT3 * cos_m)
    };

    double x = (r_total * dt) / spec->l_phase_h;
    double decay = exp(-x);
    double avg_factor = (x > 1e-4) ? ((1.0 - decay) / x) : (1.0 - 0.5 * x + (x * x) / 6.0);

    double new_i[3];
    double avg_i[3];
    for (int p = 0; p < 3; ++p) {
        double i_eq = (v_term[p] - v_neutral - back_emf[p]) / r_total;
        double diff = old_i[p] - i_eq;
        new_i[p] = i_eq + diff * decay;
        avg_i[p] = i_eq + diff * avg_factor;
    }

    /* Enforce floating neutral KCL zero sum. */
    double mean_new = (new_i[0] + new_i[1] + new_i[2]) / 3.0;
    double mean_avg = (avg_i[0] + avg_i[1] + avg_i[2]) / 3.0;
    double rc_ratio = dt / HW_SENSOR_RC_S;
    double rc_decay = (rc_ratio < 35.0) ? exp(-rc_ratio) : 0.0;

    for (int p = 0; p < 3; ++p) {
        new_i[p] -= mean_new;
        avg_i[p] -= mean_avg;
        ax->phase_current[p] = new_i[p];

        /* Exact analytical first order RC sensor filter over linear current segment. */
        double slope = (new_i[p] - old_i[p]) / dt;
        ax->filtered_current[p] =
            new_i[p] - slope * HW_SENSOR_RC_S +
            (ax->filtered_current[p] - old_i[p] + slope * HW_SENSOR_RC_S) * rc_decay;

        double i2_dt = avg_i[p] * avg_i[p] * dt;
        *sum_bus_charge += bus_weight[p] * avg_i[p] * dt;
        *sum_copper_j += i2_dt * r_winding;
        *sum_inv_cond_j += i2_dt * r_inv;
        *sum_sw_current += fabs(avg_i[p]) * dt;
    }

    double i_alpha = (2.0 * avg_i[0] - avg_i[1] - avg_i[2]) / 3.0;
    double i_beta = (avg_i[1] - avg_i[2]) * HW_INV_SQRT3;
    double iq = -sin_m * i_alpha + cos_m * i_beta;

    *sum_iq += iq * dt;
    *sum_em_torque += spec->kt_nm_per_a * spec->gear_ratio * iq * dt;
}

static HwPwmCycleResult hw_pwm_cycle(HwAxisState *ax,
                                     const HwActuatorSpec *spec,
                                     double joint_speed_rad_s,
                                     double v_bus,
                                     double resistance_scale,
                                     int latch_encoder_at_valley) {
    double omega_m = joint_speed_rad_s * spec->gear_ratio;
    double omega_e = omega_m * spec->pole_pairs;
    double theta_mech_start = ax->theta_mech_true;
    double theta_elec_start = ax->theta_elec_true;
    double sin_start = sin(theta_elec_start);
    double cos_start = cos(theta_elec_start);

    double temp_factor = 1.0 + HW_CU_ALPHA_PER_K * (ax->temp_winding_c - HW_AMBIENT_C);
    if (temp_factor < 0.5) {
        temp_factor = 0.5;
    }
    double r_winding = spec->r_phase_25c_ohm * resistance_scale * temp_factor;
    double r_inv = HW_INV_CONDUCTION_OHM * resistance_scale;
    double r_total = r_winding + r_inv;

    double t_fall[3];
    double t_fall_end[3];
    double t_rise[3];
    double t_rise_end[3];

    double ev_first[8];
    double ev_second[8];
    ev_first[0] = 0.0;
    ev_first[1] = HW_PWM_HALF_DT;
    ev_second[0] = HW_PWM_HALF_DT;
    ev_second[1] = HW_PWM_DT;

    for (int p = 0; p < 3; ++p) {
        double d = ax->duty[p];
        t_fall[p] = 0.5 * d * HW_PWM_DT;
        t_fall_end[p] = fmin(HW_PWM_HALF_DT, t_fall[p] + HW_DEADTIME_S);
        t_rise[p] = (1.0 - 0.5 * d) * HW_PWM_DT;
        t_rise_end[p] = fmin(HW_PWM_DT, t_rise[p] + HW_DEADTIME_S);

        ev_first[2 + 2 * p] = t_fall[p];
        ev_first[3 + 2 * p] = t_fall_end[p];
        ev_second[2 + 2 * p] = t_rise[p];
        ev_second[3 + 2 * p] = t_rise_end[p];
    }

    hw_sort8(ev_first);
    hw_sort8(ev_second);

    double sum_em_torque = 0.0;
    double sum_iq = 0.0;
    double sum_bus_charge = 0.0;
    double sum_copper_j = 0.0;
    double sum_inv_cond_j = 0.0;
    double sum_sw_current = 0.0;

    for (int k = 0; k < 7; ++k) {
        hw_integrate_subinterval(ax, spec, ev_first[k], ev_first[k + 1],
                                 sin_start, cos_start, omega_e, v_bus,
                                 r_winding, r_inv, r_total,
                                 0, t_fall, t_fall_end,
                                 &sum_em_torque, &sum_iq, &sum_bus_charge,
                                 &sum_copper_j, &sum_inv_cond_j, &sum_sw_current);
    }

    /* Center aligned PWM valley (t = 25 us): TIM1_TRGO triggers ADC injected sampling. */
    for (int p = 0; p < 3; ++p) {
        ax->raw_current_adc[p] = hw_encode_current_adc(ax->filtered_current[p]);
    }
    ax->raw_vbus_adc = hw_encode_bus_adc(v_bus);
    double vbus_sample = hw_decode_bus_adc(ax->raw_vbus_adc);
    ax->vbus_measured += HW_BUS_FILTER_ALPHA * (vbus_sample - ax->vbus_measured);

    /* AS5600 I2C read latches rotor angle at p=0 valley (10 kHz, ~75 us before FOC ISR). */
    if (latch_encoder_at_valley) {
        double theta_mech_valley = theta_mech_start + omega_m * HW_PWM_HALF_DT;
        double theta_enc_valley = theta_mech_valley + spec->gear_ratio * ax->bias_rad;
        ax->enc_i2c_latched_raw = hw_encode_as5600(theta_enc_valley);
    }

    for (int k = 0; k < 7; ++k) {
        hw_integrate_subinterval(ax, spec, ev_second[k], ev_second[k + 1],
                                 sin_start, cos_start, omega_e, v_bus,
                                 r_winding, r_inv, r_total,
                                 1, t_rise, t_rise_end,
                                 &sum_em_torque, &sum_iq, &sum_bus_charge,
                                 &sum_copper_j, &sum_inv_cond_j, &sum_sw_current);
    }

    ax->theta_mech_true = theta_mech_start + omega_m * HW_PWM_DT;
    ax->theta_elec_true = hw_wrap_2pi(ax->theta_mech_true * spec->pole_pairs);

    /* Coupled two node thermal model: winding copper/iron vs ESC PCB MOSFET/logic. */
    double p_cu_w = sum_copper_j / HW_PWM_DT;
    double p_inv_cond_w = sum_inv_cond_j / HW_PWM_DT;
    double iron_loss_w = spec->iron_loss_coeff * omega_e * omega_e;
    double mean_abs_phase_i = sum_sw_current / (3.0 * HW_PWM_DT);
    double esc_overhead_w = HW_ESC_QUIESCENT_W + HW_ESC_SW_LOSS_W_PER_A * mean_abs_phase_i;

    double q_wb_w = (ax->temp_winding_c - ax->temp_board_c) / spec->thermal_res_wb_k_per_w;
    double q_w_amb_w = (ax->temp_winding_c - HW_AMBIENT_C) / spec->thermal_res_w_amb_k_per_w;
    double q_b_amb_w = (ax->temp_board_c - HW_AMBIENT_C) / spec->thermal_res_b_amb_k_per_w;

    ax->temp_winding_c +=
        ((p_cu_w + iron_loss_w - q_w_amb_w - q_wb_w) / spec->thermal_cap_w_j_per_k) * HW_PWM_DT;
    ax->temp_board_c +=
        ((p_inv_cond_w + esc_overhead_w + q_wb_w - q_b_amb_w) / spec->thermal_cap_b_j_per_k) *
        HW_PWM_DT;

    double safe_vbus = (v_bus > HW_BUS_MIN_V) ? v_bus : HW_BUS_MIN_V;

    HwPwmCycleResult res;
    res.em_torque_joint_nm = sum_em_torque / HW_PWM_DT;
    res.avg_iq_a = sum_iq / HW_PWM_DT;
    res.bus_current_a = (sum_bus_charge / HW_PWM_DT) + (esc_overhead_w / safe_vbus);
    return res;
}

static void hw_ntc_analog_and_adc_update(HwAxisState *ax, double dt, int sample_adc_now) {
    double r_ntc = hw_ntc_resistance_ohm(ax->temp_board_c);
    double v_eq = hw_ntc_divider_volts(r_ntc);
    double r_th = (r_ntc * HW_NTC_PULLDOWN_OHM) / (r_ntc + HW_NTC_PULLDOWN_OHM);
    double tau_rc = r_th * HW_NTC_FILTER_CAP_F;
    double decay = (tau_rc > 1e-12) ? exp(-dt / tau_rc) : 0.0;
    ax->ntc_voltage_filt_v = v_eq + (ax->ntc_voltage_filt_v - v_eq) * decay;

    if (sample_adc_now) {
        ax->raw_temp_adc = hw_encode_ntc_adc(ax->ntc_voltage_filt_v);
        double t_sample_c = hw_decode_ntc_adc_temp_c(ax->raw_temp_adc);
        ax->temp_board_meas_c += HW_TEMP_FILTER_ALPHA * (t_sample_c - ax->temp_board_meas_c);
    }
}

static double hw_apply_gearbox_and_loss(const HwActuatorSpec *spec,
                                        double em_torque_joint_nm,
                                        double joint_speed_rad_s) {
    double s = tanh(joint_speed_rad_s / HW_FRICTION_SPEED_EPS);
    double power_em = em_torque_joint_nm * joint_speed_rad_s;
    double k_fwd = 1.0 - spec->gear_efficiency;
    double k_rev = (1.0 / spec->gear_efficiency) - 1.0;
    double blend = 0.5 * (1.0 + tanh(power_em / 0.1));
    double k_mesh = k_rev + blend * (k_fwd - k_rev);

    double mesh_drag = k_mesh * fabs(em_torque_joint_nm);
    double ratio_e = spec->gear_ratio * spec->pole_pairs;
    double iron_drag_nm = spec->iron_loss_coeff * ratio_e * ratio_e * joint_speed_rad_s;

    return em_torque_joint_nm - s * (mesh_drag + spec->coulomb_nm) -
           (spec->viscous_nm_s_per_rad * joint_speed_rad_s) - iron_drag_nm;
}

size_t hw_drive_size(void) {
    return sizeof(HwDriveState);
}

void hw_drive_init(void *state, double open_circuit_volts, double resistance_scale) {
    if (!state) {
        return;
    }

    HwDriveState *st = (HwDriveState *)state;
    memset(st, 0, sizeof(*st));

    double voc = (isfinite(open_circuit_volts) && open_circuit_volts > HW_BUS_MIN_V)
                     ? open_circuit_volts
                     : HW_DEFAULT_VOC;
    double r_scale = (isfinite(resistance_scale) && resistance_scale > 0.0)
                         ? resistance_scale
                         : 1.0;

    st->open_circuit_volts = voc;
    st->resistance_scale = r_scale;
    st->bus_volts = voc;
    st->bus_clamp_volts = fmax(voc + HW_BUS_CLAMP_MARGIN_V, HW_BUS_CLAMP_MIN_V);
    st->net_energy_j = 0.0;
    st->foc_tick_count = 0;

    uint16_t raw_vbus_init = hw_encode_bus_adc(voc);
    double vbus_q = hw_decode_bus_adc(raw_vbus_init);
    double r_ntc_init = hw_ntc_resistance_ohm(HW_AMBIENT_C);
    double v_ntc_init = hw_ntc_divider_volts(r_ntc_init);
    uint16_t raw_temp_init = hw_encode_ntc_adc(v_ntc_init);
    double temp_meas_init = hw_decode_ntc_adc_temp_c(raw_temp_init);

    for (int i = 0; i < HW_DRIVE_NUM_AXES; ++i) {
        HwAxisState *ax = &st->axes[i];
        ax->temp_winding_c = HW_AMBIENT_C;
        ax->temp_board_c = HW_AMBIENT_C;
        ax->ntc_voltage_filt_v = v_ntc_init;

        ax->raw_current_adc[0] = HW_ADC_CURRENT_ZERO_CODE;
        ax->raw_current_adc[1] = HW_ADC_CURRENT_ZERO_CODE;
        ax->raw_current_adc[2] = HW_ADC_CURRENT_ZERO_CODE;
        ax->raw_vbus_adc = raw_vbus_init;
        ax->raw_temp_adc = raw_temp_init;
        ax->enc_i2c_latched_raw = 0;
        ax->enc_raw = 0;
        ax->enc_initialized = 0;

        ax->vbus_measured = vbus_q;
        ax->temp_board_meas_c = temp_meas_init;
        ax->winding_temp_est_c = temp_meas_init;
        ax->duty[0] = 0.5;
        ax->duty[1] = 0.5;
        ax->duty[2] = 0.5;
    }
}

void hw_drive_home(void *state, const float home_rad[22]) {
    HwDriveState *st = (HwDriveState *)state;
    for (int i = 0; i < HW_DRIVE_NUM_AXES; ++i) {
        st->axes[i].home_rad = home_rad[i];
    }
}

void hw_drive_anchor(void *state,
                     const double joint_angle[22],
                     const double bias_rad[22]) {
    if (!state) {
        return;
    }

    HwDriveState *st = (HwDriveState *)state;
    for (int i = 0; i < HW_DRIVE_NUM_AXES; ++i) {
        const HwActuatorSpec *spec = &HW_SPECS[HW_AXIS_KIND[i]];
        HwAxisState *ax = &st->axes[i];

        if (joint_angle && isfinite(joint_angle[i])) {
            ax->theta_mech_true = joint_angle[i] * spec->gear_ratio;
            ax->theta_elec_true = hw_wrap_2pi(ax->theta_mech_true * spec->pole_pairs);
        }
        if (bias_rad && isfinite(bias_rad[i])) {
            ax->bias_rad = bias_rad[i];
            ax->flux_offset_rad =
                hw_wrap_2pi(ax->bias_rad * spec->gear_ratio * spec->pole_pairs);
        }
        if (!ax->enc_initialized) {
            hw_encoder_poweron_init(ax, spec);
        }
    }
}

void hw_drive_step(void *state,
                   const double target_nm[22],
                   const double joint_speed_rad_s[22],
                   double actual_nm[22],
                   double current_a[22],
                   double temp_c[22],
                   double stats[4]) {
    if (!state) {
        return;
    }

    HwDriveState *st = (HwDriveState *)state;

    double cmd_nm[HW_DRIVE_NUM_AXES];
    double vel_rad_s[HW_DRIVE_NUM_AXES];
    double em_torque_acc[HW_DRIVE_NUM_AXES];
    double iq_acc[HW_DRIVE_NUM_AXES];
    uint8_t axis_saturated[HW_DRIVE_NUM_AXES];

    for (int i = 0; i < HW_DRIVE_NUM_AXES; ++i) {
        const HwActuatorSpec *spec = &HW_SPECS[HW_AXIS_KIND[i]];
        HwAxisState *ax = &st->axes[i];

        if (!ax->enc_initialized) {
            hw_encoder_poweron_init(ax, spec);
        }

        double t_val = target_nm ? target_nm[i] : 0.0;
        double v_val = joint_speed_rad_s ? joint_speed_rad_s[i] : 0.0;
        cmd_nm[i] = isfinite(t_val) ? t_val : 0.0;
        vel_rad_s[i] = isfinite(v_val) ? v_val : 0.0;
        em_torque_acc[i] = 0.0;
        iq_acc[i] = 0.0;
        axis_saturated[i] = 0;
    }

    double r_bus = HW_BUS_RESISTANCE_OHM * st->resistance_scale;
    if (r_bus < 1e-4) {
        r_bus = 1e-4;
    }
    double tau_bus = r_bus * HW_BUS_CAPACITANCE_F;
    double x_bus = HW_PWM_DT / tau_bus;
    double bus_decay = exp(-x_bus);
    double bus_avg_factor = (x_bus > 1e-4) ? ((1.0 - bus_decay) / x_bus)
                                           : (1.0 - 0.5 * x_bus + (x_bus * x_bus) / 6.0);

    double step_batt_energy_j = 0.0;

    for (int f = 0; f < HW_FOC_SUBSTEPS; ++f) {
        /* 10 kHz FOC update across all 22 independent motor controllers. */
        for (int i = 0; i < HW_DRIVE_NUM_AXES; ++i) {
            const HwActuatorSpec *spec = &HW_SPECS[HW_AXIS_KIND[i]];
            if (hw_foc_update(&st->axes[i], spec, cmd_nm[i])) {
                axis_saturated[i] = 1;
            }
        }

        /* Two 20 kHz PWM switching cycles per 10 kHz FOC update. */
        for (int p = 0; p < HW_PWM_PER_FOC; ++p) {
            double total_bus_load_a = 0.0;
            double v_bus_now = st->bus_volts;
            int latch_enc = (p == 0);

            for (int i = 0; i < HW_DRIVE_NUM_AXES; ++i) {
                const HwActuatorSpec *spec = &HW_SPECS[HW_AXIS_KIND[i]];
                HwPwmCycleResult res = hw_pwm_cycle(
                    &st->axes[i], spec, vel_rad_s[i], v_bus_now, st->resistance_scale, latch_enc);
                em_torque_acc[i] += res.em_torque_joint_nm;
                iq_acc[i] += res.avg_iq_a;
                total_bus_load_a += res.bus_current_a;
            }

            /* Exact exponential update of shared 6S battery and DC link capacitor. */
            double v_eq = st->open_circuit_volts - r_bus * total_bus_load_a;
            double v_diff = v_bus_now - v_eq;
            double v_next = v_eq + v_diff * bus_decay;
            double v_avg = v_eq + v_diff * bus_avg_factor;

            if (v_next > st->bus_clamp_volts) {
                v_next = st->bus_clamp_volts;
                if (v_avg > st->bus_clamp_volts) {
                    v_avg = st->bus_clamp_volts;
                }
            } else if (v_next < HW_BUS_MIN_V) {
                v_next = HW_BUS_MIN_V;
                if (v_avg < HW_BUS_MIN_V) {
                    v_avg = HW_BUS_MIN_V;
                }
            }

            st->bus_volts = v_next;

            double i_batt_avg = (st->open_circuit_volts - v_avg) / r_bus;
            double p_batt_w = st->open_circuit_volts * i_batt_avg;
            step_batt_energy_j += p_batt_w * HW_PWM_DT;
        }

        /* 10 kHz sensor completion boundary: AS5600 I2C and ADC phase currents. */
        st->foc_tick_count += 1U;
        for (int i = 0; i < HW_DRIVE_NUM_AXES; ++i) {
            const HwActuatorSpec *spec = &HW_SPECS[HW_AXIS_KIND[i]];
            hw_controller_sensor_update(&st->axes[i], spec);
        }
    }

    /* Update NTC RC filter every 0.5 ms step and sample ADC1_IN5 at 1 kHz (every 10 FOC ticks). */
    int sample_temp_now = ((st->foc_tick_count % HW_TEMP_SAMPLE_FOC_DIV) == 0U);
    for (int i = 0; i < HW_DRIVE_NUM_AXES; ++i) {
        hw_ntc_analog_and_adc_update(&st->axes[i], HW_DRIVE_STEP_DT, sample_temp_now);
    }

    st->net_energy_j += step_batt_energy_j;

    int sat_count = 0;
    for (int i = 0; i < HW_DRIVE_NUM_AXES; ++i) {
        const HwActuatorSpec *spec = &HW_SPECS[HW_AXIS_KIND[i]];
        double em_avg = em_torque_acc[i] / (double)HW_PWM_PER_STEP;
        double iq_avg = iq_acc[i] / (double)HW_PWM_PER_STEP;
        double out_nm = hw_apply_gearbox_and_loss(spec, em_avg, vel_rad_s[i]);

        if (actual_nm) {
            actual_nm[i] = out_nm;
        }
        if (current_a) {
            current_a[i] = iq_avg;
        }
        if (temp_c) {
            temp_c[i] = st->axes[i].temp_winding_c;
        }
        sat_count += (int)axis_saturated[i];
    }

    if (stats) {
        stats[HW_DRIVE_STAT_BUS_VOLTS] = st->bus_volts;
        stats[HW_DRIVE_STAT_BATTERY_POWER_W] = step_batt_energy_j / HW_DRIVE_STEP_DT;
        stats[HW_DRIVE_STAT_NET_ENERGY_J] = st->net_energy_j;
        stats[HW_DRIVE_STAT_SATURATED_AXES] = (double)sat_count;
    }
}

void hw_drive_feedback(const void *state,
                       double q_meas[22],
                       double dq_meas[22],
                       double iq_meas[22],
                       double bus_meas[22],
                       double temp_meas[22],
                       uint16_t raw[22][6]) {
    if (!state) {
        return;
    }

    const HwDriveState *st = (const HwDriveState *)state;
    for (int i = 0; i < HW_DRIVE_NUM_AXES; ++i) {
        const HwActuatorSpec *spec = &HW_SPECS[HW_AXIS_KIND[i]];
        const HwAxisState *ax = &st->axes[i];

        if (q_meas) {
            q_meas[i] = ax->enc_pos_motor_rad / spec->gear_ratio;
        }
        if (dq_meas) {
            dq_meas[i] = ax->enc_vel_motor_rad_s / spec->gear_ratio;
        }
        if (iq_meas) {
            iq_meas[i] = ax->iq_meas;
        }
        if (bus_meas) {
            bus_meas[i] = ax->vbus_measured;
        }
        if (temp_meas) {
            temp_meas[i] = ax->temp_board_meas_c;
        }
        if (raw) {
            raw[i][HW_DRIVE_RAW_IA] = ax->raw_current_adc[0];
            raw[i][HW_DRIVE_RAW_IB] = ax->raw_current_adc[1];
            raw[i][HW_DRIVE_RAW_IC] = ax->raw_current_adc[2];
            raw[i][HW_DRIVE_RAW_VBUS] = ax->raw_vbus_adc;
            raw[i][HW_DRIVE_RAW_TEMP] = ax->raw_temp_adc;
            raw[i][HW_DRIVE_RAW_ENCODER] = ax->enc_raw;
        }
    }
}
