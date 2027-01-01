/* SPDX-License-Identifier: Apache-2.0 */
#include <errno.h>
#include <math.h>
#include <string.h>
#include "frames.h"

enum { TPDO2 = 5, RPDO2 = 6, TPDO3 = 7, RPDO3 = 8, TSDO = 11, RSDO = 12 };
#ifdef HW_PRESSURE_API
enum { STATUS_DLC = 8 };
#else
enum { STATUS_DLC = 4 };
#endif
static const uint8_t first[] = {0, 6, 12, 17, HW_AXES};
static const uint8_t nodes[] = {1, 3, 5, 7, 11, 13, 2, 4, 6, 8, 12, 14,
                                1, 3, 5, 7, 9, 2, 4, 6, 8, 10};
static const int8_t direction[] = {-1, 1, -1, -1, -1, 1, -1, 1, 1, 1, 1, 1,
                                    1, 1, 1, 1, 1, 1, 1, 1, 1, 1};

static uint32_t tag(int axis, unsigned int function, unsigned int dlc)
{
    unsigned int port = (axis >= 6) + (axis >= 12) + (axis >= 17);
    return (port << 24) | (dlc << 16) | (function << 7) | nodes[axis];
}

static float shaft_gain(int axis)
{
    int large = (axis < 12 && axis % 6 < 4) || axis == 12 || axis == 17;
    return 15.0f * (large ? 0.0919f : 0.1176f);
}

static uint32_t pack(float value)
{
    uint32_t word;
    memcpy(&word, &value, sizeof(word));
    return word;
}

static float unpack(uint32_t word)
{
    float value;
    memcpy(&value, &word, sizeof(value));
    return value;
}

void hw_report_sensors(const struct hw_input *sample, const float *pos3, const float *voltage,
                       uint32_t imu_us, struct hw_report *report)
{
    memset(report, 0, sizeof(*report));
    /* BNO085 bridge header and seven reported floats, followed by gateway registers. */
    report->imu[0] = 0x001c6575;
    memcpy(report->imu + 1, sample->quat, sizeof(sample->quat));
    memcpy(report->imu + 5, sample->gyro, sizeof(sample->gyro));
    memcpy(report->imu + 8, sample->accel, sizeof(sample->accel));
    report->imu[11] = imu_us;
    report->imu[12] = sample->elapsed_us;
    for (int j = 0; j < HW_AXES; ++j) {
        struct ax650x_can_frame *f = &report->frames[2 * j];
        f[0].tag = tag(j, TPDO2, 8);
        f[0].words[0] = pack(direction[j] * sample->q[j]);
        f[0].words[1] = pack(direction[j] * sample->dq[j]);
        f[1].tag = tag(j, TPDO3, 8);
        f[1].words[0] = pack(direction[j] * pos3[j]);
        f[1].words[1] = pack(direction[j] * sample->current[j] * shaft_gain(j));
    }
    for (int port = 0; port < HW_PORTS; ++port) {
        struct ax650x_can_frame *f = &report->frames[2 * HW_AXES + port];
        f->tag = tag(first[port], TSDO, STATUS_DLC);
        f->words[0] = pack(voltage[port]);
#ifdef HW_PRESSURE_API
        memcpy(&f->words[1],sample->pressure+port*2,4);
#endif
    }
}

int hw_decode_report(struct hw_report *report, int compass, struct hw_input *input)
{
    if ((report->imu[0] >> 31) != (uint32_t)compass) {
        return -EBADMSG;
    }
    report->imu[0] &= 0x7fffffff;
    return hw_sensors(report, input);
}

int hw_sensors(const struct hw_report *report, struct hw_input *input)
{
    if (report->imu[0] != 0x001c6575 || report->imu[12] - report->imu[11] > 15000) {
        return -ETIMEDOUT;
    }
    memcpy(input->quat, report->imu + 1, sizeof(input->quat));
    memcpy(input->gyro, report->imu + 5, sizeof(input->gyro));
    memcpy(input->accel, report->imu + 8, sizeof(input->accel));
    input->elapsed_us = report->imu[12];
#ifdef HW_RANGE_API
    memcpy(input->range_mm, report->imu + 13, sizeof(input->range_mm));
    input->range_us = report->imu[15];
    if (input->range_us > input->elapsed_us ||
        input->elapsed_us - input->range_us > 30000) {
        return -ETIMEDOUT;
    }
    for (int i = 0; i < 4; ++i) {
        if (input->range_mm[i] > 1500) {
            return -ERANGE;
        }
    }
#endif
    float norm = 0;
    for (int i = 0; i < 4; ++i) {
        norm += input->quat[i] * input->quat[i];
    }
    if (!(norm > 0.97f && norm < 1.03f)) {
        return -ERANGE;
    }
    for (int i = 0; i < 3; ++i) {
        if (!isfinite(input->gyro[i]) || !isfinite(input->accel[i])) {
            return -ERANGE;
        }
    }
    for (int j = 0; j < HW_AXES; ++j) {
        const struct ax650x_can_frame *f = &report->frames[2 * j];
        if (f[0].tag != tag(j, TPDO2, 8) || f[1].tag != tag(j, TPDO3, 8)) {
            return -EBADMSG;
        }
        input->q[j] = direction[j] * unpack(f[0].words[0]);
        input->dq[j] = direction[j] * unpack(f[0].words[1]);
        input->current[j] = direction[j] * unpack(f[1].words[1]) / shaft_gain(j);
        if (!isfinite(input->q[j]) || !isfinite(input->dq[j]) || !isfinite(input->current[j])) {
            return -ERANGE;
        }
    }
    input->voltage = 0;
    for (int port = 0; port < HW_PORTS; ++port) {
        const struct ax650x_can_frame *f = &report->frames[2 * HW_AXES + port];
        if (f->tag != tag(first[port], TSDO, STATUS_DLC) || !isfinite(unpack(f->words[0]))) {
            return -EBADMSG;
        }
#ifdef HW_PRESSURE_API
        if (f->words[1] & 0xf000f000U) {
            return -ERANGE;
        }
        memcpy(input->pressure + port*2, &f->words[1],4);
#endif
        input->voltage += 0.25f * unpack(f->words[0]);
    }
    return 0;
}

void hw_commands(const struct hw_output *command, struct ax650x_can_frame *frames)
{
    for (int j = 0; j < HW_AXES; ++j) {
        struct ax650x_can_frame *f = &frames[2 * j];
        f[0].tag = tag(j, RPDO2, 8);
        f[0].words[0] = pack(direction[j] * command->q[j]);
        f[0].words[1] = pack(direction[j] * command->dq[j]);
        f[1].tag = tag(j, RPDO3, 8);
        f[1].words[0] = f[0].words[0];
        f[1].words[1] = pack(direction[j] * command->feedforward[j]);
    }
    for (int port = 0; port < HW_PORTS; ++port) {
        /* Read PARAM_POWERSTAGE_BUS_VOLTAGE_MEASURED (0x100). */
        frames[2 * HW_AXES + port] = (struct ax650x_can_frame){
            tag(first[port], RSDO, 3), {0x010040, 0}
        };
    }
}

int hw_unpack_commands(const struct ax650x_can_frame *frames, struct hw_output *command)
{
    for (int j = 0; j < HW_AXES; ++j) {
        const struct ax650x_can_frame *f = &frames[2 * j];
        if (f[0].tag != tag(j, RPDO2, 8) || f[1].tag != tag(j, RPDO3, 8) ||
            f[0].words[0] != f[1].words[0]) {
            return -EBADMSG;
        }
        command->q[j] = direction[j] * unpack(f[0].words[0]);
        command->dq[j] = direction[j] * unpack(f[0].words[1]);
        command->feedforward[j] = direction[j] * unpack(f[1].words[1]);
    }
    for (int port = 0; port < HW_PORTS; ++port) {
        const struct ax650x_can_frame *f = &frames[2 * HW_AXES + port];
        if (f->tag != tag(first[port], RSDO, 3) || f->words[0] != 0x010040) {
            return -EBADMSG;
        }
    }
    return 0;
}
