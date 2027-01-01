/* SPDX-License-Identifier: Apache-2.0 */
#include "network.h"
#include "drive.h"
#include <errno.h>
#include <math.h>
#include <string.h>

/* Standard frame at 1 Mbit/s including intermission and bit stuffing allowance. */
enum { SLOT_NS = 135000, MECH_NS = 500000, QUEUE_SIZE = 64 };
enum action { SET_POS, REPORT_POS, SET_TORQUE, REPORT_TORQUE, REQUEST_BUS, REPORT_BUS };

struct event {
    uint64_t when, issued;
    enum action type;
    int axis;
    float value, velocity;
};

struct line {
    uint64_t available;
    struct event pending[QUEUE_SIZE];
    unsigned int head, count;
    float position, value;
#ifdef HW_PRESSURE_API
    uint16_t pressure[2];
#endif
    uint64_t sample;
};

struct network {
    uint64_t now;
    struct line lines[HW_PORTS];
    struct hw_output target;
    struct hw_input feedback;
    float volts[HW_PORTS], pos3[HW_AXES];
    uint64_t last[HW_AXES];
    uint32_t enabled;
    struct hw_capture prior;
#ifdef HW_PRESSURE_API
    uint16_t pressure[8];
#endif
};

#ifdef HW_PRESSURE_API
void hw_pressure_sample(void *state, const uint16_t readings[8])
{
    struct network *net = state;
    memcpy(net->pressure,readings,sizeof(net->pressure));
}
#endif

size_t hw_network_size(void) { return sizeof(struct network); }
size_t hw_telemetry_size(void) { return sizeof(struct hw_telemetry); }

static const int first[] = {0, 6, 12, 17, 22};

static void capture(void *drive, struct hw_capture *s)
{
    hw_drive_feedback(drive, s->angle, s->velocity, s->current, s->bus, s->temperature, s->codes);
}

void hw_network_init(void *state, void *drive, const double *position, const double *bias,
                     struct hw_telemetry *trace)
{
    struct network *net = state;
    memset(net, 0, sizeof(*net));
    memset(trace, 0, sizeof(*trace));
    hw_drive_anchor(drive, position, bias);
    capture(drive, &trace->sensors);
    net->prior = trace->sensors;
    for (int j = 0; j < HW_AXES; ++j) {
        net->feedback.q[j] = net->pos3[j] = (float)trace->sensors.angle[j];
        net->feedback.dq[j] = (float)trace->sensors.velocity[j];
        net->feedback.current[j] = (float)trace->sensors.current[j];
    }
    for (int b = 0; b < HW_PORTS; ++b) {
        net->volts[b] = (float)trace->sensors.bus[first[b]];
    }
}

static uint64_t enqueue(struct line *line, uint64_t issued, int j, enum action what,
                        float value, float velocity)
{
    unsigned int slot = (line->head + line->count) % QUEUE_SIZE;
    line->available += SLOT_NS;
    line->pending[slot] = (struct event){line->available, issued, what, j, value, velocity};
    ++line->count;
    return line->available;
}

int hw_network_dispatch(void *state, const struct ax650x_can_frame *commands, uint64_t sample_ns,
                        uint64_t dispatch_ns, uint64_t (*timestamps)[2])
{
    struct network *net = state;
    struct hw_output c;
    if (hw_unpack_commands(commands, &c)) {
        return -EBADMSG;
    }
    for (int b = 0; b < HW_PORTS; ++b) {
        struct line *line = &net->lines[b];
        if (line->count + 4 * (first[b + 1] - first[b]) + 2 > QUEUE_SIZE) {
            return -ENOBUFS;
        }
        if (line->available < dispatch_ns) {
            line->available = dispatch_ns;
        }
        for (int j = first[b]; j < first[b + 1]; ++j) {
            timestamps[j][0] = enqueue(line, sample_ns, j, SET_POS, c.q[j], c.dq[j]);
            enqueue(line, sample_ns, j, REPORT_POS, 0, 0);
            timestamps[j][1] = enqueue(line, sample_ns, j, SET_TORQUE, c.feedforward[j], 0);
            enqueue(line, sample_ns, j, REPORT_TORQUE, 0, 0);
        }
        enqueue(line, sample_ns, first[b], REQUEST_BUS, 0, 0);
        enqueue(line, sample_ns, first[b], REPORT_BUS, 0, 0);
    }
    return 0;
}

static void service(struct network *net, struct hw_telemetry *trace)
{
    for (int b = 0; b < HW_PORTS; ++b) {
        struct line *line = &net->lines[b];
        while (line->count) {
            const struct event *e = &line->pending[line->head];
            if (e->when > net->now) {
                break;
            }
            int j = e->axis;
            const struct hw_capture *s = e->when < net->now ? &net->prior : &trace->sensors;
            uint64_t sampled = e->when / MECH_NS * MECH_NS;
            switch (e->type) {
            case SET_POS:
                net->target.q[j] = e->value;
                net->target.dq[j] = e->velocity;
                net->last[j] = e->issued;
                net->enabled |= 1U << j;
                trace->applied_ns[j][0] = net->now;
                line->position = (float)s->angle[j];
                line->value = (float)s->velocity[j];
                line->sample = sampled;
                break;
            case SET_TORQUE:
                net->target.feedforward[j] = e->value;
                trace->applied_ns[j][1] = net->now;
                line->position = (float)s->angle[j];
                line->value = (float)s->current[j];
                line->sample = sampled;
                break;
            case REPORT_POS:
                net->feedback.q[j] = line->position;
                net->feedback.dq[j] = line->value;
                trace->sample_ns[j][0] = line->sample;
                trace->arrival_ns[j][0] = e->when;
                break;
            case REPORT_TORQUE:
                net->pos3[j] = line->position;
                net->feedback.current[j] = line->value;
                trace->sample_ns[j][1] = line->sample;
                trace->arrival_ns[j][1] = e->when;
                break;
            case REQUEST_BUS:
                line->value = (float)s->bus[j];
#ifdef HW_PRESSURE_API
                memcpy(line->pressure,net->pressure + 2*b,sizeof(line->pressure));
#endif
                break;
            case REPORT_BUS:
                net->volts[b] = line->value;
#ifdef HW_PRESSURE_API
                memcpy(net->feedback.pressure+2*b,line->pressure,sizeof(line->pressure));
#endif
                break;
            }
            --line->count;
            line->head = (line->head + 1) % QUEUE_SIZE;
        }
    }
}

int hw_network_step(void *state, void *drive, const double *position, const double *speed,
                    const double *bias, struct hw_telemetry *trace, int electric)
{
    struct network *net = state;
    hw_drive_anchor(drive, position, bias);
    capture(drive, &trace->sensors);
    service(net, trace);
    struct hw_output setpoint = net->target;
    for (int j = 0; j < HW_AXES; ++j) {
        uint64_t age = net->now - net->last[j];
        if (age > 16000000) {
            memset(trace->torque, 0, sizeof(trace->torque));
            return -ETIMEDOUT;
        }
        setpoint.q[j] += (float)(age * 1e-9 * setpoint.dq[j]);
    }
    hw_servo(&setpoint, trace->sensors.angle, trace->sensors.velocity, 0.0, trace->torque);
    for (int j = 0; j < HW_AXES; ++j) {
        if (!(net->enabled & (1U << j))) {
            trace->torque[j] = 0;
        }
    }
    net->prior = trace->sensors;
    hw_drive_step(drive, trace->torque, speed, trace->actual, trace->current, trace->winding,
                  trace->stats);
    if (!electric) {
        memcpy(trace->actual, trace->torque, sizeof(trace->actual));
    }
    net->now += MECH_NS;
    capture(drive, &trace->sensors);
    service(net, trace);
    return 0;
}

int hw_network_measure(void *state, const struct hw_telemetry *trace, const float *imu,
                       uint32_t imu_us, uint32_t now_us, struct hw_report *report)
{
    struct network *net = state;
    for (int j = 0; j < HW_AXES; ++j) {
        for (int k = 0; k < 2; ++k) {
            if (now_us - trace->sample_ns[j][k] / 1000 > 16000) {
                return -ETIMEDOUT;
            }
        }
    }
    net->feedback.elapsed_us = now_us;
    memcpy(net->feedback.quat, imu, 4 * sizeof(float));
    memcpy(net->feedback.gyro, imu + 4, 3 * sizeof(float));
    memcpy(net->feedback.accel, imu + 7, 3 * sizeof(float));
    hw_report_sensors(&net->feedback, net->pos3, net->volts, imu_us, report);
    return 0;
}
