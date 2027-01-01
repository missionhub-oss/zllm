/* SPDX-License-Identifier: Apache-2.0 */
#include <assert.h>
#include <math.h>
#include <stdint.h>
#include <stdio.h>
#include <stdlib.h>
#include "drive.h"

int main(void)
{
    void *drive = calloc(1, hw_drive_size());
    const double quantum = 6.283185307179586 / (15 * 4096);
    double q[22] = {-1.30}, bias[22] = {0.00071};
    float home[22] = {-1.30f};
    double cmd[22] = {0}, dq[22] = {0}, tau[22], amps[22], temperature[22], stats[4];
    double position[22], velocity[22], measured[22], volts[22], board[22];
    uint16_t code[22][6];
    assert(drive);
    hw_drive_init(drive, 22.2, 1.0);
    hw_drive_home(drive, home);
    hw_drive_anchor(drive, q, bias);
    hw_drive_feedback(drive, position, velocity, measured, volts, board, code);
    assert(fabs(position[0] - q[0] - bias[0]) <= quantum / 2);
    assert(code[0][HW_DRIVE_RAW_IA] == 2048 && fabs(volts[0] - 22.2) < 0.005);
    assert(fabs(board[0] - 25.0) < 0.1);

    /* A dynamometer holds the rotor at rest for a pair of opposite torque steps. */
    cmd[0] = 10;
    cmd[1] = -10;
    for (int i = 0; i < 100; ++i) {
        hw_drive_step(drive, cmd, dq, tau, amps, temperature, stats);
    }
    hw_drive_feedback(drive, position, velocity, measured, volts, board, code);
    assert(fabs(tau[0] - 10) < 0.3 && fabs(tau[1] + 10) < 0.3);
    assert(measured[0] > 6 && measured[1] < -6);
    assert(stats[0] < 22.2 && stats[2] > 0);
    printf("Static torque %.3f / %.3f Nm, bus %.3f V\n", tau[0], tau[1], stats[0]);

    /* Traverse several complete motor revolutions in each direction. */
    cmd[0] = cmd[1] = 0;
    double worst = 0;
    for (int i = 0; i < 2000; ++i) {
        dq[0] = i < 1000 ? 4.0 : -4.0;
        hw_drive_anchor(drive, q, bias);
        hw_drive_step(drive, cmd, dq, tau, amps, temperature, stats);
        hw_drive_feedback(drive, position, velocity, measured, volts, board, code);
        q[0] += dq[0] * HW_DRIVE_STEP_DT;
        double expected = q[0] + bias[0] - 75e-6 * dq[0];
        worst = fmax(worst, fabs(expected - position[0]));
        for (int j = 0; j < 6; ++j) {
            assert(code[0][j] < 4096);
        }
    }
    assert(worst <= quantum * 0.501 && fabs(velocity[0] + 4) < 0.12);
    printf("Maximum encoder error %.7f rad\n", worst);

    /* Check regeneration against mechanical power at a fixed shaft speed. */
    hw_drive_init(drive, 22.2, 1.0);
    for (int i = 0; i < 4; ++i) {
        dq[i] = 5.0;
        cmd[i] = -12.0;
    }
    for (int i = 0; i < 200; ++i) {
        hw_drive_step(drive, cmd, dq, tau, amps, temperature, stats);
    }
    double mechanical = 0;
    for (int i = 0; i < 4; ++i) {
        mechanical += tau[i] * dq[i];
    }
    assert(stats[1] < 0 && stats[1] > mechanical && stats[0] > 22.2);
    printf("Braking %.1f W, battery %.1f W\n", mechanical, stats[1]);
    free(drive);
    return 0;
}
