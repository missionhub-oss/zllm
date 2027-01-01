/* SPDX-License-Identifier: Apache-2.0 */
#include <math.h>
#include "walk.h"

void hw_servo(const struct hw_output *command, const double *q, const double *dq,
              double elapsed, double *torque)
{
    static const double kp[] = {250, 250, 280, 280, 180, 140, 65, 65, 35, 35, 20};
    static const double kd[] = {6, 6, 7, 6, 3, 2, 2, 2, 1, 1, 0.5};
    for (int j = 0; j < HW_AXES; ++j) {
        int id = j < 12 ? j % 6 : 6 + (j - 12) % 5;
        double error = (double)command->q[j] + elapsed * (double)command->dq[j] - q[j];
        double value = (double)command->feedforward[j] + kp[id] * error +
                       kd[id] * ((double)command->dq[j] - dq[j]);
        torque[j] = fmin(20.0, fmax(-20.0, value));
    }
}
