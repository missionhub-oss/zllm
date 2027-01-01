/* SPDX-License-Identifier: Apache-2.0 */
#ifndef ZLLM_AX650X_GATEWAY_H
#define ZLLM_AX650X_GATEWAY_H

#include <stddef.h>
#include <stdint.h>

struct device;
enum { AX650X_SENSOR_WORDS = 16 };

struct ax650x_can_frame {
    uint32_t tag;
    uint32_t words[2];
};

void ax650x_gateway_wait(const struct device *dev);
int ax650x_gateway_read(const struct device *dev, uint32_t sensors[AX650X_SENSOR_WORDS],
                        struct ax650x_can_frame *frames, size_t count);
int ax650x_gateway_write(const struct device *dev, const struct ax650x_can_frame *frames,
                         size_t count);

#endif
