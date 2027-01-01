/* SPDX-License-Identifier: Apache-2.0 */
#ifndef ZLLM_AX650X_CAMERA_H
#define ZLLM_AX650X_CAMERA_H

#include <zephyr/video/video.h>

struct ax650x_frame_info {
    uint32_t sequence;
    uint32_t captured_us;
    uint32_t dropped;
    uint32_t errors;
};

int ax650x_camera_start(const struct device *dev);
bool ax650x_camera_pending(uint32_t processed);
const struct ax650x_frame_info *ax650x_camera_info(const struct video_buffer *buffer);

#endif
