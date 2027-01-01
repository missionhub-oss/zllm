/* SPDX-License-Identifier: Apache-2.0 */
#ifndef GAIT_CAMERA_H
#define GAIT_CAMERA_H

#include <zephyr/video/video.h>

struct frame_info {
    uint32_t sequence;
    uint32_t captured_us;
    uint32_t dropped;
    uint32_t errors;
};

int camera_start(void);
const struct frame_info *camera_info(const struct video_buffer *buffer);

#endif
