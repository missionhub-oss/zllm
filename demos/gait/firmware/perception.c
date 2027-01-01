/* SPDX-License-Identifier: Apache-2.0 */
#include <zephyr/kernel.h>
#include "ax650x_camera.h"
#include "perception.h"

static K_THREAD_STACK_DEFINE(vision_stack, 8192);
static struct k_thread worker;
static const struct device *const camera = DEVICE_DT_GET(DT_CHOSEN(zephyr_camera));
BUILD_ASSERT(DT_PROP(DT_CHOSEN(zephyr_camera), width) == HW_WIDTH);
BUILD_ASSERT(DT_PROP(DT_CHOSEN(zephyr_camera), height) == HW_HEIGHT);
static struct k_spinlock lock;
static struct camera_log latest;
static struct hw_input history[16];
static uint32_t head;
static int survey_corridor;
static atomic_t processing;
static atomic_t processed;

bool perception_pending(void)
{
    return ax650x_camera_pending((uint32_t)atomic_get(&processed));
}

bool perception_busy(void)
{
    return atomic_get(&processing) != 0;
}

void perception_sample(const struct hw_input *input, struct camera_log *log)
{
    k_spinlock_key_t key = k_spin_lock(&lock);
    size_t i = head++ % ARRAY_SIZE(history);
    history[i] = *input;
    *log = latest;
    k_spin_unlock(&lock, key);
}

static bool at_exposure(uint32_t exposure, struct hw_input *sample)
{
    bool found = false;
    k_spinlock_key_t key = k_spin_lock(&lock);
    for (uint32_t i = 0; i < MIN(head, ARRAY_SIZE(history)); ++i) {
        size_t index = (head - i - 1) % ARRAY_SIZE(history);
        uint32_t t = history[index].elapsed_us;
        if (t <= exposure) {
            *sample = history[index];
            found = exposure - t < 8000;
            break;
        }
    }
    k_spin_unlock(&lock, key);
    return found;
}

static void process_images(void *a, void *b, void *c)
{
    while (true) {
        struct video_buffer *buf;
        if (video_dequeue(camera, &buf, K_FOREVER)) {
            return;
        }
        atomic_set(&processing, 1);
        uint64_t start = k_cycle_get_64();
        const struct ax650x_frame_info *note = ax650x_camera_info(buf);
        struct camera_log output = {
            .worker_cpu = arch_curr_cpu()->id,
            .dropped = note->dropped,
            .errors = note->errors,
            .slot = buf->index,
        };
        struct hw_input sample;
        if (buf->bytesused == HW_RGB_BYTES &&
            at_exposure(note->captured_us, &sample)) {
            output.sample_us = sample.elapsed_us;
            output.view.sequence = note->sequence;
            output.view.captured_us = note->captured_us;
            hw_see(buf->buffer, &sample, &output.view);
#ifdef HW_AUTO_API
            if (survey_corridor) {
                output.width_mm = hw_corridor(buf->buffer, &sample, &output.bearing_mrad);
            }
#endif
        }
        uint64_t end = k_cycle_get_64();
        output.compute_us = k_cyc_to_us_ceil32(end - start);
        output.completed_cycles = (uint32_t)end;
        k_spinlock_key_t key = k_spin_lock(&lock);
        latest = output;
        k_spin_unlock(&lock, key);
        atomic_set(&processed, note->sequence);
        atomic_clear(&processing);
        if (video_enqueue(camera, buf)) {
            printk("Camera buffer rejected\n");
            return;
        }
    }
}

int perception_start(int survey)
{
    survey_corridor = survey;
    int ret = ax650x_camera_start(camera);
    if (ret) {
        return ret;
    }
    k_tid_t tid = k_thread_create(&worker, vision_stack, K_THREAD_STACK_SIZEOF(vision_stack),
                                  process_images, NULL, NULL, NULL, K_PRIO_PREEMPT(1),
                                  0, K_FOREVER);
    ret = k_thread_cpu_pin(tid, 1);
    if (!ret) {
        k_thread_start(tid);
    }
    return ret;
}
