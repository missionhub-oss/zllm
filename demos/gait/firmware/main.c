/* SPDX-License-Identifier: Apache-2.0 */
#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <string.h>
#include <zephyr/device.h>
#include <zephyr/kernel.h>
#include <zephyr/shell/shell.h>
#include "frames.h"
#include "gait.h"
#include "link.h"
#ifdef HW_VISION_API
#include "perception.h"
#endif
#include "zllm_tlog.h"

#ifdef HW_PLANNER_API
#include "planner.h"
#define walk_reference NULL
#else
extern const struct hw_reference walk_reference[];
extern const unsigned char walk_reference_end[];
#endif
#define GATEWAY DT_ALIAS(sensor_gateway)
#define MAILBOX DT_PHANDLE(GATEWAY, memory_region)
static const struct device *const gateway = DEVICE_DT_GET(GATEWAY);
static struct hw_mailbox *const link_io = (void *)DT_REG_ADDR(MAILBOX);
static struct zllm_tlog_ring trace;
static K_SEM_DEFINE(start_walk, 0, 1);
static struct gait_request request;

#ifdef HW_VISION_API
BUILD_ASSERT(offsetof(struct hw_mailbox, camera) == 108+sizeof(struct hw_input));
#ifdef HW_AUTO_API
BUILD_ASSERT(offsetof(struct hw_mailbox, navigation) == 108+sizeof(struct hw_input)+sizeof(struct camera_log));
BUILD_ASSERT(sizeof(struct hw_motion_log) == 44);
#else
BUILD_ASSERT(sizeof(struct camera_log) == 80);
#endif
#endif

static int walk_start(const struct shell *sh, size_t argc, char **argv)
{
    if (hw_read(&link_io->status) != HW_IDLE) {
        return -EBUSY;
    }
    const char *motion = argc > 1 ? argv[1] : "walk";
    const char *camera = argc > 2 ? argv[2] : "off";
    if (argc > 3 || gait_select(&request, motion, camera)) {
        shell_error(sh, "Choose a supported motion and camera mode");
        return -EINVAL;
    }
    shell_print(sh, "Camera %s", camera);
    shell_print(sh, "Motion %s", motion);
    shell_print(sh, "Starting 250 Hz joint control");
    k_sem_give(&start_walk);
    return 0;
}

static int walk_status(const struct shell *sh, size_t argc, char **argv)
{
    ARG_UNUSED(argc);
    ARG_UNUSED(argv);
    shell_print(sh, "policy %s  state %u  frames %u/%u", WALK_POLICY_ID,
                hw_read(&link_io->status), hw_read(&link_io->response), link_io->frames);
    return 0;
}

SHELL_STATIC_SUBCMD_SET_CREATE(walk_cmds,
    SHELL_CMD(start, NULL, "Start an autonomous gait", walk_start),
    SHELL_CMD(status, NULL, "Read the active policy and step count", walk_status),
    SHELL_SUBCMD_SET_END);
SHELL_SUBCMD_ADD((zllm), gait, &walk_cmds, "Humanoid gait simulation", NULL, 0, 0);

static int control_loop(void)
{
    static struct gait_app app;
#ifdef HW_MOTION_API
    uint32_t frames = HW_MAX_FRAMES;
    uint32_t capacity = HW_MAX_FRAMES;
#else
    uint32_t frames = HW_FRAMES, capacity = HW_FRAMES;
#endif
    size_t bytes = zllm_tlog_buffer_bytes(capacity);
    void *buf = (uint8_t *)link_io + HW_TRACE_OFFSET;

    BUILD_ASSERT(sizeof(struct hw_mailbox) <= HW_TRACE_OFFSET);
    if (
#ifndef HW_PLANNER_API
        (uintptr_t)walk_reference_end - (uintptr_t)walk_reference !=
        gait_reference_count() * sizeof(*walk_reference) ||
#endif
        !device_is_ready(gateway) || bytes + HW_TRACE_OFFSET > DT_REG_SIZE(MAILBOX) ||
        zllm_tlog_ring_bind(&trace, buf, bytes, false, false)) {
        hw_publish(&link_io->status, HW_ERROR);
        return -EINVAL;
    }
    link_io->abi = HW_ABI;
    link_io->frames = frames;
    link_io->hz = sys_clock_hw_cycles_per_sec();
    memcpy(link_io->policy_id, WALK_POLICY_ID, sizeof(WALK_POLICY_ID));
    printk("zLLM gait  AX650  cores=%u  timer=%u Hz  policy=%s\n",
           arch_num_cpus(), link_io->hz, WALK_POLICY_ID);
    hw_publish(&link_io->status, HW_IDLE);
    k_sem_take(&start_walk, K_FOREVER);
    if (gait_begin(&app, &request, walk_reference)) {
        hw_publish(&link_io->status, HW_ERROR);
        return -EINVAL;
    }
    frames = app.frames;
    link_io->frames = frames;
#ifdef HW_PLANNER_API
    if (planner_start(&app.session.engine)) {
        hw_publish(&link_io->status, HW_ERROR);
        return -EIO;
    }
#endif
#ifdef HW_VISION_API
    if (app.camera != CAMERA_OFF) {
        int survey = 0;
#ifdef HW_AUTO_API
        survey = gait_state(&app)->nav.enabled;
#endif
        int ret = perception_start(survey);
        if (ret) {
            printk("Camera startup failed %d\n", ret);
            hw_publish(&link_io->status, HW_ERROR);
            return ret;
        }
    }
#endif
    hw_publish(&link_io->status, HW_RUNNING);
    for (uint32_t seq = 1; seq <= frames; ++seq) {
        while (hw_read(&link_io->request) == seq - 1) {
            ax650x_gateway_wait(gateway);
        }
        if (hw_read(&link_io->request) != seq) {
            hw_publish(&link_io->status, HW_ERROR);
            return -EBADMSG;
        }
        struct hw_input input;
        struct hw_output output;
        struct hw_report report;
        struct ax650x_can_frame commands[HW_PACKETS];
        uint64_t start = k_cycle_get_64();
        if (ax650x_gateway_read(gateway, report.imu, report.frames, HW_PACKETS) ||
            hw_decode_report(&report, app.compass, &input)) {
            printk("Sensor packet rejected at %u\n", seq);
            hw_publish(&link_io->status, HW_ERROR);
            return -EIO;
        }
        const struct hw_view *view = NULL;
#ifdef HW_VISION_API
        struct camera_log log = {0};
        if (app.camera != CAMERA_OFF) {
            perception_sample(&input, &log);
            view = &log.view;
        }
        log.control_cpu = arch_curr_cpu()->id;
#endif
#ifdef HW_AUTO_API
        if (gait_state(&app)->nav.enabled && app.camera == CAMERA_ASSIST) {
            hw_set_corridor(gait_state(&app), log.width_mm, log.bearing_mrad);
        }
#endif
#ifdef HW_PLANNER_API
        if (planner_missed(&app.session.engine, input.elapsed_us / 4000)) {
            hw_publish(&link_io->status, HW_ERROR);
            return -ETIMEDOUT;
        }
#endif
        gait_step(&app, &input, view, &output);
        hw_commands(&output, commands);
        if (ax650x_gateway_write(gateway, commands, HW_PACKETS)) {
            hw_publish(&link_io->status, HW_ERROR);
            return -EIO;
        }
        uint64_t end = k_cycle_get_64();
        link_io->observed = input;
#ifdef HW_VISION_API
        log.steer_mrad = (int32_t)roundf(gait_state(&app)->steer * 1000.0f);
        log.lift_um = (int32_t)roundf(gait_state(&app)->clearance * 1000000.0f);
        link_io->camera = log;
#endif
#ifdef HW_AUTO_API
        hw_motion_report(gait_state(&app), &link_io->navigation);
#endif
        link_io->start_cycles = start;
        link_io->end_cycles = end;
        uint32_t us = k_cyc_to_us_ceil32(end - start);
        zllm_tlog_ring_push(&trace, ZLLM_TLOG_EVT_APP_RUN, 0, 0, seq, us,
                            input.elapsed_us, us > 1000000 / HW_HZ,
                            k_cyc_to_us_floor64(start));
        hw_publish(&link_io->response, seq);
#ifdef HW_PLANNER_API
        planner_wake(&app.session.engine);
#endif
    }
#ifdef HW_PLANNER_API
    planner_report();
#endif
    hw_publish(&link_io->status, HW_DONE);
    printk("zLLM gait complete  frames=%u\n", frames);
    return 0;
}

static K_THREAD_STACK_DEFINE(control_stack, 16384);
static struct k_thread motor_worker;

static void control_entry(void *a, void *b, void *c)
{
    control_loop();
}

int main(void)
{
    k_tid_t tid = k_thread_create(&motor_worker, control_stack,
                                  K_THREAD_STACK_SIZEOF(control_stack), control_entry,
                                  NULL, NULL, NULL, K_PRIO_PREEMPT(0), 0, K_FOREVER);
    int ret = k_thread_cpu_pin(tid, 0);
    if (!ret) {
        k_thread_start(tid);
    }
    return ret;
}
