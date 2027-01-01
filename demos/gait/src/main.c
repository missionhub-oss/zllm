/* SPDX-License-Identifier: Apache-2.0 */
#include <errno.h>
#include <math.h>
#include <stdint.h>
#include <string.h>
#include <zephyr/irq.h>
#include <zephyr/kernel.h>
#include <zephyr/shell/shell.h>
#include <zephyr/sys/device_mmio.h>
#include <zephyr/sys/sys_io.h>
#include "frames.h"
#include "link.h"
#include "zllm_tlog.h"

extern const struct hw_reference walk_reference[];
extern const unsigned char walk_reference_end[];
static struct hw_mailbox *const link_io = (void *)DT_REG_ADDR(DT_NODELABEL(walk_io));
static struct zllm_tlog_ring trace;
static K_SEM_DEFINE(start_walk, 0, 1);
static K_SEM_DEFINE(frame_ready, 0, 1);
DEVICE_MMIO_TOPLEVEL_STATIC(gateway, DT_NODELABEL(gateway));

#ifdef HW_VISION_API
BUILD_ASSERT(offsetof(struct hw_mailbox, camera) == 432);
BUILD_ASSERT(sizeof(struct camera_log) == 80);
static const char *const camera_modes[] = {"off", "monitor", "assist"};
static uint32_t camera_mode;
#endif

#ifdef HW_MOTION_API
static const char *const motion_names[HW_MOTIONS] = {"walk", "run", "track_walk", "track_run"};
static uint32_t selected_motion;

static uint32_t reference_offset(uint32_t mode)
{
    uint32_t offset = 0;
    for (uint32_t i = 0; i < mode; ++i) {
        offset += hw_schedule(i).frames;
    }
    return offset;
}
#endif

static int read_gateway(struct hw_input *input)
{
    mm_reg_t mmio = DEVICE_MMIO_TOPLEVEL_GET(gateway);
    struct hw_report report;
    if (sys_read32(mmio) != HW_PACKETS || sys_read32(mmio + 0x1c)) {
        return -EIO;
    }
    for (int i = 0; i < 16; ++i) {
        report.imu[i] = sys_read32(mmio + 0x20 + 4 * i);
    }
#ifdef HW_COMPASS_API
    if ((report.imu[0] >> 31) != (uint32_t)hw_use_compass(selected_motion)) {
        return -EBADMSG;
    }
    report.imu[0] &= 0x7fffffff;
#endif
    for (int i = 0; i < HW_PACKETS; ++i) {
        report.frames[i].tag = sys_read32(mmio + 0x04);
        report.frames[i].words[0] = sys_read32(mmio + 0x08);
        report.frames[i].words[1] = sys_read32(mmio + 0x0c);
    }
    return hw_sensors(&report, input);
}

static int write_gateway(const struct hw_output *command)
{
    mm_reg_t mmio = DEVICE_MMIO_TOPLEVEL_GET(gateway);
    struct hw_frame frames[HW_PACKETS];
    hw_commands(command, frames);
    for (int i = 0; i < HW_PACKETS; ++i) {
        sys_write32(frames[i].tag, mmio + 0x10);
        sys_write32(frames[i].words[0], mmio + 0x14);
        sys_write32(frames[i].words[1], mmio + 0x18);
    }
    return sys_read32(mmio + 0x1c) ? -EIO : 0;
}

static void sample_isr(const void *arg)
{
    ARG_UNUSED(arg);
    k_sem_give(&frame_ready);
}

static int walk_start(const struct shell *sh, size_t argc, char **argv)
{
    ARG_UNUSED(argc);
    ARG_UNUSED(argv);
    if (hw_read(&link_io->status) != HW_IDLE) {
        return -EBUSY;
    }
#ifdef HW_MOTION_API
    uint32_t mode = 0;
#ifdef HW_VISION_API
    camera_mode = CAMERA_OFF;
    if (argc == 3) {
        while (camera_mode < ARRAY_SIZE(camera_modes) &&
               strcmp(argv[2], camera_modes[camera_mode])) {
            ++camera_mode;
        }
        if (camera_mode >= ARRAY_SIZE(camera_modes)) {
            return -EINVAL;
        }
        --argc;
    }
    shell_print(sh, "Camera %s", camera_modes[camera_mode]);
#endif
    if (argc > 2) {
        return -EINVAL;
    }
    if (argc == 2) {
        while (mode < HW_MOTIONS && strcmp(argv[1], motion_names[mode])) {
            ++mode;
        }
        if (mode == HW_MOTIONS) {
            shell_error(sh, "Choose walk, run, track_walk or track_run");
            return -EINVAL;
        }
    }
    selected_motion = mode;
    shell_print(sh, "Motion %s", motion_names[mode]);
#endif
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
    struct hw_state state = {0};
    const struct hw_reference *plan = walk_reference;
#ifdef HW_MOTION_API
    uint32_t frames = hw_schedule(HW_WALK).frames;
    uint32_t total = reference_offset(HW_MOTIONS);
    uint32_t capacity = HW_MAX_FRAMES;
#else
    uint32_t frames = HW_FRAMES, total = HW_FRAMES, capacity = HW_FRAMES;
#endif
    size_t bytes = zllm_tlog_buffer_bytes(capacity);
    void *buf = (uint8_t *)link_io + HW_TRACE_OFFSET;

    BUILD_ASSERT(sizeof(struct hw_mailbox) <= HW_TRACE_OFFSET);
    if ((uintptr_t)walk_reference_end - (uintptr_t)walk_reference !=
        total * sizeof(*walk_reference) ||
        bytes + HW_TRACE_OFFSET > DT_REG_SIZE(DT_NODELABEL(walk_io)) ||
        zllm_tlog_ring_bind(&trace, buf, bytes, false, false)) {
        hw_publish(&link_io->status, HW_ERROR);
        return -EINVAL;
    }
    link_io->abi = HW_ABI;
    link_io->frames = frames;
    link_io->hz = sys_clock_hw_cycles_per_sec();
    DEVICE_MMIO_TOPLEVEL_MAP(gateway, K_MEM_CACHE_NONE);
    IRQ_CONNECT(DT_IRQN(DT_NODELABEL(gateway)), DT_IRQ(DT_NODELABEL(gateway), priority),
                sample_isr, NULL, DT_IRQ(DT_NODELABEL(gateway), flags));
    irq_enable(DT_IRQN(DT_NODELABEL(gateway)));
    memcpy(link_io->policy_id, WALK_POLICY_ID, sizeof(WALK_POLICY_ID));
    printk("zLLM gait  AX650  cores=%u  timer=%u Hz  policy=%s\n",
           arch_num_cpus(), link_io->hz, WALK_POLICY_ID);
    hw_publish(&link_io->status, HW_IDLE);
    k_sem_take(&start_walk, K_FOREVER);
#ifdef HW_MOTION_API
    frames = hw_set_mode(&state, selected_motion);
    plan += reference_offset(selected_motion);
    link_io->frames = frames;
#ifdef HW_VISION_API
    if (camera_mode != CAMERA_OFF) {
        int ret = perception_start();
        if (ret) {
            printk("Camera startup failed %d\n", ret);
            hw_publish(&link_io->status, HW_ERROR);
            return ret;
        }
    }
#endif
#endif
    hw_publish(&link_io->status, HW_RUNNING);
    for (uint32_t seq = 1; seq <= frames; ++seq) {
        while (hw_read(&link_io->request) == seq - 1) {
            k_sem_take(&frame_ready, K_FOREVER);
        }
        if (hw_read(&link_io->request) != seq) {
            hw_publish(&link_io->status, HW_ERROR);
            return -EBADMSG;
        }
        struct hw_input input;
        struct hw_output output;
        uint64_t start = k_cycle_get_64();
        if (read_gateway(&input)) {
            printk("Sensor packet rejected at %u\n", seq);
            hw_publish(&link_io->status, HW_ERROR);
            return -EIO;
        }
#ifdef HW_VISION_API
        struct camera_log log = {0};
        if (camera_mode != CAMERA_OFF) {
            perception_sample(&input, &log);
            if (camera_mode == CAMERA_ASSIST) {
                hw_set_view(&state, &log.view);
            }
        }
        log.control_cpu = arch_curr_cpu()->id;
#endif
        hw_control(&state, plan, &input, &output);
        if (write_gateway(&output)) {
            hw_publish(&link_io->status, HW_ERROR);
            return -EIO;
        }
        uint64_t end = k_cycle_get_64();
        link_io->observed = input;
#ifdef HW_VISION_API
        log.steer_mrad = (int32_t)roundf(state.steer * 1000.0f);
        log.lift_um = (int32_t)roundf(state.clearance * 1000000.0f);
        link_io->camera = log;
#endif
        link_io->start_cycles = start;
        link_io->end_cycles = end;
        uint32_t us = k_cyc_to_us_ceil32(end - start);
        zllm_tlog_ring_push(&trace, ZLLM_TLOG_EVT_APP_RUN, 0, 0, seq, us,
                            input.elapsed_us, us > 1000000 / HW_HZ,
                            k_cyc_to_us_floor64(start));
        hw_publish(&link_io->response, seq);
    }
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
