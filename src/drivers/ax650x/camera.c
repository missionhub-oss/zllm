/* SPDX-License-Identifier: Apache-2.0 */
#define DT_DRV_COMPAT zllm_ax650x_camera

#include <zephyr/drivers/video.h>
#include <zephyr/irq.h>
#include <zephyr/kernel.h>
#include <zephyr/sys/device_mmio.h>
#include <zephyr/sys/sys_io.h>
#include "video_common.h"
#include "ax650x_camera.h"

enum {
    ID = 0x00, CONTROL = 0x04, STATUS = 0x08, ADDRESS_LOW = 0x0c,
    ADDRESS_HIGH = 0x10, CAPACITY = 0x14, SEQUENCE = 0x18,
    CAPTURE_US = 0x1c, LENGTH = 0x20, DROPPED = 0x24, SHAPE = 0x28,
    DONE = BIT(0), ERROR = BIT(1),
};

#define POOL DT_INST_PHANDLE(0, memory_region)
#define SLOT_SIZE (DT_REG_SIZE(POOL) / 2)
#define WIDTH DT_INST_PROP(0, width)
#define HEIGHT DT_INST_PROP(0, height)
#define RGB_BYTES (WIDTH * HEIGHT * 3)
BUILD_ASSERT(DT_NUM_INST_STATUS_OKAY(DT_DRV_COMPAT) == 1);
BUILD_ASSERT(SLOT_SIZE >= RGB_BYTES);
BUILD_ASSERT(CONFIG_VIDEO_BUFFER_POOL_NUM_MAX >= 2);

DEVICE_MMIO_TOPLEVEL_STATIC(receiver, DT_DRV_INST(0));
static K_FIFO_DEFINE(completed);
static struct k_spinlock lock;
static struct video_buffer *active, *next;
static struct ax650x_frame_info notes[CONFIG_VIDEO_BUFFER_POOL_NUM_MAX];
static uint32_t errors;
static bool streaming;

static int get_format(const struct device *dev, struct video_format *fmt)
{
    if (fmt->type != VIDEO_BUF_TYPE_OUTPUT) {
        return -EINVAL;
    }
    fmt->pixelformat = VIDEO_PIX_FMT_RGB24;
    fmt->width = WIDTH;
    fmt->height = HEIGHT;
    return video_estimate_fmt_size(fmt);
}

static int set_format(const struct device *dev, struct video_format *fmt)
{
    if (fmt->pixelformat != VIDEO_PIX_FMT_RGB24 || fmt->width != WIDTH ||
        fmt->height != HEIGHT) {
        return -ENOTSUP;
    }
    return get_format(dev, fmt);
}

static int get_caps(const struct device *dev, struct video_caps *caps)
{
    static const struct video_format_cap formats[] = {
        {VIDEO_PIX_FMT_RGB24, WIDTH, WIDTH, HEIGHT, HEIGHT, 1, 1}, {0},
    };
    if (caps->type != VIDEO_BUF_TYPE_OUTPUT) {
        return -EINVAL;
    }
    caps->format_caps = formats;
    caps->min_vbuf_count = 2;
    caps->buf_align = SLOT_SIZE;
    return 0;
}

static void arm_receiver(void)
{
    mm_reg_t mmio = DEVICE_MMIO_TOPLEVEL_GET(receiver);
    if (active && streaming) {
        uintptr_t address = (uintptr_t)active->buffer;
        sys_write32((uint32_t)address, mmio + ADDRESS_LOW);
        sys_write32(address >> 32, mmio + ADDRESS_HIGH);
        sys_write32(active->size, mmio + CAPACITY);
        sys_write32(1, mmio + CONTROL);
    } else {
        sys_write32(0, mmio + CONTROL);
    }
}

static int enqueue(const struct device *dev, struct video_buffer *buf)
{
    uintptr_t offset = (uintptr_t)buf->buffer - DT_REG_ADDR(POOL);
    if (buf->type != VIDEO_BUF_TYPE_OUTPUT || buf->size < RGB_BYTES ||
        buf->size > SLOT_SIZE || (offset != 0 && offset != SLOT_SIZE)) {
        return -EINVAL;
    }
    k_spinlock_key_t key = k_spin_lock(&lock);
    int ret = 0;
    if (next || buf == active) {
        ret = -EBUSY;
    } else if (active) {
        next = buf;
    } else {
        active = buf;
        arm_receiver();
    }
    k_spin_unlock(&lock, key);
    return ret;
}

static int dequeue(const struct device *dev, struct video_buffer **buf, k_timeout_t timeout)
{
    *buf = k_fifo_get(&completed, timeout);
    return *buf ? 0 : -EAGAIN;
}

static int set_stream(const struct device *dev, bool enable, enum video_buf_type type)
{
    if (type != VIDEO_BUF_TYPE_OUTPUT) {
        return -EINVAL;
    }
    k_spinlock_key_t key = k_spin_lock(&lock);
    int ret = 0;
    if (enable && !active) {
        ret = -ENOBUFS;
    } else {
        streaming = enable;
        arm_receiver();
    }
    k_spin_unlock(&lock, key);
    return ret;
}

static void frame_isr(const void *arg)
{
    mm_reg_t mmio = DEVICE_MMIO_TOPLEVEL_GET(receiver);
    k_spinlock_key_t key = k_spin_lock(&lock);
    uint32_t status = sys_read32(mmio + STATUS) & (DONE | ERROR);
    struct video_buffer *buf = status && streaming ? active : NULL;
    if (buf) {
        uint32_t size = sys_read32(mmio + LENGTH);
        if (status != DONE || size != RGB_BYTES) {
            ++errors;
            size = 0;
        }
        notes[buf->index] = (struct ax650x_frame_info){
            .sequence = sys_read32(mmio + SEQUENCE),
            .captured_us = sys_read32(mmio + CAPTURE_US),
            .dropped = sys_read32(mmio + DROPPED),
            .errors = errors,
        };
        buf->bytesused = size;
        buf->timestamp = k_uptime_get_32();
        active = next;
        next = NULL;
        arm_receiver();
    }
    sys_write32(status, mmio + STATUS);
    k_spin_unlock(&lock, key);
    if (buf) {
        k_fifo_put(&completed, buf);
    }
}

static int camera_init(const struct device *dev)
{
    DEVICE_MMIO_TOPLEVEL_MAP(receiver, K_MEM_CACHE_NONE);
    mm_reg_t mmio = DEVICE_MMIO_TOPLEVEL_GET(receiver);
    if (sys_read32(mmio + ID) != 0x43414d31 ||
        sys_read32(mmio + SHAPE) != (HEIGHT << 16 | WIDTH)) {
        return -ENODEV;
    }
    sys_write32(0, mmio + CONTROL);
    IRQ_CONNECT(DT_INST_IRQN(0), DT_INST_IRQ(0, priority), frame_isr,
                NULL, DT_INST_IRQ(0, flags));
    irq_enable(DT_INST_IRQN(0));
    return 0;
}

static DEVICE_API(video, camera_api) = {
    .set_format = set_format,
    .get_format = get_format,
    .get_caps = get_caps,
    .enqueue = enqueue,
    .dequeue = dequeue,
    .set_stream = set_stream,
};

DEVICE_DT_INST_DEFINE(0, camera_init, NULL, NULL, NULL, POST_KERNEL,
                      CONFIG_VIDEO_INIT_PRIORITY, &camera_api);
VIDEO_DEVICE_DEFINE(front, DEVICE_DT_INST_GET(0), NULL);

const struct ax650x_frame_info *ax650x_camera_info(const struct video_buffer *buffer)
{
    return &notes[buffer->index];
}

bool ax650x_camera_pending(uint32_t processed)
{
    mm_reg_t mmio = DEVICE_MMIO_TOPLEVEL_GET(receiver);

    /* The receiver clears LENGTH on transfer and publishes it with DONE. */
    if (!streaming) {
        return false;
    }
    uint32_t size = sys_read32(mmio + LENGTH);
    uint32_t sequence = sys_read32(mmio + SEQUENCE);
    return sequence != processed || (!size && sequence != 0);
}

int ax650x_camera_start(const struct device *dev)
{
    struct video_format format = {
        .type = VIDEO_BUF_TYPE_OUTPUT,
        .pixelformat = VIDEO_PIX_FMT_RGB24,
        .width = WIDTH,
        .height = HEIGHT,
    };
    if (!device_is_ready(dev) || video_set_format(dev, &format)) {
        return -ENODEV;
    }
    for (int i = 0; i < 2; ++i) {
        uint8_t *addr = (uint8_t *)DT_REG_ADDR(POOL) + i * SLOT_SIZE;
        struct video_buffer *buf = video_import_buffer(addr, format.size);
        if (!buf) {
            return -ENOMEM;
        }
        buf->type = format.type;
        int ret = video_enqueue(dev, buf);
        if (ret) {
            return ret;
        }
    }
    return video_stream_start(dev, format.type);
}
