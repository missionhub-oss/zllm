/* SPDX-License-Identifier: Apache-2.0 */
#define DT_DRV_COMPAT zllm_ax650x_gateway

#include <errno.h>
#include <zephyr/device.h>
#include <zephyr/irq.h>
#include <zephyr/kernel.h>
#include <zephyr/sys/device_mmio.h>
#include <zephyr/sys/sys_io.h>
#include "ax650x_gateway.h"

struct gateway_data {
    DEVICE_MMIO_RAM;
    struct k_sem ready;
};

struct gateway_config {
    DEVICE_MMIO_ROM;
};

static void sample_isr(const void *arg)
{
    const struct device *dev = arg;
    struct gateway_data *data = dev->data;
    k_sem_give(&data->ready);
}

static int gateway_init(const struct device *dev)
{
    struct gateway_data *data = dev->data;
    k_sem_init(&data->ready, 0, 1);
    DEVICE_MMIO_MAP(dev, K_MEM_CACHE_NONE);
    IRQ_CONNECT(DT_INST_IRQN(0), DT_INST_IRQ(0, priority), sample_isr,
                DEVICE_DT_INST_GET(0), DT_INST_IRQ(0, flags));
    irq_enable(DT_INST_IRQN(0));
    return 0;
}

void ax650x_gateway_wait(const struct device *dev)
{
    struct gateway_data *data = dev->data;
    k_sem_take(&data->ready, K_FOREVER);
}

int ax650x_gateway_read(const struct device *dev, uint32_t sensors[AX650X_SENSOR_WORDS],
                        struct ax650x_can_frame *frames, size_t count)
{
    mm_reg_t mmio = DEVICE_MMIO_GET(dev);
    if (sys_read32(mmio) != count || sys_read32(mmio + 0x1c)) {
        return -EIO;
    }
    for (size_t i = 0; i < AX650X_SENSOR_WORDS; ++i) {
        sensors[i] = sys_read32(mmio + 0x20 + 4 * i);
    }
    for (size_t i = 0; i < count; ++i) {
        frames[i].tag = sys_read32(mmio + 0x04);
        frames[i].words[0] = sys_read32(mmio + 0x08);
        frames[i].words[1] = sys_read32(mmio + 0x0c);
    }
    return 0;
}

int ax650x_gateway_write(const struct device *dev, const struct ax650x_can_frame *frames,
                         size_t count)
{
    mm_reg_t mmio = DEVICE_MMIO_GET(dev);
    for (size_t i = 0; i < count; ++i) {
        sys_write32(frames[i].tag, mmio + 0x10);
        sys_write32(frames[i].words[0], mmio + 0x14);
        sys_write32(frames[i].words[1], mmio + 0x18);
    }
    return sys_read32(mmio + 0x1c) ? -EIO : 0;
}

BUILD_ASSERT(DT_NUM_INST_STATUS_OKAY(DT_DRV_COMPAT) == 1);
static struct gateway_data gateway_data;
static const struct gateway_config gateway_config = { DEVICE_MMIO_ROM_INIT(DT_DRV_INST(0)) };
DEVICE_DT_INST_DEFINE(0, gateway_init, NULL, &gateway_data, &gateway_config,
                      POST_KERNEL, CONFIG_KERNEL_INIT_PRIORITY_DEVICE, NULL);
