/* SPDX-License-Identifier: Apache-2.0 */
#include "link.h"
#include "frames.h"
#include <stddef.h>
#include <string.h>

struct hw_port {
    uint32_t rx_count, tx_count, sequence, fault;
    uint32_t reserved[4];
    uint32_t imu[16];
    uint8_t padding[160];
    struct ax650x_can_frame rx[HW_PACKETS];
    uint8_t gap[192];
    struct ax650x_can_frame tx[HW_PACKETS];
};

_Static_assert(offsetof(struct hw_port, rx) == 0x100, "RX buffer");
_Static_assert(offsetof(struct hw_port, tx) == 0x400, "TX buffer");
#ifdef HW_PRESSURE_API
_Static_assert(sizeof(struct hw_input) == 340, "Sensor layout");
#elif defined(HW_RANGE_API)
_Static_assert(sizeof(struct hw_input) == 324, "Sensor layout");
#else
_Static_assert(sizeof(struct hw_input) == 312, "Sensor layout");
#endif
_Static_assert(sizeof(struct hw_output) == 264, "Motor layout");

int hw_sensor_words(void)
{
    return (int)(sizeof(struct hw_input)/sizeof(uint32_t));
}

int hw_submit(struct hw_mailbox *io, struct hw_port *port, uint32_t seq,
              const struct hw_report *report, uint32_t count)
{
    if (count > HW_PACKETS || hw_read(&io->status) != HW_RUNNING || io->abi != HW_ABI ||
        hw_read(&io->response) + 1 != seq || hw_read(&io->request) + 1 != seq) {
        return -1;
    }
    port->rx_count = count;
    memcpy(port->imu, report->imu, sizeof(port->imu));
    memcpy(port->rx, report->frames, sizeof(port->rx[0]) * count);
    hw_publish(&port->sequence, seq);
    hw_publish(&io->request, seq);
    return 0;
}

int hw_receive(const struct hw_mailbox *io, const struct hw_port *port, uint32_t seq,
               struct hw_input *observed, struct ax650x_can_frame *tx)
{
    uint32_t ack = hw_read(&io->response);
    if (ack == seq) {
        if (port->tx_count != HW_PACKETS || port->fault) {
            return -1;
        }
        *observed = io->observed;
        memcpy(tx, port->tx, sizeof(port->tx));
        return 1;
    }
    return ack == seq - 1 && hw_read(&io->status) != HW_ERROR ? 0 : -1;
}
