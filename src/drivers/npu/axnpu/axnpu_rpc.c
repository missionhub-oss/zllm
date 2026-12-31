/* SPDX-License-Identifier: Apache-2.0 */
#include "axnpu_rpc.h"

#include <errno.h>
#include <stdbool.h>
#include <string.h>

#ifdef __ZEPHYR__
#include <zephyr/arch/arm64/cache.h>
#include <zephyr/arch/cpu.h>
#include <zephyr/devicetree.h>
#include <zephyr/irq.h>
#include <zephyr/kernel.h>
#include <zephyr/kernel/internal/mm.h>
#include <zephyr/sys/barrier.h>

#define IVSHMEM_NODE      DT_COMPAT_GET_ANY_STATUS_OKAY(qemu_ivshmem_flat)
#define IVSHMEM_MMR_PA    DT_REG_ADDR_BY_NAME(IVSHMEM_NODE, mmr)
#define IVSHMEM_MMR_SIZE  DT_REG_SIZE_BY_NAME(IVSHMEM_NODE, mmr)
#define IVSHMEM_SHM_PA    DT_REG_ADDR_BY_NAME(IVSHMEM_NODE, shmem)
#define IVSHMEM_SHM_SIZE  DT_REG_SIZE_BY_NAME(IVSHMEM_NODE, shmem)
#define IVSHMEM_IRQ       DT_IRQN(IVSHMEM_NODE)
#define IVSHMEM_PRIO      DT_IRQ(IVSHMEM_NODE, priority)
#define IVSHMEM_FLAGS     DT_IRQ(IVSHMEM_NODE, flags)

#define IVSHMEM_REG_IVPOS    0x08U
#define IVSHMEM_REG_DOORBELL 0x0cU

BUILD_ASSERT(IVSHMEM_SHM_SIZE == ZLLM_NPU_RPC_WINDOW_SIZE,
	     "ivshmem window must match ZLLM_NPU_RPC_WINDOW_SIZE");

static K_SEM_DEFINE(doorbell, 0, 16);
static uintptr_t mmr_va;
static uint32_t local_peer_id;
static bool ivshmem_ready;

static void ivshmem_isr(const void *arg)
{
	k_sem_give((struct k_sem *)arg);
}

int axnpu_rpc_init(struct axnpu_rpc *rpc)
{
	if (!rpc) {
		return -EINVAL;
	}
	if (!ivshmem_ready) {
		void *mmr = k_mem_map_phys_guard(IVSHMEM_MMR_PA,
						 ROUND_UP(IVSHMEM_MMR_SIZE, CONFIG_MMU_PAGE_SIZE),
						 K_MEM_CACHE_NONE | K_MEM_PERM_RW |
						 K_MEM_MAP_UNINIT, false);

		if (!mmr) {
			return -ENOMEM;
		}
		mmr_va = (uintptr_t)mmr;
		local_peer_id = sys_read32(mmr_va + IVSHMEM_REG_IVPOS);
		IRQ_CONNECT(IVSHMEM_IRQ, IVSHMEM_PRIO, ivshmem_isr, &doorbell, IVSHMEM_FLAGS);
		irq_enable(IVSHMEM_IRQ);
		ivshmem_ready = true;
	}
	if (!rpc->window) {
		rpc->window = k_mem_map_phys_guard(IVSHMEM_SHM_PA, IVSHMEM_SHM_SIZE,
			K_MEM_CACHE_WB | K_MEM_PERM_RW | K_MEM_MAP_UNINIT, false);
	}
	return rpc->window ? 0 : -ENOMEM;
}

uint32_t axnpu_rpc_local_peer(void)
{
	return local_peer_id;
}

static int notify(void)
{
	uint32_t val = ((uint32_t)CONFIG_LLM_AXNPU_PEER_ID << 16) | ZLLM_NPU_RPC_VECTOR;

	barrier_dsync_fence_full();
	sys_write32(val, mmr_va + IVSHMEM_REG_DOORBELL);
	return 0;
}

static int64_t now_ms(void)
{
	return k_uptime_get();
}

static void wait_reply(int64_t remaining, bool live)
{
	k_sem_take(&doorbell, live ? K_USEC(200) : K_MSEC(MIN(remaining, 50)));
}
#else
#include <time.h>

static int64_t now_ms(void)
{
	struct timespec ts;

	clock_gettime(CLOCK_MONOTONIC, &ts);
	return (int64_t)ts.tv_sec * 1000 + ts.tv_nsec / 1000000;
}

static void wait_reply(int64_t remaining, bool live)
{
	(void)remaining;
	nanosleep(&(struct timespec){ .tv_nsec = live ? 200000 : 500000 }, NULL);
}
#endif

static void clean(void *p, size_t size)
{
#ifdef CONFIG_LLM_AXNPU_NONCOHERENT
	arch_dcache_flush_range(p, size);
#else
	(void)p;
	(void)size;
#endif
}

static void invalidate(void *p, size_t size)
{
#ifdef CONFIG_LLM_AXNPU_NONCOHERENT
	arch_dcache_invd_range(p, size);
#else
	(void)p;
	(void)size;
#endif
}

static uint32_t acquire(struct zllm_npu_rpc_index *idx)
{
	invalidate(idx, sizeof(*idx));
	return ZLLM_NPU_RPC_LE32(__atomic_load_n(&idx->value, __ATOMIC_ACQUIRE));
}

static void publish(struct zllm_npu_rpc_index *idx, uint32_t value)
{
	__atomic_store_n(&idx->value, ZLLM_NPU_RPC_LE32(value), __ATOMIC_RELEASE);
	clean(idx, sizeof(*idx));
}

void axnpu_rpc_reset(struct axnpu_rpc *rpc)
{
	struct zllm_npu_rpc_header *h = &rpc->window->header;

	rpc->generation = zllm_npu_rpc_reset(h, rpc->generation);
	clean(h, sizeof(*h));
	rpc->sequence = 0;
}

static int consume(struct axnpu_rpc *rpc, struct zllm_npu_rpc_msg *msg)
{
	struct zllm_npu_rpc_control *w = rpc->window;
	struct zllm_npu_rpc_header *h = &w->header;
	uint32_t tail = acquire(&h->rx_tail);
	uint32_t count = acquire(&h->rx_head) - tail;

	if (count > ZLLM_NPU_RPC_RING_SIZE) {
		return -EPROTO;
	}
	while (count--) {
		struct zllm_npu_rpc_msg *slot = &w->rx[tail % ZLLM_NPU_RPC_RING_SIZE];

		invalidate(slot, sizeof(*slot));
		struct zllm_npu_rpc_msg reply = *slot;

		publish(&h->rx_tail, ++tail);
		if (ZLLM_NPU_RPC_LE64(reply.generation) != rpc->generation ||
		    ZLLM_NPU_RPC_LE64(reply.request_id) != rpc->sequence) {
			continue;
		}
		if (ZLLM_NPU_RPC_LE16(reply.command) != msg->command ||
		    reply.flags || reply.payload_size || reply.payload_offset ||
		    ZLLM_NPU_RPC_LE64(reply.session_id) != msg->session_id ||
		    ZLLM_NPU_RPC_LE64(reply.model_id) != msg->model_id) {
			return -EPROTO;
		}
		msg->status = (int32_t)ZLLM_NPU_RPC_LE32(reply.status);
		msg->arg0 = ZLLM_NPU_RPC_LE64(reply.arg0);
		msg->arg1 = ZLLM_NPU_RPC_LE64(reply.arg1);
		return msg->status > 0 ? -EPROTO : 0;
	}
	return -EAGAIN;
}

static int drain_stream(struct zllm_npu_rpc_decode_stream_hdr *sh,
			struct axnpu_rpc_stream *stream, const struct zllm_npu_rpc_msg *reply)
{
	invalidate(sh, sizeof(*sh));
	if (ZLLM_NPU_RPC_LE32(__atomic_load_n(&sh->magic, __ATOMIC_ACQUIRE)) !=
	    ZLLM_NPU_RPC_MAGIC) {
		/* The daemon may reject a request before opening the stream. */
		return reply && !reply->status ? -EPROTO : 0;
	}
	uint32_t count = ZLLM_NPU_RPC_LE32(__atomic_load_n(&sh->count, __ATOMIC_ACQUIRE));

	if (count < stream->count || count > stream->limit) {
		return -EPROTO;
	}
	if (reply) {
		if (ZLLM_NPU_RPC_LE32(__atomic_load_n(&sh->done, __ATOMIC_ACQUIRE)) != 1 ||
		    reply->arg0 != count || reply->arg1 != ZLLM_NPU_RPC_LE32(sh->stop_reason) ||
		    reply->arg1 > ZLLM_NPU_RPC_STOP_KV_LIMIT ||
		    reply->status != (int32_t)ZLLM_NPU_RPC_LE32(sh->status)) {
			return -EPROTO;
		}
		bool exhausted = reply->arg1 == ZLLM_NPU_RPC_STOP_MAX_TOKENS;

		if (!reply->status && exhausted != (count == stream->limit)) {
			return -EPROTO;
		}
	}
	if (count > stream->count) {
		invalidate(sh->tokens + stream->count, (count - stream->count) * sizeof(uint32_t));
		if (stream->on_token) {
			for (uint32_t i = stream->count; i < count; ++i) {
				stream->on_token(ZLLM_NPU_RPC_LE32(sh->tokens[i]), stream->user);
			}
		}
		stream->count = count;
	}
	return 0;
}

int axnpu_rpc_call_stream(struct axnpu_rpc *rpc, struct zllm_npu_rpc_msg *msg,
			  const void *payload, uint32_t size, int timeout_ms,
			  struct axnpu_rpc_stream *stream)
{
	struct zllm_npu_rpc_control *w = rpc->window;
	uint32_t offset = size ? ZLLM_NPU_RPC_TX_BEGIN : 0;

	if (!w || !rpc->generation || !msg || (size && !payload) ||
	    !zllm_npu_rpc_payload_valid(1, offset, size) || timeout_ms <= 0) {
		return -EINVAL;
	}
	struct zllm_npu_rpc_header *h = &w->header;

	invalidate(h, ZLLM_NPU_RPC_CACHE_LINE);
	if (ZLLM_NPU_RPC_LE32(__atomic_load_n(&h->magic, __ATOMIC_ACQUIRE)) !=
	    ZLLM_NPU_RPC_MAGIC || ZLLM_NPU_RPC_LE64(h->generation) != rpc->generation ||
	    ZLLM_NPU_RPC_LE16(h->abi_major) != ZLLM_NPU_RPC_ABI_MAJOR ||
	    ZLLM_NPU_RPC_LE32(h->window_size) != ZLLM_NPU_RPC_WINDOW_SIZE ||
	    ZLLM_NPU_RPC_LE32(h->ring_size) != ZLLM_NPU_RPC_RING_SIZE) {
		return -EPROTO;
	}
	uint32_t head = acquire(&h->tx_head);
	uint32_t pending = head - acquire(&h->tx_tail);

	if (pending > ZLLM_NPU_RPC_RING_SIZE) {
		return -EPROTO;
	}
	if (pending == ZLLM_NPU_RPC_RING_SIZE || (pending && size)) {
		return -EBUSY;
	}
	if (stream) {
		struct zllm_npu_rpc_decode_stream_hdr *sh = zllm_npu_rpc_stream(w);

		if (msg->command != ZLLM_NPU_RPC_DECODE_BATCH || !stream->limit ||
		    stream->limit > ZLLM_NPU_RPC_STREAM_CAPACITY) {
			return -EINVAL;
		}
		stream->count = 0;
		__atomic_store_n(&sh->magic, 0, __ATOMIC_RELEASE);
		clean(sh, sizeof(*sh));
	}
	if (size) {
		void *dst = (uint8_t *)w + offset;

		memcpy(dst, payload, size);
		clean(dst, size);
	}
	struct zllm_npu_rpc_msg *slot = &w->tx[head % ZLLM_NPU_RPC_RING_SIZE];

	msg->request_id = ++rpc->sequence;
	msg->generation = rpc->generation;
	*slot = (struct zllm_npu_rpc_msg){
		.generation = ZLLM_NPU_RPC_LE64(msg->generation),
		.request_id = ZLLM_NPU_RPC_LE64(msg->request_id),
		.session_id = ZLLM_NPU_RPC_LE64(msg->session_id),
		.model_id = ZLLM_NPU_RPC_LE64(msg->model_id),
		.command = ZLLM_NPU_RPC_LE16(msg->command),
		.payload_offset = ZLLM_NPU_RPC_LE32(offset),
		.payload_size = ZLLM_NPU_RPC_LE32(size),
		.arg0 = ZLLM_NPU_RPC_LE64(msg->arg0),
		.arg1 = ZLLM_NPU_RPC_LE64(msg->arg1),
	};
	clean(slot, sizeof(*slot));
	publish(&h->tx_head, head + 1);
	int64_t deadline = now_ms() + timeout_ms;
	int rc;

#ifdef __ZEPHYR__
	rc = notify();
	if (rc && rc != -EAGAIN) {
		return rc;
	}
#endif
	for (;;) {
		rc = consume(rpc, msg);
		if (stream && (!rc || rc == -EAGAIN)) {
			uint32_t before = stream->count;
			int err = drain_stream(zllm_npu_rpc_stream(w), stream, rc ? NULL : msg);

			if (err) {
				return err;
			}
			/* Bound stalls per decode step, even for long generations. */
			if (stream->count != before) {
				deadline = now_ms() + timeout_ms;
			}
		}
		if (rc != -EAGAIN) {
			return rc ? rc : msg->status;
		}
		int64_t remaining = deadline - now_ms();

		if (remaining <= 0) {
			return -ETIMEDOUT;
		}
		wait_reply(remaining, stream && stream->on_token);
	}
}

int axnpu_rpc_call(struct axnpu_rpc *rpc, struct zllm_npu_rpc_msg *msg,
		   const void *payload, uint32_t size, int timeout_ms)
{
	return axnpu_rpc_call_stream(rpc, msg, payload, size, timeout_ms, NULL);
}
