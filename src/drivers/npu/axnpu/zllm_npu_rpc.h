/* SPDX-License-Identifier: Apache-2.0 */
#ifndef ZLLM_NPU_RPC_H
#define ZLLM_NPU_RPC_H

#include <stddef.h>
#include <stdint.h>

/* All multibyte fields are little-endian, including the ring counters. */
#define ZLLM_NPU_RPC_MAGIC        UINT32_C(0x504e415a) /* "ZANP" */
#define ZLLM_NPU_RPC_ABI_MAJOR    1U
#define ZLLM_NPU_RPC_ABI_MINOR    2U
#define ZLLM_NPU_RPC_WINDOW_SIZE  (64U * 1024U * 1024U)
#define ZLLM_NPU_RPC_PROF_OFFSET  0x03c00000U
#define ZLLM_NPU_RPC_CACHE_LINE   64U
#define ZLLM_NPU_RPC_RING_SIZE    256U
#define ZLLM_NPU_RPC_HOST_PEER    UINT16_C(0xffff)
#define ZLLM_NPU_RPC_VECTOR       0U

/* Symmetric conversions between CPU and wire order. */
#if defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_LITTLE_ENDIAN__
#define ZLLM_NPU_RPC_LE16(v) ((uint16_t)(v))
#define ZLLM_NPU_RPC_LE32(v) ((uint32_t)(v))
#define ZLLM_NPU_RPC_LE64(v) ((uint64_t)(v))
#elif defined(__BYTE_ORDER__) && __BYTE_ORDER__ == __ORDER_BIG_ENDIAN__
#define ZLLM_NPU_RPC_LE16(v) __builtin_bswap16((uint16_t)(v))
#define ZLLM_NPU_RPC_LE32(v) __builtin_bswap32((uint32_t)(v))
#define ZLLM_NPU_RPC_LE64(v) __builtin_bswap64((uint64_t)(v))
#else
#error "The RPC ABI requires a known CPU byte order"
#endif

enum zllm_npu_rpc_command {
	ZLLM_NPU_RPC_HELLO = 1,
	ZLLM_NPU_RPC_HEARTBEAT = 2,
	ZLLM_NPU_RPC_MODEL_BEGIN = 3,
	ZLLM_NPU_RPC_MODEL_CHUNK = 4,
	ZLLM_NPU_RPC_MODEL_COMMIT = 5,
	ZLLM_NPU_RPC_MODEL_UNLOAD = 6,
	ZLLM_NPU_RPC_SESSION_CREATE = 7,
	ZLLM_NPU_RPC_SESSION_DESTROY = 8,
	ZLLM_NPU_RPC_PREFILL = 9,
	ZLLM_NPU_RPC_DECODE_STEP = 10,
	ZLLM_NPU_RPC_KV_RESET = 11,
	ZLLM_NPU_RPC_ABORT = 12,
	ZLLM_NPU_RPC_NPU_QUIESCE = 13,
	ZLLM_NPU_RPC_MODEL_PART_BEGIN = 14,
	ZLLM_NPU_RPC_MODEL_OPEN_PATH = 15,
	ZLLM_NPU_RPC_MODEL_INFO = 16,
	ZLLM_NPU_RPC_SAMPLE_CFG = 17,
	ZLLM_NPU_RPC_VISION_ENCODE = 18,
	ZLLM_NPU_RPC_PROF_CTL = 19, /* arg0 selects off, events, PMU or reset */
	ZLLM_NPU_RPC_DECODE_BATCH = 20,
};

enum zllm_npu_rpc_stop_reason {
	ZLLM_NPU_RPC_STOP_MAX_TOKENS = 0,
	ZLLM_NPU_RPC_STOP_EOS = 1,
	ZLLM_NPU_RPC_STOP_KV_LIMIT = 2,
};

/* A prediction of EOS consumes its input without emitting another token. */
static inline uint32_t zllm_npu_rpc_decode_steps(uint32_t produced, uint32_t reason)
{
	return produced + (reason == ZLLM_NPU_RPC_STOP_EOS);
}

struct zllm_npu_rpc_decode_batch_req {
	uint32_t first_token;
	uint32_t max_steps;
	uint32_t eos_1;
	uint32_t eos_2;
	uint32_t im_end;
	uint32_t flags;
};

/* All zero stop IDs disable EOS for fixed length benchmarks. */
static inline int zllm_npu_rpc_is_eos(uint32_t token, uint32_t eos_1, uint32_t eos_2,
				      uint32_t im_end)
{
	return ((eos_1 || eos_2 || im_end) && token == eos_1) ||
	       (eos_2 && token == eos_2) || (im_end && token == im_end);
}

/* VM0 clears magic before submitting a batch. VM1 publishes magic, each
 * immutable token prefix via count, then status and stop_reason via done.
 * The final reply echoes count and stop_reason.
 */
struct zllm_npu_rpc_decode_stream_hdr {
	_Alignas(ZLLM_NPU_RPC_CACHE_LINE) uint32_t magic;
	uint32_t count;
	uint32_t done;
	uint32_t stop_reason;
	int32_t status;
	uint32_t reserved[11];
	uint32_t tokens[];
};

struct zllm_npu_rpc_sample_cfg {
	uint32_t temperature_bits; /* IEEE-754 float bits; 0.0f = greedy */
	uint32_t top_p_bits;       /* IEEE-754 float bits; 0.0f/1.0f = disabled */
	uint32_t rep_penalty_bits; /* IEEE-754 float bits; <=1.0f = disabled */
	uint32_t top_k;            /* 0 = disabled */
	uint32_t penalty_window;
	uint32_t reserved;
	uint64_t rng_seed;
};

/* Producer publishes head with release after writing data. Consumer acquires
 * head before reading, then releases tail. Producer acquires tail before reuse.
 * Counters wrap modulo 2^32. Use counter % RING_SIZE for the slot number.
 * A distance greater than RING_SIZE is a protocol error. Doorbells may coalesce.
 */
struct zllm_npu_rpc_index {
	_Alignas(ZLLM_NPU_RPC_CACHE_LINE) uint32_t value;
	uint8_t reserved[60];
};

/* TX is Host to Guest, RX is Guest to Host. Replies echo command, generation
 * and request_id. Status is zero or negative errno. Payload offsets are bytes
 * from the window base in the sender's data area, never physical addresses.
 * Empty payloads use (0, 0). A sender owns the bytes until the consumer
 * advances tail. MODEL_BEGIN uses arg0 for total bytes, MODEL_CHUNK for file
 * offset, ABORT for the request to cancel. Zero all unused fields.
 */
struct zllm_npu_rpc_msg {
	_Alignas(ZLLM_NPU_RPC_CACHE_LINE) uint64_t generation;
	uint64_t request_id;
	uint64_t session_id;
	uint64_t model_id;
	uint16_t command;
	uint16_t flags;
	int32_t status;
	uint32_t payload_offset;
	uint32_t payload_size;
	uint64_t arg0;
	uint64_t arg1;
};

/* Host quiesces DMA and stops the Guest before reinitializing the rings.
 * Bump generation on each VM reset, clear all indices, then release-publish
 * magic before Guest startup. Acquire magic and reject stale generations.
 * Noncoherent peers also clean writes and invalidate reads at handoff.
 */
struct zllm_npu_rpc_header {
	_Alignas(ZLLM_NPU_RPC_CACHE_LINE) uint32_t magic;
	uint16_t abi_major;
	uint16_t abi_minor;
	uint64_t generation;
	uint32_t window_size;
	uint32_t ring_size;
	uint8_t reserved[40];
	struct zllm_npu_rpc_index tx_head;
	struct zllm_npu_rpc_index tx_tail;
	struct zllm_npu_rpc_index rx_head;
	struct zllm_npu_rpc_index rx_tail;
};

struct zllm_npu_rpc_control {
	struct zllm_npu_rpc_header header;
	struct zllm_npu_rpc_msg tx[ZLLM_NPU_RPC_RING_SIZE];
	struct zllm_npu_rpc_msg rx[ZLLM_NPU_RPC_RING_SIZE];
};

#define ZLLM_NPU_RPC_TX_BEGIN 0x10000U
#define ZLLM_NPU_RPC_RX_BEGIN (ZLLM_NPU_RPC_WINDOW_SIZE / 2U)
#define ZLLM_NPU_RPC_STREAM_CAPACITY \
	((ZLLM_NPU_RPC_PROF_OFFSET - ZLLM_NPU_RPC_RX_BEGIN - \
	  sizeof(struct zllm_npu_rpc_decode_stream_hdr)) / sizeof(uint32_t))

static inline struct zllm_npu_rpc_decode_stream_hdr *
zllm_npu_rpc_stream(struct zllm_npu_rpc_control *w)
{
	return (void *)((uint8_t *)w + ZLLM_NPU_RPC_RX_BEGIN);
}

/* Call before first entry and each reset with the previous Host-owned
 * generation in CPU order (zero on first use). Keep the returned value
 * outside the shared window. Only the header needs initialization.
 */
static inline uint64_t zllm_npu_rpc_reset(struct zllm_npu_rpc_header *header,
					  uint64_t previous)
{
	uint64_t next = previous == UINT64_MAX ? 1U : previous + 1U;

	*header = (struct zllm_npu_rpc_header){
		.abi_major = ZLLM_NPU_RPC_LE16(ZLLM_NPU_RPC_ABI_MAJOR),
		.abi_minor = ZLLM_NPU_RPC_LE16(ZLLM_NPU_RPC_ABI_MINOR),
		.generation = ZLLM_NPU_RPC_LE64(next),
		.window_size = ZLLM_NPU_RPC_LE32(ZLLM_NPU_RPC_WINDOW_SIZE),
		.ring_size = ZLLM_NPU_RPC_LE32(ZLLM_NPU_RPC_RING_SIZE),
	};
	__atomic_store_n(&header->magic, ZLLM_NPU_RPC_LE32(ZLLM_NPU_RPC_MAGIC), __ATOMIC_RELEASE);
	return next;
}

/* Arguments are decoded CPU values. tx is nonzero for Host requests. */
static inline int zllm_npu_rpc_payload_valid(int tx, uint32_t offset, uint32_t size)
{
	uint32_t begin = tx ? ZLLM_NPU_RPC_TX_BEGIN : ZLLM_NPU_RPC_RX_BEGIN;
	uint32_t end = tx ? ZLLM_NPU_RPC_RX_BEGIN : ZLLM_NPU_RPC_PROF_OFFSET;

	return size == 0U ? offset == 0U :
		offset >= begin && offset < end && size <= end - offset;
}

_Static_assert(sizeof(struct zllm_npu_rpc_decode_batch_req) == 24, "batch request size");
_Static_assert(offsetof(struct zllm_npu_rpc_decode_stream_hdr, tokens) == 64, "stream header");
_Static_assert(sizeof(struct zllm_npu_rpc_index) == 64, "index size");
_Static_assert(_Alignof(struct zllm_npu_rpc_index) == 64, "index alignment");
_Static_assert(sizeof(struct zllm_npu_rpc_msg) == 64, "message size");
_Static_assert(_Alignof(struct zllm_npu_rpc_msg) == 64, "message alignment");
_Static_assert(offsetof(struct zllm_npu_rpc_msg, payload_offset) == 40, "payload offset");
_Static_assert(offsetof(struct zllm_npu_rpc_header, tx_head) == 64, "TX head");
_Static_assert(offsetof(struct zllm_npu_rpc_header, tx_tail) == 128, "TX tail");
_Static_assert(offsetof(struct zllm_npu_rpc_header, rx_head) == 192, "RX head");
_Static_assert(offsetof(struct zllm_npu_rpc_header, rx_tail) == 256, "RX tail");
_Static_assert(sizeof(struct zllm_npu_rpc_header) == 320, "header size");
_Static_assert(_Alignof(struct zllm_npu_rpc_header) == 64, "header alignment");
_Static_assert(offsetof(struct zllm_npu_rpc_control, rx) == 16704, "RX ring");
_Static_assert(sizeof(struct zllm_npu_rpc_control) == 33088, "control size");
_Static_assert(sizeof(struct zllm_npu_rpc_control) <= ZLLM_NPU_RPC_TX_BEGIN, "TX area");

#endif /* ZLLM_NPU_RPC_H */
