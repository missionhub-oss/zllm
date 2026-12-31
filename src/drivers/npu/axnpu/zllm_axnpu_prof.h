/* SPDX-License-Identifier: Apache-2.0 */
#ifndef ZLLM_AXNPU_PROF_H
#define ZLLM_AXNPU_PROF_H

#include "zllm_npu_rpc.h"

#define AXNPU_PROF_MAGIC        0x50524f46U
#define AXNPU_PROF_TICKS_PER_US 24U
#define AXNPU_PROF_RING_BYTES   0x00200000U
#define AXNPU_PROF_VM0_OFFSET   ZLLM_NPU_RPC_PROF_OFFSET
#define AXNPU_PROF_VM1_OFFSET   (AXNPU_PROF_VM0_OFFSET + AXNPU_PROF_RING_BYTES)
#define AXNPU_PROF_HW_COUNT     256U
#define AXNPU_PROF_MAX_LAYERS   128U
#define AXNPU_PROF_NO_LAYER     UINT16_MAX

enum axnpu_prof_mode {
	AX_PROF_OFF = 0,
	AX_PROF_EVENTS = 1,
	AX_PROF_PMU = 2,
	AX_PROF_RESET = 3,
};

enum axnpu_prof_track {
	AX_TRACK_VM0_CPU = 0,
	AX_TRACK_IPC = 1,
	AX_TRACK_VM1_CPU = 2,
	AX_TRACK_CMM_DMA = 3,
	AX_TRACK_AX_NPU = 4,
	AX_TRACK_HW_SNAP = 5,
};

enum axnpu_prof_op {
	AX_OP_STEP_BEGIN = 1,
	AX_OP_STEP_END = 2,
	AX_OP_VM0_TOKENIZE = 3,
	AX_OP_VM0_DRAFT = 4,
	AX_OP_RPC_TX_BELL = 5,
	AX_OP_RPC_VM1_WAKE = 6,
	AX_OP_RPC_RX_BELL = 7,
	AX_OP_EMBED_LOOKUP = 8,
	AX_OP_MASK_IDX_PREP = 9,
	AX_OP_NPU_LAYER = 10,
	AX_OP_KV_COPY = 11,
	AX_OP_CMM_FLUSH = 12,
	AX_OP_CMM_INV = 13,
	AX_OP_NPU_POST = 14,
	AX_OP_SAMPLE_LOGITS = 15,
	AX_OP_SPEC_VERIFY = 16,
	AX_OP_HW_PMU_SNAP = 17,
};

struct axnpu_prof_event {
	uint64_t start_tick, end_tick;
	uint8_t track, op;
	uint16_t layer;
	uint32_t aux0;
	uint64_t aux1;
};

struct axnpu_prof_hw_snap {
	uint32_t step, cmm_kib;
	uint64_t cycles, inst, l1d_refill, l2d_refill, npu_irqs, ipc_irqs;
	uint32_t npu_freq_mhz_x10, npu_util_pct_x10;
	uint64_t ddr_rd_bytes, ddr_wr_bytes;
	uint32_t spec_rounds, spec_accepted, spec_drafted, flags;
};

#define AXNPU_PROF_HW_F_NPU_FREQ  (1U << 0)
#define AXNPU_PROF_HW_F_NPU_UTIL  (1U << 1)
#define AXNPU_PROF_HW_F_DDR_BM    (1U << 2)
#define AXNPU_PROF_HW_F_SPEC      (1U << 3)

/* Each writer owns its header. Reset preserves the mode and model metadata. */
struct axnpu_prof_header {
	uint32_t magic, mode;
	uint64_t write_idx, overwritten, hw_idx;
	uint8_t reserved[224];
};

struct axnpu_prof_meta {
	uint32_t layer_bytes[AXNPU_PROF_MAX_LAYERS];
	uint32_t post_bytes, kv_dim, hidden_size, vocab_size, n_layers;
	uint32_t reserved[3];
};

#define AXNPU_PROF_VM0_COUNT ((AXNPU_PROF_RING_BYTES - sizeof(struct axnpu_prof_header)) / \
			      sizeof(struct axnpu_prof_event))
#define AXNPU_PROF_VM1_COUNT (AXNPU_PROF_VM0_COUNT - (sizeof(struct axnpu_prof_meta) + \
	AXNPU_PROF_HW_COUNT * sizeof(struct axnpu_prof_hw_snap)) / sizeof(struct axnpu_prof_event))

struct axnpu_prof_vm0 {
	struct axnpu_prof_header header;
	struct axnpu_prof_event events[AXNPU_PROF_VM0_COUNT];
};

struct axnpu_prof_vm1 {
	struct axnpu_prof_header header;
	struct axnpu_prof_event events[AXNPU_PROF_VM1_COUNT];
	struct axnpu_prof_meta meta;
	struct axnpu_prof_hw_snap hw[AXNPU_PROF_HW_COUNT];
};

_Static_assert(sizeof(struct axnpu_prof_event) == 32, "event size");
_Static_assert(sizeof(struct axnpu_prof_hw_snap) == 96, "snapshot size");
_Static_assert(sizeof(struct axnpu_prof_header) == 256, "header size");
_Static_assert(sizeof(struct axnpu_prof_vm0) == AXNPU_PROF_RING_BYTES, "VM0 size");
_Static_assert(sizeof(struct axnpu_prof_vm1) == AXNPU_PROF_RING_BYTES, "VM1 size");
_Static_assert(AXNPU_PROF_VM1_OFFSET + AXNPU_PROF_RING_BYTES == ZLLM_NPU_RPC_WINDOW_SIZE,
	       "profiler window");

static inline void axnpu_prof_reset(struct axnpu_prof_header *h, uint32_t mode)
{
	*h = (struct axnpu_prof_header){ .magic = AXNPU_PROF_MAGIC, .mode = mode };
}

/* Only append completed, nonoverlapping spans so each ring stays time ordered. */
static inline void axnpu_prof_write(struct axnpu_prof_header *h, struct axnpu_prof_event *events,
				    uint32_t capacity, struct axnpu_prof_event event)
{
	uint64_t idx = __atomic_load_n(&h->write_idx, __ATOMIC_RELAXED);

	events[idx % capacity] = event;
	if (idx >= capacity) {
		h->overwritten++;
	}
	__atomic_store_n(&h->write_idx, idx + 1U, __ATOMIC_RELEASE);
}

#endif
