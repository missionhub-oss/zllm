/* SPDX-License-Identifier: Apache-2.0 */
#ifndef ZLLM_AXB_H
#define ZLLM_AXB_H

#include <stddef.h>
#include <stdint.h>

/* ZLLM AX8850 multi-model bundle container ("ZAXB"). */
#define ZAXB_MAGIC       UINT32_C(0x4258415a)
#define ZAXB_VERSION     1U
#define ZAXB_MAX_LAYERS  128U
#define ZAXB_ALIGN       64U

enum zaxb_dtype {
	ZAXB_DTYPE_BF16 = 0,
	ZAXB_DTYPE_FP16 = 1,
	ZAXB_DTYPE_FP32 = 2,
};

enum zaxb_section_kind {
	ZAXB_SEC_TOKENIZER = 1, /* Native ZLLM BPE table (tok_header_t + arrays) */
	ZAXB_SEC_EMBED     = 2, /* Raw token embedding weights [vocab, hidden] */
	ZAXB_SEC_LAYER     = 3, /* Transformer layer .axmodel (index = 0..n_layers-1) */
	ZAXB_SEC_POST      = 4, /* Final RMSNorm + LM Head .axmodel */
	ZAXB_SEC_VISION    = 5, /* Optional VLM vision encoder .axmodel */
};

struct zaxb_header {
	uint32_t magic;
	uint32_t version;
	uint32_t flags;
	uint32_t chat_family;    /* Matches enum zllm_chat_family */
	uint32_t vocab_size;
	uint32_t hidden_size;
	uint32_t n_layers;
	uint32_t max_seq;
	uint32_t embed_dtype;    /* enum zaxb_dtype */
	uint32_t ht_mask;        /* BPE merge hash table mask (524287 for HT_SHIFT=45) */
	uint32_t bos_id;
	uint32_t eos_1;
	uint32_t eos_2;
	uint32_t im_start_id;
	uint32_t im_end_id;
	uint32_t think_start_id;
	uint32_t think_end_id;
	uint32_t section_count;
	uint64_t sections_offset;
	uint64_t total_size;
	char     model_name[64];
};

struct zaxb_section {
	uint32_t kind;     /* enum zaxb_section_kind */
	uint32_t index;    /* Layer index for ZAXB_SEC_LAYER, else 0 */
	uint64_t offset;   /* Byte offset from bundle start (64-byte aligned) */
	uint64_t size;     /* Exact payload size in bytes */
};

_Static_assert(sizeof(struct zaxb_header) == 152, "zaxb_header ABI size mismatch");
_Static_assert(sizeof(struct zaxb_section) == 24, "zaxb_section ABI size mismatch");

#endif /* ZLLM_AXB_H */
