/* SPDX-License-Identifier: Apache-2.0 */
#ifndef AX_LLM_RUNTIME_H
#define AX_LLM_RUNTIME_H

#include "zllm_axb.h"
#include "zllm_axnpu_prof.h"
#include "zllm_npu_rpc.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

struct ax_llm_info {
	uint32_t n_layers;
	uint32_t prefill_chunk;
	uint32_t max_kv_len;
	uint32_t hidden_size;
	uint32_t vocab_size;
	uint32_t cmm_used_kib;
	bool     has_vision;
	bool     multi_layer;
};

struct ax_llm_runtime;

struct ax_llm_runtime *ax_llm_create(void);
void ax_llm_destroy(struct ax_llm_runtime *rt);
int ax_llm_set_prof_ring(struct ax_llm_runtime *rt, void *ptr, size_t size);
int ax_llm_prof_ctl(struct ax_llm_runtime *rt, uint64_t mode);
void ax_llm_prof_step_begin(struct ax_llm_runtime *rt, uint32_t tokens, uint64_t request);
void ax_llm_prof_step_end(struct ax_llm_runtime *rt, uint32_t tokens);

int ax_llm_open_hw(struct ax_llm_runtime *rt);
void ax_llm_close_hw(struct ax_llm_runtime *rt);
void ax_llm_unload(struct ax_llm_runtime *rt);

/* Streaming single-graph .axmodel (legacy / standalone models). */
int ax_llm_load_single(struct ax_llm_runtime *rt, const void *data, size_t size);

/* Streaming multi-layer ZAXB parts (EMBED / LAYER / POST / VISION). */
int ax_llm_part_begin(struct ax_llm_runtime *rt, uint32_t kind, uint32_t index,
		      uint32_t extra, size_t size);
int ax_llm_part_chunk(struct ax_llm_runtime *rt, size_t offset, const void *data, size_t size);
int ax_llm_commit_multi(struct ax_llm_runtime *rt);

/* Direct local path loader (.zaxb file or unpacked AXERA-TECH directory). */
int ax_llm_open_path(struct ax_llm_runtime *rt, const char *path);

/* Session & inference controls. */
void ax_llm_kv_reset(struct ax_llm_runtime *rt);
void ax_llm_set_sampler(struct ax_llm_runtime *rt, const struct zllm_npu_rpc_sample_cfg *cfg);
int ax_llm_get_info(const struct ax_llm_runtime *rt, struct ax_llm_info *out);

int ax_llm_prefill(struct ax_llm_runtime *rt, const uint32_t *tokens, uint32_t count,
		   uint32_t *next_token);
int ax_llm_decode(struct ax_llm_runtime *rt, uint32_t token, uint32_t *next_token);
int ax_llm_decode_spec(struct ax_llm_runtime *rt, uint32_t token, uint32_t max_out,
		       uint32_t eos_1, uint32_t eos_2, uint32_t im_end,
		       uint32_t *out_tokens, uint32_t *out_count, uint32_t *out_stop_reason);
void ax_llm_spec_stats(const struct ax_llm_runtime *rt, uint32_t *rounds,
		       uint32_t *accepted, uint32_t *drafted);
int ax_llm_vision_encode(struct ax_llm_runtime *rt, const void *data, size_t size,
			 uint32_t *out_tokens, uint32_t *out_hidden);

#endif /* AX_LLM_RUNTIME_H */
