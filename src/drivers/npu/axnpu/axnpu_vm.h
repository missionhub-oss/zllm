/* SPDX-License-Identifier: Apache-2.0 */
#ifndef AXNPU_VM_H
#define AXNPU_VM_H

#include "zllm_axnpu_prof.h"

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

struct axnpu_status {
	uint64_t generation;
	uint32_t vm_state;
	uint32_t model_bytes;
	uint32_t history_count;
	uint32_t prof_mode;
	bool online;
	bool verify;
	int last_error;
};

struct axnpu_model_meta {
	bool is_zaxb;
	bool has_vision;
	char model_name[64];
	uint32_t chat_family;
	uint32_t vocab_size;
	uint32_t hidden_size;
	uint32_t n_layers;
	uint32_t max_seq;
	uint32_t prefill_chunk;
	uint32_t cmm_used_kib;
	uint32_t ht_mask;
	uint32_t bos_id;
	uint32_t eos_1;
	uint32_t eos_2;
	uint32_t im_start_id;
	uint32_t im_end_id;
	uint32_t think_start_id;
	uint32_t think_end_id;
	uint32_t total_bytes;
	const uint8_t *tok_base;
	size_t tok_size;
};

int axnpu_vm_start(bool reset);
int axnpu_vm_ping(void);
int axnpu_vm_prof_ctl(uint32_t mode);
int axnpu_vm_prof_summary(void);
int axnpu_vm_prof_layers(void);
int axnpu_vm_prof_dump(void);
void axnpu_vm_status(struct axnpu_status *status);
bool axnpu_vm_has_zaxb(void);
void axnpu_vm_meta(struct axnpu_model_meta *meta);
int axnpu_vm_load(uint32_t bytes);
int axnpu_vm_load_path(const char *path);
void axnpu_vm_detach(void);
int axnpu_vm_set_sampler(float temperature, uint32_t top_k, float top_p,
			 float rep_penalty, uint32_t penalty_window, uint64_t rng_seed);
int axnpu_vm_prefill(uint32_t slot, const uint32_t *tokens, uint32_t n, uint32_t *next);
int axnpu_vm_decode(uint32_t slot, uint32_t token, uint32_t *next);
typedef void (*axnpu_token_cb_t)(uint32_t token, void *user);

/* out_tokens may be NULL or have room for max_steps tokens. The callback runs
 * under the VM control mutex and must not issue another RPC.
 */
int axnpu_vm_decode_batch(uint32_t slot, uint32_t first_token, uint32_t max_steps,
			  uint32_t eos_1, uint32_t eos_2, uint32_t im_end,
			  uint32_t *out_tokens, uint32_t *out_count, uint32_t *out_stop_reason,
			  axnpu_token_cb_t on_token, void *user);
int axnpu_vm_infer(uint32_t slot, const uint32_t *history, uint32_t pos, uint32_t n,
		   bool decode, uint32_t vocab, uint32_t *next);
void axnpu_vm_clear(uint32_t slot);

#endif
