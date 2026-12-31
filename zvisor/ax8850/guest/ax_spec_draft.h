/* SPDX-License-Identifier: Apache-2.0 */
#ifndef AX_SPEC_DRAFT_H
#define AX_SPEC_DRAFT_H

#include <stdbool.h>
#include <stdint.h>

#define AX_SPEC_MAX_NODES 64U
#define AX_SPEC_MAX_DEPTH 32U
#define AX_SPEC_MISSES 32U
#define AX_SPEC_SUFFIX 1U
#define AX_SPEC_NGRAM 2U

struct ax_spec_tree {
	uint32_t count;
	uint32_t token[AX_SPEC_MAX_NODES];
	int16_t parent[AX_SPEC_MAX_NODES];
	uint16_t depth[AX_SPEC_MAX_NODES];
	uint8_t source[AX_SPEC_MAX_NODES];
	uint8_t max_match_len;
	uint8_t max_ngram_count;
};

struct ax_spec_cost {
	double single_decode_us, tree_verify_us, post_us, accepted_tokens;
	uint32_t trials;
};

struct ax_spec_miss {
	uint32_t prev2, prev1, expected_tok;
};

struct ax_spec_state {
	uint32_t *history, *previous;
	struct ax_spec_gram *grams;
	uint32_t length, capacity, slots;
	uint32_t output_limit; /* Zero permits the entire path. */
	struct ax_spec_cost cost[AX_SPEC_NGRAM + 1U];
	uint32_t rounds_tried, rounds_skipped, total_drafted, total_accepted, max_accept_run;
	struct ax_spec_miss misses[AX_SPEC_MISSES];
	uint32_t miss_count;
};

int ax_spec_init(struct ax_spec_state *st, uint32_t capacity);
void ax_spec_destroy(struct ax_spec_state *st);
void ax_spec_reset(struct ax_spec_state *st);
void ax_spec_feed(struct ax_spec_state *st, uint32_t token);
void ax_spec_set_root(struct ax_spec_state *st, uint32_t pos, uint32_t token);
void ax_spec_build(const struct ax_spec_state *st, struct ax_spec_tree *tree, uint32_t max_nodes);
int16_t ax_spec_child(const struct ax_spec_tree *tree, int16_t parent, uint32_t token);
bool ax_spec_should_try(struct ax_spec_state *st, const struct ax_spec_tree *tree);
void ax_spec_record_single(struct ax_spec_state *st, double us);
void ax_spec_record_tree(struct ax_spec_state *st, const struct ax_spec_tree *tree,
			 const uint32_t *path, uint32_t length, double verify_us, double post_us);
void ax_spec_record_miss(struct ax_spec_state *st, uint32_t expected_tok);
void ax_spec_mask(const struct ax_spec_tree *tree, uint32_t pos, uint32_t rows,
		  uint32_t kv_hist, uint16_t neg_inf, uint16_t *mask);
void ax_spec_commit_rows(void *cache, const void *staged, uint32_t dim, uint32_t pos,
			 const uint32_t *path, uint32_t length);

#endif
