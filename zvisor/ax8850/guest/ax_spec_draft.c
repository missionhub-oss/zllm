/* SPDX-License-Identifier: Apache-2.0 */
#include "ax_spec_draft.h"

#include <errno.h>
#include <math.h>
#include <stdlib.h>
#include <string.h>

#define SUFFIX_BRANCHES 6U
#define SUFFIX_DEPTH 32U

/* Each context points to its two most frequent extended grams. End positions
 * are exclusive, so zero denotes an empty slot even for token ID zero. */
struct ax_spec_gram {
	uint32_t end, size, count, top[2];
};

int ax_spec_init(struct ax_spec_state *st, uint32_t capacity)
{
	if (!capacity || capacity > UINT32_MAX / 5U) {
		return -EINVAL;
	}
	*st = (struct ax_spec_state){.capacity = capacity};
	/* At most three new grams per token, with load factor at most 0.6. */
	st->slots = capacity * 5U;
	st->history = calloc(capacity, sizeof(*st->history));
	st->previous = calloc(capacity, sizeof(*st->previous));
	st->grams = calloc(st->slots, sizeof(*st->grams));
	if (!st->history || !st->previous || !st->grams) {
		ax_spec_destroy(st);
		return -ENOMEM;
	}
	return 0;
}

void ax_spec_destroy(struct ax_spec_state *st)
{
	free(st->history);
	free(st->previous);
	free(st->grams);
	*st = (struct ax_spec_state){0};
}

void ax_spec_reset(struct ax_spec_state *st)
{
	if (st->slots) {
		memset(st->grams, 0, st->slots * sizeof(*st->grams));
	}
	*st = (struct ax_spec_state){
		.history = st->history, .previous = st->previous, .grams = st->grams,
		.capacity = st->capacity, .slots = st->slots,
	};
}

static struct ax_spec_gram *lookup(const struct ax_spec_state *st, const uint32_t *ids,
				  uint32_t size)
{
	uint32_t hash = size;

	for (uint32_t i = 0; i < size; i++) {
		hash = (hash ^ ids[i]) * 16777619U;
	}
	uint32_t slot = (hash ^ (hash >> 16)) % st->slots;

	for (;;) {
		struct ax_spec_gram *g = &st->grams[slot];

		if (!g->end || (g->size == size &&
		    !memcmp(st->history + g->end - size, ids, size * sizeof(*ids)))) {
			return g;
		}
		if (++slot == st->slots) {
			slot = 0;
		}
	}
}

void ax_spec_feed(struct ax_spec_state *st, uint32_t token)
{
	if (st->length >= st->capacity) {
		return;
	}
	st->history[st->length++] = token;
	for (uint32_t size = 1; size <= 3U && size <= st->length; size++) {
		const uint32_t *ids = st->history + st->length - size;
		struct ax_spec_gram *g = lookup(st, ids, size);

		if (size == 2U) {
			st->previous[st->length - 1U] = g->end;
		}
		g->end = st->length;
		g->size = size;
		g->count++;
		if (size == 1U) {
			continue;
		}
		uint32_t *top = lookup(st, ids, size - 1U)->top;
		uint32_t id = (uint32_t)(g - st->grams) + 1U;

		/* The new observation wins ties by recency. */
		if (top[0] == id) {
			continue;
		}
		if (!top[0] || g->count >= st->grams[top[0] - 1U].count) {
			top[1] = top[0];
			top[0] = id;
		} else if (!top[1] || g->count >= st->grams[top[1] - 1U].count) {
			top[1] = id;
		}
	}
}

void ax_spec_set_root(struct ax_spec_state *st, uint32_t pos, uint32_t token)
{
	/* A bonus token is already in history, but has no KV row yet. */
	if (st->length > pos) {
		if (st->history[pos] == token) {
			return;
		}
		/* A caller may replace the pending token with a new prompt. */
		memset(st->grams, 0, st->slots * sizeof(*st->grams));
		st->length = 0;
		for (uint32_t i = 0; i < pos; i++) {
			ax_spec_feed(st, st->history[i]);
		}
	}
	ax_spec_feed(st, token);
}

int16_t ax_spec_child(const struct ax_spec_tree *tree, int16_t parent, uint32_t token)
{
	for (uint32_t i = (uint32_t)parent + 1U; i < tree->count; i++) {
		if (tree->parent[i] == parent && tree->token[i] == token) {
			return (int16_t)i;
		}
	}
	return -1;
}

static int16_t append(struct ax_spec_tree *tree, int16_t parent, uint32_t token, uint8_t src)
{
	int16_t child = ax_spec_child(tree, parent, token);

	if (child < 0) {
		child = (int16_t)tree->count++;
		tree->parent[child] = parent;
		tree->token[child] = token;
		tree->depth[child] = tree->depth[parent] + 1U;
		tree->source[child] = src;
	}
	return child;
}

struct branch {
	uint32_t start, length, match;
	int16_t node;
};

static uint32_t suffixes(const struct ax_spec_state *st, struct branch *branches)
{
	uint32_t n = st->length, count = 0;

	/* Rank previous pair occurrences by longest suffix, then by recency.
	 * Scan the chain once even for a prompt of identical tokens. */
	const uint32_t *h = st->history;
	for (uint32_t end = st->previous[n - 1U]; end; end = st->previous[end - 1U]) {
		uint32_t len = end < 8U ? end : 8U;
		uint32_t depth = n - end < SUFFIX_DEPTH ? n - end : SUFFIX_DEPTH;

		while (len > 2U && memcmp(h + n - len, h + end - len, (len - 2U) * sizeof(*h))) {
			len--;
		}
		uint32_t i;
		for (i = 0; i < count; i++) {
			struct branch *b = &branches[i];
			uint32_t common = depth < b->length ? depth : b->length;

			if (!memcmp(h + b->start, h + end, common * sizeof(*h))) {
				if (depth > b->length) {
					b->start = end;
					b->length = depth;
				}
				break;
			}
		}
		if (i < count && len <= branches[i].match) {
			continue;
		}
		if (i == SUFFIX_BRANCHES) {
			if (len <= branches[i - 1U].match) {
				continue;
			}
			i--;
		} else if (i == count) {
			count++;
		}
		while (i && branches[i - 1U].match < len) {
			branches[i] = branches[i - 1U];
			i--;
		}
		branches[i] = (struct branch){end, depth, len, 0};
		if (count == SUFFIX_BRANCHES && branches[count - 1U].match == 8U) {
			break;
		}
	}
	return count;
}

void ax_spec_build(const struct ax_spec_state *st, struct ax_spec_tree *tree, uint32_t max_nodes)
{
	*tree = (struct ax_spec_tree){0};
	if (!st->length || !max_nodes) {
		return;
	}
	if (max_nodes > AX_SPEC_MAX_NODES) {
		max_nodes = AX_SPEC_MAX_NODES;
	}
	tree->count = 1;
	tree->token[0] = st->history[st->length - 1U];
	tree->parent[0] = -1;

	struct branch branches[SUFFIX_BRANCHES];
	uint32_t count = suffixes(st, branches);

	if (count) {
		tree->max_match_len = branches[0].match > 255U ? 255U : (uint8_t)branches[0].match;
	}

	/* Interleave branches so the budget cannot starve the last match. */
	for (uint32_t d = 0; d < SUFFIX_DEPTH && tree->count < max_nodes; d++) {
		for (uint32_t i = 0; i < count && tree->count < max_nodes; i++) {
			struct branch *b = &branches[i];

			if (d < b->length) {
				b->node = append(tree, b->node, st->history[b->start + d],
						 AX_SPEC_SUFFIX);
			}
		}
	}
	for (uint32_t i = 0; i < tree->count && tree->count < max_nodes; i++) {
		if (tree->depth[i] == AX_SPEC_MAX_DEPTH) {
			continue;
		}
		uint32_t ids[2] = {0, tree->token[i]};
		uint32_t size = 1;

		if (i || st->length > 1U) {
			ids[0] = i ? tree->token[tree->parent[i]] : st->history[st->length - 2U];
			size = 2;
		}
		for (; size; size--) {
			const struct ax_spec_gram *g = lookup(st, ids + 2U - size, size);

			for (uint32_t j = 0; j < 2U && g->top[j] && tree->count < max_nodes; j++) {
				const struct ax_spec_gram *child_g = &st->grams[g->top[j] - 1U];
				uint32_t end = child_g->end;

				if (i == 0U && size == 2U && child_g->count > tree->max_ngram_count) {
					tree->max_ngram_count = child_g->count > 255U
								? 255U : (uint8_t)child_g->count;
				}
				append(tree, (int16_t)i, st->history[end - 1U], AX_SPEC_NGRAM);
			}
		}
	}
}

static double ema(double previous, double sample)
{
	return previous + (sample - previous) * 0.25;
}

void ax_spec_record_single(struct ax_spec_state *st, double us)
{
	for (uint32_t i = AX_SPEC_SUFFIX; i <= AX_SPEC_NGRAM; i++) {
		struct ax_spec_cost *c = &st->cost[i];

		c->single_decode_us = c->single_decode_us ? ema(c->single_decode_us, us) : us;
	}
}

bool ax_spec_should_try(struct ax_spec_state *st, const struct ax_spec_tree *tree)
{
	uint32_t depth[AX_SPEC_NGRAM + 1U] = {0};

	for (uint32_t i = 1; i < tree->count; i++) {
		uint32_t src = tree->source[i];

		if (tree->depth[i] > depth[src]) {
			depth[src] = tree->depth[i];
		}
	}
	bool strong_suffix = tree->max_match_len >= 3U && depth[AX_SPEC_SUFFIX] >= 4U;
	bool strong_ngram = tree->max_ngram_count >= 2U && depth[AX_SPEC_NGRAM] >= 4U;

	if (tree->count >= 5U && (strong_suffix || strong_ngram)) {
		if (strong_suffix && (st->rounds_tried + st->rounds_skipped + 1U) % 8U == 0U) {
			return true;
		}
		for (uint32_t src = AX_SPEC_SUFFIX; src <= AX_SPEC_NGRAM; src++) {
			const struct ax_spec_cost *c = &st->cost[src];
			bool eligible = (src == AX_SPEC_SUFFIX) ? strong_suffix : strong_ngram;

			if (!eligible || !c->single_decode_us) {
				continue;
			}
			/* Start with two decode times per prefill and a bounded UCB bonus. */
			double verify = c->trials ? c->tree_verify_us : 2.0 * c->single_decode_us;
			double post = c->trials ? c->post_us : 0.18 * c->single_decode_us;
			double bonus = sqrt(2.0 * log(2.0 + st->rounds_tried) / (1.0 + c->trials));
			double hits = c->trials ? c->accepted_tokens : (double)depth[src] * 0.5;
			double tokens = 1.0 + fmin(depth[src], hits + fmin(2.0, bonus));

			if (st->output_limit && tokens > st->output_limit) {
				tokens = st->output_limit;
			}
			if (verify / tokens + post < 0.92 * c->single_decode_us) {
				return true;
			}
		}
	}
	st->rounds_skipped++;
	return false;
}

void ax_spec_record_tree(struct ax_spec_state *st, const struct ax_spec_tree *tree,
			 const uint32_t *path, uint32_t length, double verify_us, double post_us)
{
	uint32_t accepted = length - 1U;

	st->rounds_tried++;
	st->total_drafted += tree->count - 1U;
	st->total_accepted += accepted;
	if (accepted > st->max_accept_run) {
		st->max_accept_run = accepted;
	}
	for (uint32_t src = AX_SPEC_SUFFIX; src <= AX_SPEC_NGRAM; src++) {
		if (!memchr(tree->source + 1, src, tree->count - 1U)) {
			continue;
		}
		struct ax_spec_cost *c = &st->cost[src];
		uint32_t hits = 0;

		for (uint32_t j = 1; j < length; j++) {
			hits += tree->source[path[j]] == src;
		}
		c->tree_verify_us = c->trials ? ema(c->tree_verify_us, verify_us) : verify_us;
		c->post_us = c->trials ? ema(c->post_us, post_us) : post_us;
		c->accepted_tokens = c->trials ? ema(c->accepted_tokens, hits) : hits;
		c->trials++;
	}
}

void ax_spec_record_miss(struct ax_spec_state *st, uint32_t expected_tok)
{
	st->misses[st->miss_count++ % AX_SPEC_MISSES] = (struct ax_spec_miss){
		.prev2 = st->length > 1U ? st->history[st->length - 2U] : UINT32_MAX,
		.prev1 = st->history[st->length - 1U], .expected_tok = expected_tok,
	};
}

void ax_spec_mask(const struct ax_spec_tree *tree, uint32_t pos, uint32_t rows,
		  uint32_t kv_hist, uint16_t neg_inf, uint16_t *mask)
{
	size_t cols = (size_t)kv_hist + rows;

	for (size_t i = 0; i < rows * cols; i++) {
		mask[i] = neg_inf;
	}
	for (uint32_t r = 0; r < tree->count; r++) {
		uint16_t *row = mask + r * cols;

		memset(row, 0, (pos < kv_hist ? pos : kv_hist) * sizeof(*row));
		for (int16_t a = (int16_t)r; a >= 0; a = tree->parent[a]) {
			row[kv_hist + (uint32_t)a] = 0;
		}
	}
}

void ax_spec_commit_rows(void *cache, const void *staged, uint32_t dim, uint32_t pos,
			 const uint32_t *path, uint32_t length)
{
	size_t bytes = (size_t)dim * sizeof(uint16_t);

	for (uint32_t j = 0; j < length; j++) {
		memcpy((uint8_t *)cache + (pos + j) * bytes,
		       (const uint8_t *)staged + path[j] * bytes, bytes);
	}
}
