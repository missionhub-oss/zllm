/* SPDX-License-Identifier: Apache-2.0 */
#include "ax_llm_runtime.h"
#include "ax_spec_draft.h"

#include <ctype.h>
#include <dirent.h>
#include <dlfcn.h>
#include <errno.h>
#include <fcntl.h>
#include <math.h>
#include <stdio.h>
#include <stdlib.h>
#include <string.h>
#include <sys/mman.h>
#include <sys/stat.h>
#include <time.h>
#include <unistd.h>
#ifdef __linux__
#include <linux/perf_event.h>
#include <sys/ioctl.h>
#include <sys/syscall.h>
#endif

struct profiler {
	struct axnpu_prof_vm1 *ring;
	uint32_t mode, step;
	uint64_t npu_irqs, ipc_irqs;
	bool opened;
	int fd[4];
	uint64_t before[4];
};

static inline uint64_t prof_tick(void)
{
#ifdef __aarch64__
	uint64_t tick;

	__asm__ volatile("isb\n\tmrs %0, cntvct_el0" : "=r"(tick) :: "memory");
	return tick;
#else
	struct timespec ts;

	clock_gettime(CLOCK_MONOTONIC, &ts);
	return (uint64_t)ts.tv_sec * 1000000U * AXNPU_PROF_TICKS_PER_US +
	       (uint64_t)ts.tv_nsec * AXNPU_PROF_TICKS_PER_US / 1000U;
#endif
}

static inline void prof_event(struct profiler *p, uint64_t start, uint64_t end,
			      uint8_t track, uint8_t op, uint16_t layer,
			      uint32_t aux0, uint64_t aux1)
{
	struct axnpu_prof_event e = { start, end, track, op, layer, aux0, aux1 };

	axnpu_prof_write(&p->ring->header, p->ring->events, AXNPU_PROF_VM1_COUNT, e);
}

static uint64_t read_digits(const char **cursor)
{
	uint64_t value = 0;

	while (isspace((unsigned char)**cursor)) {
		(*cursor)++;
	}
	while (isdigit((unsigned char)**cursor)) {
		value = value * 10U + (unsigned int)(**cursor - '0');
		(*cursor)++;
	}
	return value;
}

static void set_npu_monitor(bool enable)
{
	FILE *fp = fopen("/proc/ax_proc/npu/monitor_enable", "w");

	if (fp) {
		fputs(enable ? "1\n" : "0\n", fp);
		fclose(fp);
	}
}

static bool read_npu_freq_x10(uint32_t *out_x10)
{
	FILE *fp = fopen("/proc/ax_proc/npu/clk", "r");
	char line[256];

	if (!fp) {
		return false;
	}
	bool found = false;

	while (fgets(line, sizeof(line), fp)) {
		const char *p = line;

		while (*p && !isdigit((unsigned char)*p)) {
			p++;
		}
		if (!*p) {
			continue;
		}
		uint64_t val = read_digits(&p);

		if (val >= 10000000ULL) {
			*out_x10 = (uint32_t)(val / 100000ULL);
			found = true;
			break;
		}
		if (val >= 100ULL && val <= 4000ULL) {
			*out_x10 = (uint32_t)(val * 10ULL);
			found = true;
			break;
		}
	}
	fclose(fp);
	return found;
}

static bool read_npu_util_x10(uint32_t *out_x10)
{
	static const char *const paths[] = {
		"/proc/ax_proc/npu/top",
		"/proc/ax_proc/npu/top_detail",
	};

	for (unsigned int i = 0; i < 2U; i++) {
		FILE *fp = fopen(paths[i], "r");
		char line[256];

		if (!fp) {
			continue;
		}
		while (fgets(line, sizeof(line), fp)) {
			const char *pct = strchr(line, '%');

			if (!pct) {
				continue;
			}
			const char *p = pct;

			while (p > line && (isdigit((unsigned char)p[-1]) || p[-1] == '.')) {
				p--;
			}
			if (p == pct) {
				continue;
			}
			uint64_t whole = read_digits(&p);
			uint64_t frac = 0;

			if (*p == '.' && isdigit((unsigned char)p[1])) {
				frac = (uint64_t)(p[1] - '0');
			}
			if (whole <= 100ULL) {
				uint32_t x10 = (uint32_t)(whole * 10ULL + frac);

				*out_x10 = x10 > 1000U ? 1000U : x10;
				fclose(fp);
				return true;
			}
		}
		fclose(fp);
	}
	return false;
}

static uint32_t read_cmm_kib(uint32_t fallback)
{
	FILE *fp = fopen("/proc/ax_proc/mem_cmm_info", "r");
	char line[256];

	if (!fp) {
		return fallback;
	}
	while (fgets(line, sizeof(line), fp)) {
		const char *used = strstr(line, "used=");

		if (used) {
			used += 5;
			fallback = (uint32_t)read_digits(&used);
			break;
		}
	}
	fclose(fp);
	return fallback;
}

static void read_irqs(struct profiler *p, struct axnpu_prof_hw_snap *snap)
{
	FILE *fp = fopen("/proc/interrupts", "r");
	char line[512];
	uint64_t npu = 0, ipc = 0;

	if (!fp) {
		return;
	}
	while (fgets(line, sizeof(line), fp)) {
		const char *q = strchr(line, ':');
		uint64_t count = 0;

		if (!q) {
			continue;
		}
		q++;
		do {
			count += read_digits(&q);
			while (isspace((unsigned char)*q)) {
				q++;
			}
		} while (isdigit((unsigned char)*q));
		if (strcasestr(q, "ivshmem")) {
			ipc += count;
		} else if (strcasestr(q, "npu") && !strcasestr(q, "input")) {
			npu += count;
		}
	}
	fclose(fp);
	if (snap) {
		snap->npu_irqs = npu >= p->npu_irqs ? npu - p->npu_irqs : 0;
		snap->ipc_irqs = ipc >= p->ipc_irqs ? ipc - p->ipc_irqs : 0;
	}
	p->npu_irqs = npu;
	p->ipc_irqs = ipc;
}

static void prof_counters(struct profiler *p, bool enable)
{
#ifdef __linux__
	static const uint64_t config[] = {
		PERF_COUNT_HW_CPU_CYCLES, PERF_COUNT_HW_INSTRUCTIONS,
		PERF_COUNT_HW_CACHE_L1D | (PERF_COUNT_HW_CACHE_OP_READ << 8) |
			(PERF_COUNT_HW_CACHE_RESULT_MISS << 16),
		PERF_COUNT_HW_CACHE_MISSES,
	};

	if (!enable && !p->opened) {
		return;
	}
	for (unsigned int i = 0; i < 4; i++) {
		if (!p->opened) {
			struct perf_event_attr attr = {
				.size = sizeof(attr), .config = config[i],
				.type = i == 2 ? PERF_TYPE_HW_CACHE : PERF_TYPE_HARDWARE,
				.disabled = 1, .exclude_kernel = 1, .exclude_hv = 1,
			};

			p->fd[i] = syscall(SYS_perf_event_open, &attr, 0, -1, -1,
					   PERF_FLAG_FD_CLOEXEC);
		}
		if (p->fd[i] >= 0) {
			ioctl(p->fd[i], enable ? PERF_EVENT_IOC_ENABLE : PERF_EVENT_IOC_DISABLE, 0);
		}
	}
	p->opened = true;
#else
	(void)p;
	(void)enable;
#endif
}

static uint64_t prof_counter(const struct profiler *p, unsigned int i)
{
	uint64_t value;

	return p->opened && p->fd[i] >= 0 && read(p->fd[i], &value, sizeof(value)) == sizeof(value)
	       ? value : 0;
}

static void prof_close(struct profiler *p)
{
	for (unsigned int i = 0; p->opened && i < 4; i++) {
		if (p->fd[i] >= 0) {
			close(p->fd[i]);
		}
	}
}

#ifdef HAVE_AX_ENGINE
#include <ax_engine_api.h>
#include <ax_sys_api.h>
#ifdef __aarch64__
#include <arm_neon.h>
#endif

#define BF16_NEG_INF UINT16_C(0xc780) /* -65536.0f in IEEE-754 bfloat16 */
#define CMM_LINE_BYTES 64U
#define MAX_GROUPS   32U
#define MAX_HISTORY  4096U

_Static_assert(ZAXB_MAX_LAYERS <= AXNPU_PROF_MAX_LAYERS, "model metadata capacity");

static inline float bf16_to_f32(uint16_t b)
{
	uint32_t u = (uint32_t)b << 16;
	float f;

	memcpy(&f, &u, sizeof(f));
	return f;
}

static inline uint16_t f32_to_bf16(float f)
{
	uint32_t u;

	memcpy(&u, &f, sizeof(u));
	u += 0x7fffU + ((u >> 16) & 1U);
	return (uint16_t)(u >> 16);
}

static inline float fp16_to_f32(uint16_t h)
{
	uint32_t s = ((uint32_t)(h & 0x8000U)) << 16;
	uint32_t e = (h >> 10) & 0x1fU;
	uint32_t m = h & 0x03ffU;
	uint32_t u;

	if (e == 0) {
		if (m == 0) {
			u = s;
		} else {
			float f = ldexpf((float)m, -24);
			return s ? -f : f;
		}
	} else if (e == 31) {
		u = s | 0x7f800000U | (m << 13);
	} else {
		u = s | ((e + 112U) << 23) | (m << 13);
	}
	float f;

	memcpy(&f, &u, sizeof(f));
	return f;
}

static uint64_t xorshift64(uint64_t *state)
{
	uint64_t x = *state ? *state : 0x9e3779b97f4a7c15ULL;

	x ^= x << 13;
	x ^= x >> 7;
	x ^= x << 17;
	*state = x;
	return x;
}

struct sampler_state {
	float    temperature;
	float    top_p;
	float    rep_penalty;
	uint32_t top_k;
	uint32_t penalty_window;
	uint64_t rng;
	uint32_t history[MAX_HISTORY];
	uint32_t hist_len;
};

struct cand {
	uint32_t id;
	float    val;
};

static int cmp_cand_desc(const void *a, const void *b)
{
	float va = ((const struct cand *)a)->val;
	float vb = ((const struct cand *)b)->val;

	return (va < vb) - (va > vb);
}

#ifdef __aarch64__
static inline int16x8_t bf16_order8(const uint16_t *src)
{
	uint16x8_t u = vld1q_u16(src);
	uint16x8_t mag = vandq_u16(u, vdupq_n_u16(0x7fffU));
	int16x8_t sign = vdupq_n_s16(INT16_MIN);
	/* Both zeros must compare equal so the first index wins. */
	int16x8_t v = vreinterpretq_s16_u16(vbicq_u16(u, vceqzq_u16(mag)));
	int16x8_t mask = vshrq_n_s16(v, 15);
	int16x8_t ord = veorq_s16(v, vbicq_s16(mask, sign));

	return vbslq_s16(vcgtq_u16(mag, vdupq_n_u16(0x7f80U)), sign, ord);
}

static uint32_t bf16_argmax(const uint16_t *src, uint32_t count)
{
	int16_t best_ord = INT16_MIN;
	uint32_t best_idx = 0;
	uint32_t i = 0;

	for (; count - i >= 32U; i += 32U) {
		int16x8_t o0 = bf16_order8(src + i);
		int16x8_t o1 = bf16_order8(src + i + 8U);
		int16x8_t o2 = bf16_order8(src + i + 16U);
		int16x8_t o3 = bf16_order8(src + i + 24U);
		int16_t block_max = vmaxvq_s16(vmaxq_s16(vmaxq_s16(o0, o1), vmaxq_s16(o2, o3)));

		if (block_max > best_ord) {
			int16_t ord[32];

			vst1q_s16(ord, o0);
			vst1q_s16(ord + 8, o1);
			vst1q_s16(ord + 16, o2);
			vst1q_s16(ord + 24, o3);
			for (uint32_t j = 0; j < 32U; j++) {
				if (ord[j] == block_max) {
					best_ord = block_max;
					best_idx = i + j;
					break;
				}
			}
		}
	}
	for (; i < count; i++) {
		uint16_t mag = src[i] & 0x7fffU;
		int16_t ord = (src[i] & 0x8000U) && mag ? (int16_t)~mag : (int16_t)mag;

		if (mag <= 0x7f80U && ord > best_ord) {
			best_ord = ord;
			best_idx = i;
		}
	}
	return best_idx;
}
#endif

static uint32_t sample_logits_bf16_or_f32(const void *raw, bool is_bf16, uint32_t vocab,
					  struct sampler_state *st)
{
	if (!raw || !vocab) {
		return 0;
	}
	const uint16_t *b16 = (const uint16_t *)raw;
	const float *f32 = (const float *)raw;

	if (st->temperature <= 0.0f && st->rep_penalty <= 1.0f) {
#ifdef __aarch64__
		if (is_bf16) {
			return bf16_argmax(b16, vocab);
		}
#endif
		uint32_t best = 0;
		float best_v = is_bf16 ? bf16_to_f32(b16[0]) : f32[0];

		for (uint32_t i = 1; i < vocab; i++) {
			float v = is_bf16 ? bf16_to_f32(b16[i]) : f32[i];

			if (v > best_v) {
				best_v = v;
				best = i;
			}
		}
		return best;
	}

	uint32_t k = st->top_k ? st->top_k : 40U;

	if (k > vocab) {
		k = vocab;
	}
	if (k > 256U) {
		k = 256U;
	}
	struct cand top[256];
	uint32_t n = 0;
	uint32_t min_idx = 0;
	float min_val = -1e30f;

	uint32_t win_start = (st->penalty_window && st->hist_len > st->penalty_window)
			     ? st->hist_len - st->penalty_window : 0;

	for (uint32_t i = 0; i < vocab; i++) {
		float v = is_bf16 ? bf16_to_f32(b16[i]) : f32[i];

		if (st->rep_penalty > 1.0f) {
			for (uint32_t h = win_start; h < st->hist_len; h++) {
				if (st->history[h] == i) {
					v = (v > 0.0f) ? (v / st->rep_penalty)
						       : (v * st->rep_penalty);
					break;
				}
			}
		}
		if (n < k) {
			top[n] = (struct cand){ .id = i, .val = v };
			if (n == 0 || v < min_val) {
				min_val = v;
				min_idx = n;
			}
			n++;
		} else if (v > min_val) {
			top[min_idx] = (struct cand){ .id = i, .val = v };
			min_val = top[0].val;
			min_idx = 0;
			for (uint32_t j = 1; j < k; j++) {
				if (top[j].val < min_val) {
					min_val = top[j].val;
					min_idx = j;
				}
			}
		}
	}
	qsort(top, n, sizeof(top[0]), cmp_cand_desc);
	if (st->temperature <= 0.0f) {
		return top[0].id;
	}
	float inv_t = 1.0f / st->temperature;
	float max_v = top[0].val;
	float sum = 0.0f;

	for (uint32_t i = 0; i < n; i++) {
		top[i].val = expf((top[i].val - max_v) * inv_t);
		sum += top[i].val;
	}
	float cutoff = sum;

	if (st->top_p > 0.0f && st->top_p < 1.0f) {
		float cum = 0.0f;

		for (uint32_t i = 0; i < n; i++) {
			cum += top[i].val;
			if (cum >= sum * st->top_p) {
				n = i + 1;
				cutoff = cum;
				break;
			}
		}
	}
	float r = (float)(xorshift64(&st->rng) >> 40) / (float)(1ULL << 24) * cutoff;
	float acc = 0.0f;

	for (uint32_t i = 0; i < n; i++) {
		acc += top[i].val;
		if (acc >= r) {
			return top[i].id;
		}
	}
	return top[0].id;
}

#if defined(__aarch64__) && defined(AX_LLM_TEST_BF16_ARGMAX)
int main(void)
{
	static const uint16_t edges[] = {
		0xff80, 0xc120, 0x8000, 0x0000, 0x4120, 0x7f80, 0x7fc0, 0xffc0,
	};
	uint16_t logits[65];
	struct sampler_state st = {0};

	for (size_t i = 0; i < sizeof(edges) / sizeof(edges[0]); i++) {
		for (size_t j = 0; j < sizeof(edges) / sizeof(edges[0]); j++) {
			float a = bf16_to_f32(edges[i]);
			float b = bf16_to_f32(edges[j]);

			for (uint32_t pos = 1; pos <= 64U; pos++) {
				for (uint32_t k = 0; k < 65U; k++) {
					logits[k] = k == pos ? edges[j] : edges[i];
				}
				uint32_t want = !isnan(b) && (isnan(a) || b > a) ? pos : 0;

				if (sample_logits_bf16_or_f32(logits, true, 65U, &st) != want) {
					return EXIT_FAILURE;
				}
			}
		}
	}
	return EXIT_SUCCESS;
}
#endif

#define SYS_FNS(X) \
	X(AX_SYS_Init) X(AX_SYS_Deinit) \
	X(AX_SYS_MemAlloc) X(AX_SYS_MemAllocCached) X(AX_SYS_MemFree) \
	X(AX_SYS_MflushCache) X(AX_SYS_MinvalidateCache)

#define ENG_FNS(X) \
	X(AX_ENGINE_Init) X(AX_ENGINE_Deinit) \
	X(AX_ENGINE_CreateHandle) X(AX_ENGINE_DestroyHandle) \
	X(AX_ENGINE_CreateContext) X(AX_ENGINE_CreateContextV2) \
	X(AX_ENGINE_GetIOInfo) X(AX_ENGINE_GetGroupIOInfoCount) \
	X(AX_ENGINE_GetGroupIOInfo) X(AX_ENGINE_RunSync) \
	X(AX_ENGINE_RunSyncV2) X(AX_ENGINE_RunGroupIOSync) X(AX_ENGINE_GetCMMUsage)

#define DECL_FN(fn) __typeof__(&fn) fn;

struct cmm_buf {
	AX_U64 phy;
	void  *vir;
	size_t size;
	bool   cached;
};

struct group_desc {
	uint32_t gid;
	uint64_t io_bytes;
	uint32_t n_inputs;
	uint32_t n_outputs;
	int      in_input;
	int      in_indices;
	int      in_mask;
	int      in_k_cache;
	int      in_v_cache;
	int      out_output;
	int      out_k_cache;
	int      out_v_cache;
	uint32_t idx_elems;   /* 1 = decode, >1 = prefill chunk size */
	uint32_t idx_elem_sz; /* 4 for u32/s32, 2 for u16/s16 */
	uint32_t mask_elems;  /* Total BF16 elements in mask */
	uint32_t kv_cap;      /* KV history token capacity for this group */
	uint32_t kv_dim;      /* K/V vector elements per token */
	uint32_t hidden_size; /* Hidden dim elements per token */
	uint32_t in_sizes[8];
	uint32_t out_sizes[8];
	bool     is_decode;
};

struct layer_slot {
	AX_ENGINE_HANDLE    handle;
	AX_ENGINE_CONTEXT_T ctx;
	uint32_t            group_count;
	struct group_desc   groups[MAX_GROUPS];
	struct cmm_buf      k_cache;
	struct cmm_buf      v_cache;
	struct cmm_buf      k_tree;
	struct cmm_buf      v_tree;
	uint32_t            kv_dim;
	uint32_t            max_kv_len;
	uint32_t            cmm_bytes;
};

struct ax_llm_runtime {
	struct profiler prof;
	void *math_lib, *sys_lib, *eng_lib;
	bool  sys_ready, eng_ready;
	SYS_FNS(DECL_FN)
	ENG_FNS(DECL_FN)

	/* Mode flags. */
	bool loaded;
	bool multi_layer;

	/* Single-graph fallback state. */
	AX_ENGINE_HANDLE      single_handle;
	AX_ENGINE_IO_T        single_io;
	AX_ENGINE_IO_BUFFER_T single_in[2], single_out;
	bool                  single_logits;
	uint32_t              single_hist[MAX_HISTORY];
	uint32_t              single_count;

	/* Multi-layer LLM/VLM state. */
	uint32_t          n_layers;
	struct layer_slot layers[ZAXB_MAX_LAYERS];

	AX_ENGINE_HANDLE  post_handle;
	AX_ENGINE_CONTEXT_T post_ctx;
	uint32_t          post_cmm_bytes;
	bool              post_out_bf16;
	struct cmm_buf    post_in;
	struct cmm_buf    post_out;

	AX_ENGINE_HANDLE  vision_handle;
	AX_ENGINE_CONTEXT_T vision_ctx;
	uint32_t          vision_cmm_bytes;
	struct cmm_buf    vision_in;
	struct cmm_buf    vision_out;
	uint32_t          vision_tokens;
	bool              vision_ready;

	/* Shared CMM ping-pong scratch across all layers. */
	struct cmm_buf    hidden_a;
	struct cmm_buf    hidden_b;
	struct cmm_buf    indices_buf;
	struct cmm_buf    mask_buf;
	struct cmm_buf    k_out_buf;
	struct cmm_buf    v_out_buf;

	/* Embedding storage (owned malloc or mmap from local file). */
	uint8_t          *embed_ptr;
	size_t            embed_bytes;
	uint32_t          embed_dtype;
	bool              embed_is_mmap;
	void             *file_mmap;
	size_t            file_mmap_size;

	/* Model dimensions & state. */
	uint32_t          vocab_size;
	uint32_t          hidden_size;
	uint32_t          prefill_chunk;
	uint32_t          max_kv_len;
	uint32_t          kv_pos;
	uint32_t          decode_mask_gid;
	uint32_t          decode_mask_pos;

	/* Streaming part staging buffer (one part at a time to save RAM). */
	uint8_t          *part_buf;
	size_t            part_cap;
	size_t            part_size;
	size_t            part_received;
	uint32_t          part_kind;
	uint32_t          part_index;
	uint32_t          part_extra;

	struct sampler_state sampler;
	struct ax_spec_state spec;
};

static void invalidate_decode_mask(struct ax_llm_runtime *rt)
{
	rt->decode_mask_gid = UINT32_MAX;
	rt->decode_mask_pos = UINT32_MAX;
}

static inline uint64_t prof_start(const struct ax_llm_runtime *rt)
{
	return rt->prof.mode ? prof_tick() : 0;
}

static inline void prof_finish(struct ax_llm_runtime *rt, uint64_t start, uint8_t track,
			       uint8_t op, uint16_t layer, uint32_t aux0, uint64_t bytes)
{
	if (rt->prof.mode) {
		prof_event(&rt->prof, start, prof_tick(), track, op, layer, aux0, bytes);
	}
}

static int cmm_alloc(struct ax_llm_runtime *rt, struct cmm_buf *b, size_t size, bool cached)
{
	memset(b, 0, sizeof(*b));
	if (!size) {
		return 0;
	}
	AX_S32 rc = cached
		    ? rt->AX_SYS_MemAllocCached(&b->phy, &b->vir, (AX_U32)size, 128,
						(const AX_S8 *)"zllm")
		    : rt->AX_SYS_MemAlloc(&b->phy, &b->vir, (AX_U32)size, 128,
					  (const AX_S8 *)"zllm");
	if (rc != 0 || !b->vir) {
		memset(b, 0, sizeof(*b));
		return -ENOMEM;
	}
	b->size = size;
	b->cached = cached;
	memset(b->vir, 0, size);
	if (cached) {
		(void)rt->AX_SYS_MflushCache(b->phy, b->vir, (AX_U32)size);
	}
	return 0;
}

static void cmm_free(struct ax_llm_runtime *rt, struct cmm_buf *b)
{
	if (b->vir && rt->sys_ready) {
		(void)rt->AX_SYS_MemFree(b->phy, b->vir);
	}
	memset(b, 0, sizeof(*b));
}

static inline void cmm_flush(struct ax_llm_runtime *rt, const struct cmm_buf *b,
			     size_t off, size_t len)
{
	if (b->cached && len) {
		(void)rt->AX_SYS_MflushCache(b->phy + off, (uint8_t *)b->vir + off, (AX_U32)len);
	}
}

static inline void cmm_inv(struct ax_llm_runtime *rt, const struct cmm_buf *b,
			   size_t off, size_t len)
{
	if (b->cached && len) {
		(void)rt->AX_SYS_MinvalidateCache(b->phy + off, (uint8_t *)b->vir + off,
						  (AX_U32)len);
	}
}

static bool name_eq(const char *a, const char *b)
{
	if (!a || !b) {
		return false;
	}
	while (*a && *b) {
		if (tolower((unsigned char)*a) != tolower((unsigned char)*b)) {
			return false;
		}
		a++;
		b++;
	}
	return *a == *b;
}

static int introspect_layer(struct ax_llm_runtime *rt, struct layer_slot *slot)
{
	AX_U32 count = 0;

	if (rt->AX_ENGINE_GetGroupIOInfoCount(slot->handle, &count) != 0 || count == 0) {
		return -EINVAL;
	}
	if (count > MAX_GROUPS) {
		count = MAX_GROUPS;
	}
	slot->group_count = count;
	slot->kv_dim = 0;
	slot->max_kv_len = 0;

	for (uint32_t g = 0; g < count; g++) {
		AX_ENGINE_IO_INFO_T *io = NULL;
		struct group_desc *gd = &slot->groups[g];

		memset(gd, 0, sizeof(*gd));
		gd->gid = g;
		gd->io_bytes = 0;
		gd->in_input = gd->in_indices = gd->in_mask = gd->in_k_cache = gd->in_v_cache = -1;
		gd->out_output = gd->out_k_cache = gd->out_v_cache = -1;

		if (rt->AX_ENGINE_GetGroupIOInfo(slot->handle, g, &io) != 0 || !io) {
			return -EIO;
		}
		gd->n_inputs = io->nInputSize;
		gd->n_outputs = io->nOutputSize;

		for (uint32_t i = 0; i < io->nInputSize; i++) {
			const char *nm = (const char *)io->pInputs[i].pName;

			if (i < 8U) {
				gd->in_sizes[i] = io->pInputs[i].nSize;
				gd->io_bytes += gd->in_sizes[i];
			}
			if (name_eq(nm, "input")) {
				gd->in_input = (int)i;
			} else if (name_eq(nm, "indices")) {
				gd->in_indices = (int)i;
				gd->idx_elem_sz = (io->pInputs[i].eDataType == AX_ENGINE_DT_UINT16 ||
						   io->pInputs[i].eDataType == AX_ENGINE_DT_SINT16)
						  ? 2U : 4U;
				gd->idx_elems = io->pInputs[i].nSize / gd->idx_elem_sz;
			} else if (name_eq(nm, "mask")) {
				gd->in_mask = (int)i;
				gd->mask_elems = io->pInputs[i].nSize / sizeof(uint16_t);
			} else if (name_eq(nm, "K_cache")) {
				gd->in_k_cache = (int)i;
			} else if (name_eq(nm, "V_cache")) {
				gd->in_v_cache = (int)i;
			}
		}
		for (uint32_t i = 0; i < io->nOutputSize; i++) {
			const char *nm = (const char *)io->pOutputs[i].pName;

			if (i < 8U) {
				gd->out_sizes[i] = io->pOutputs[i].nSize;
				gd->io_bytes += gd->out_sizes[i];
			}
			if (name_eq(nm, "output")) {
				gd->out_output = (int)i;
			} else if (name_eq(nm, "K_cache_out")) {
				gd->out_k_cache = (int)i;
			} else if (name_eq(nm, "V_cache_out")) {
				gd->out_v_cache = (int)i;
			}
		}
		if (gd->in_input < 0 || gd->in_indices < 0 || gd->in_mask < 0 ||
		    gd->out_output < 0 || gd->out_k_cache < 0 || gd->out_v_cache < 0 ||
	    gd->idx_elems == 0 || gd->mask_elems == 0) {
			return -ENOTSUP;
		}
		gd->is_decode = (gd->idx_elems == 1U);
		gd->hidden_size = io->pInputs[gd->in_input].nSize / (gd->idx_elems * sizeof(uint16_t));
		gd->kv_dim = io->pOutputs[gd->out_k_cache].nSize / (gd->idx_elems * sizeof(uint16_t));
		if (gd->is_decode) {
			gd->kv_cap = gd->mask_elems > 0 ? gd->mask_elems - 1U : 0U;
			if (gd->in_k_cache >= 0 && gd->kv_dim > 0) {
				uint32_t kcap = io->pInputs[gd->in_k_cache].nSize /
						(gd->kv_dim * sizeof(uint16_t));
				if (kcap > gd->kv_cap) {
					gd->kv_cap = kcap;
				}
			}
		} else {
			uint32_t cols = gd->mask_elems / gd->idx_elems;

			gd->kv_cap = cols > gd->idx_elems ? cols - gd->idx_elems : 0U;
		}
		if (gd->kv_dim > slot->kv_dim) {
			slot->kv_dim = gd->kv_dim;
		}
		if (gd->kv_cap > slot->max_kv_len) {
			slot->max_kv_len = gd->kv_cap;
		}
	}
	return (slot->kv_dim && slot->max_kv_len) ? 0 : -EINVAL;
}

static int instantiate_layer(struct ax_llm_runtime *rt, uint32_t idx,
			     const void *data, size_t size)
{
	if (idx >= ZAXB_MAX_LAYERS) {
		return -ENOSPC;
	}
	struct layer_slot *slot = &rt->layers[idx];

	if (slot->handle) {
		(void)rt->AX_ENGINE_DestroyHandle(slot->handle);
		slot->handle = NULL;
		slot->ctx = NULL;
	}
	cmm_free(rt, &slot->k_cache);
	cmm_free(rt, &slot->v_cache);
	cmm_free(rt, &slot->k_tree);
	cmm_free(rt, &slot->v_tree);

	if (rt->AX_ENGINE_CreateHandle(&slot->handle, data, (AX_U32)size) != 0 ||
	    rt->AX_ENGINE_CreateContextV2(slot->handle, &slot->ctx) != 0) {
		if (slot->handle) {
			(void)rt->AX_ENGINE_DestroyHandle(slot->handle);
			slot->handle = NULL;
		}
		return -EIO;
	}
	AX_ENGINE_CMM_INFO cmm = {0};

	if (rt->AX_ENGINE_GetCMMUsage(slot->handle, &cmm) == 0) {
		slot->cmm_bytes = cmm.nCMMSize;
	}
	int rc = introspect_layer(rt, slot);

	if (rc != 0) {
		(void)rt->AX_ENGINE_DestroyHandle(slot->handle);
		slot->handle = NULL;
		slot->ctx = NULL;
		return rc;
	}
	size_t kv_bytes = (size_t)slot->max_kv_len * slot->kv_dim * sizeof(uint16_t);
	uint32_t tree_rows = AX_SPEC_MAX_NODES;

	for (uint32_t g = 0; g < slot->group_count; g++) {
		if (slot->groups[g].idx_elems > tree_rows) {
			tree_rows = slot->groups[g].idx_elems;
		}
	}
	size_t tree_bytes = (size_t)tree_rows * slot->kv_dim * sizeof(uint16_t);

	if (cmm_alloc(rt, &slot->k_cache, kv_bytes, true) != 0 ||
	    cmm_alloc(rt, &slot->v_cache, kv_bytes, true) != 0 ||
	    cmm_alloc(rt, &slot->k_tree, tree_bytes, true) != 0 ||
	    cmm_alloc(rt, &slot->v_tree, tree_bytes, true) != 0) {
		cmm_free(rt, &slot->k_cache);
		cmm_free(rt, &slot->v_cache);
		cmm_free(rt, &slot->k_tree);
		cmm_free(rt, &slot->v_tree);
		(void)rt->AX_ENGINE_DestroyHandle(slot->handle);
		slot->handle = NULL;
		slot->ctx = NULL;
		return -ENOMEM;
	}
	if (idx == 0) {
		fprintf(stderr, "AX runtime: layer0 groups=%u kv_dim=%u max_kv=%u cmm=%u KiB\n",
			slot->group_count, slot->kv_dim, slot->max_kv_len,
			slot->cmm_bytes / 1024U);
	}
	if (idx + 1U > rt->n_layers) {
		rt->n_layers = idx + 1U;
	}
	if (rt->prof.ring) {
		rt->prof.ring->meta.layer_bytes[idx] = (uint32_t)size;
	}
	return 0;
}

static int instantiate_post(struct ax_llm_runtime *rt, const void *data, size_t size)
{
	if (rt->post_handle) {
		(void)rt->AX_ENGINE_DestroyHandle(rt->post_handle);
		rt->post_handle = NULL;
		rt->post_ctx = NULL;
	}
	cmm_free(rt, &rt->post_in);
	cmm_free(rt, &rt->post_out);

	if (rt->AX_ENGINE_CreateHandle(&rt->post_handle, data, (AX_U32)size) != 0 ||
	    rt->AX_ENGINE_CreateContext(rt->post_handle) != 0) {
		if (rt->post_handle) {
			(void)rt->AX_ENGINE_DestroyHandle(rt->post_handle);
			rt->post_handle = NULL;
		}
		return -EIO;
	}
	AX_ENGINE_CMM_INFO cmm = {0};

	if (rt->AX_ENGINE_GetCMMUsage(rt->post_handle, &cmm) == 0) {
		rt->post_cmm_bytes = cmm.nCMMSize;
	}
	AX_ENGINE_IO_INFO_T *io = NULL;

	if (rt->AX_ENGINE_GetIOInfo(rt->post_handle, &io) != 0 || !io ||
	    io->nInputSize < 1 || io->nOutputSize < 1) {
		return -EINVAL;
	}
	if (rt->vocab_size > 0U && io->pOutputs[0].nSize == rt->vocab_size * sizeof(uint16_t)) {
		rt->post_out_bf16 = true;
	} else if (rt->vocab_size > 0U && io->pOutputs[0].nSize == rt->vocab_size * sizeof(float)) {
		rt->post_out_bf16 = false;
	} else {
		rt->post_out_bf16 = (io->pOutputs[0].eDataType == AX_ENGINE_DT_UINT16 ||
				     io->pOutputs[0].eDataType == AX_ENGINE_DT_SINT16);
		uint32_t elem_sz = rt->post_out_bf16 ? sizeof(uint16_t) : sizeof(float);
		uint32_t vocab = io->pOutputs[0].nSize / elem_sz;

		if (vocab > 0U) {
			rt->vocab_size = vocab;
		}
	}
	fprintf(stderr, "AX runtime: post in=%uB(dt=%d) out=%uB(dt=%d bf16=%d) vocab=%u cmm=%u KiB\n",
		io->pInputs[0].nSize, io->pInputs[0].eDataType,
		io->pOutputs[0].nSize, io->pOutputs[0].eDataType,
		rt->post_out_bf16 ? 1 : 0, rt->vocab_size, rt->post_cmm_bytes / 1024U);
	if (cmm_alloc(rt, &rt->post_in, io->pInputs[0].nSize, true) != 0 ||
	    cmm_alloc(rt, &rt->post_out, io->pOutputs[0].nSize, true) != 0) {
		cmm_free(rt, &rt->post_in);
		cmm_free(rt, &rt->post_out);
		return -ENOMEM;
	}
	if (rt->prof.ring) {
		rt->prof.ring->meta.post_bytes = (uint32_t)size;
	}
	return 0;
}

static int instantiate_vision(struct ax_llm_runtime *rt, const void *data, size_t size)
{
	if (rt->vision_handle) {
		(void)rt->AX_ENGINE_DestroyHandle(rt->vision_handle);
		rt->vision_handle = NULL;
		rt->vision_ctx = NULL;
	}
	cmm_free(rt, &rt->vision_in);
	cmm_free(rt, &rt->vision_out);

	if (rt->AX_ENGINE_CreateHandle(&rt->vision_handle, data, (AX_U32)size) != 0 ||
	    rt->AX_ENGINE_CreateContextV2(rt->vision_handle, &rt->vision_ctx) != 0) {
		if (rt->vision_handle) {
			(void)rt->AX_ENGINE_DestroyHandle(rt->vision_handle);
			rt->vision_handle = NULL;
		}
		return -EIO;
	}
	AX_ENGINE_CMM_INFO cmm = {0};

	if (rt->AX_ENGINE_GetCMMUsage(rt->vision_handle, &cmm) == 0) {
		rt->vision_cmm_bytes = cmm.nCMMSize;
	}
	AX_ENGINE_IO_INFO_T *io = NULL;

	if (rt->AX_ENGINE_GetIOInfo(rt->vision_handle, &io) != 0 || !io ||
	    io->nInputSize < 1 || io->nOutputSize < 1) {
		return -EINVAL;
	}
	if (cmm_alloc(rt, &rt->vision_in, io->pInputs[0].nSize, true) != 0 ||
	    cmm_alloc(rt, &rt->vision_out, io->pOutputs[0].nSize, true) != 0) {
		cmm_free(rt, &rt->vision_in);
		cmm_free(rt, &rt->vision_out);
		return -ENOMEM;
	}
	rt->vision_ready = false;
	return 0;
}

static int allocate_shared_scratch(struct ax_llm_runtime *rt)
{
	uint32_t max_p = 1U;
	uint32_t max_kv = 0U;
	uint32_t max_kv_dim = 0U;
	uint32_t hidden = rt->hidden_size;

	for (uint32_t m = 0; m < rt->n_layers; m++) {
		struct layer_slot *s = &rt->layers[m];

		if (!s->handle) {
			return -EINVAL;
		}
		if (s->max_kv_len > max_kv) {
			max_kv = s->max_kv_len;
		}
		if (s->kv_dim > max_kv_dim) {
			max_kv_dim = s->kv_dim;
		}
		for (uint32_t g = 0; g < s->group_count; g++) {
			struct group_desc *gd = &s->groups[g];

			if (gd->idx_elems > max_p) {
				max_p = gd->idx_elems;
			}
			if (!hidden && gd->hidden_size) {
				hidden = gd->hidden_size;
			}
		}
	}
	if (!hidden || !max_kv || !max_kv_dim) {
		return -EINVAL;
	}
	rt->hidden_size = hidden;
	rt->prefill_chunk = max_p;
	rt->max_kv_len = max_kv;

	cmm_free(rt, &rt->hidden_a);
	cmm_free(rt, &rt->hidden_b);
	cmm_free(rt, &rt->indices_buf);
	cmm_free(rt, &rt->mask_buf);
	cmm_free(rt, &rt->k_out_buf);
	cmm_free(rt, &rt->v_out_buf);

	size_t hid_bytes = (size_t)max_p * hidden * sizeof(uint16_t);
	size_t idx_bytes = (size_t)max_p * sizeof(uint32_t);
	size_t mask_bytes = (size_t)max_p * (max_kv + max_p) * sizeof(uint16_t);
	size_t kvo_bytes = (size_t)max_p * max_kv_dim * sizeof(uint16_t);

	/* Reserve the entire final cache line for incremental mask flushes. */
	mask_bytes = (mask_bytes + CMM_LINE_BYTES - 1U) & ~(size_t)(CMM_LINE_BYTES - 1U);
	if (cmm_alloc(rt, &rt->hidden_a, hid_bytes, true) != 0 ||
	    cmm_alloc(rt, &rt->hidden_b, hid_bytes, true) != 0 ||
	    cmm_alloc(rt, &rt->indices_buf, idx_bytes, false) != 0 ||
	    cmm_alloc(rt, &rt->mask_buf, mask_bytes, true) != 0 ||
	    cmm_alloc(rt, &rt->k_out_buf, kvo_bytes, true) != 0 ||
	    cmm_alloc(rt, &rt->v_out_buf, kvo_bytes, true) != 0) {
		return -ENOMEM;
	}
	return 0;
}

static void embed_lookup_bf16(const struct ax_llm_runtime *rt, uint32_t tok, uint16_t *dst)
{
	if (!rt->embed_ptr || tok >= rt->vocab_size) {
		memset(dst, 0, rt->hidden_size * sizeof(uint16_t));
		return;
	}
	if (rt->embed_dtype == ZAXB_DTYPE_BF16) {
		const uint16_t *src = (const uint16_t *)rt->embed_ptr +
				      (size_t)tok * rt->hidden_size;
		memcpy(dst, src, rt->hidden_size * sizeof(uint16_t));
	} else if (rt->embed_dtype == ZAXB_DTYPE_FP16) {
		const uint16_t *src = (const uint16_t *)rt->embed_ptr +
				      (size_t)tok * rt->hidden_size;
		for (uint32_t i = 0; i < rt->hidden_size; i++) {
			dst[i] = f32_to_bf16(fp16_to_f32(src[i]));
		}
	} else {
		const float *src = (const float *)rt->embed_ptr +
				   (size_t)tok * rt->hidden_size;
		for (uint32_t i = 0; i < rt->hidden_size; i++) {
			dst[i] = f32_to_bf16(src[i]);
		}
	}
}

static const struct group_desc *pick_decode_group(const struct layer_slot *slot, uint32_t pos)
{
	const struct group_desc *best = NULL;

	for (uint32_t g = 0; g < slot->group_count; g++) {
		const struct group_desc *gd = &slot->groups[g];

		if (!gd->is_decode) {
			continue;
		}
		if (gd->kv_cap > pos && (!best || gd->kv_cap < best->kv_cap)) {
			best = gd;
		}
	}
	return best;
}

static const struct group_desc *pick_prefill_group(const struct layer_slot *slot,
						   uint32_t history_len, uint32_t chunk_len)
{
	const struct group_desc *best = NULL;

	for (uint32_t g = 0; g < slot->group_count; g++) {
		const struct group_desc *gd = &slot->groups[g];

		if (gd->is_decode || gd->idx_elems < chunk_len) {
			continue;
		}
		if (gd->kv_cap >= history_len && (!best || gd->kv_cap < best->kv_cap)) {
			best = gd;
		}
	}
	return best;
}

static int run_layer_group(struct ax_llm_runtime *rt, struct layer_slot *slot,
			   const struct group_desc *gd,
			   const struct cmm_buf *in_buf, const struct cmm_buf *out_buf,
			   uint32_t history_len, uint32_t valid_tokens, bool stage_tree)
{
	AX_ENGINE_IO_BUFFER_T in_b[8];
	AX_ENGINE_IO_BUFFER_T out_b[8];

	if (gd->n_inputs > 8 || gd->n_outputs > 8) {
		return -ENOTSUP;
	}
	size_t kv_slice_bytes = (size_t)valid_tokens * slot->kv_dim * sizeof(uint16_t);
	size_t kv_byte_off = (size_t)history_len * slot->kv_dim * sizeof(uint16_t);

	if (kv_byte_off + kv_slice_bytes > slot->k_cache.size ||
	    kv_byte_off + kv_slice_bytes > slot->v_cache.size) {
		return -ENOSPC;
	}
	/* The NPU owns complete decode rows until the next KV reset. */
	bool decode_kv_direct = gd->is_decode && valid_tokens == 1U && kv_byte_off % 128U == 0U &&
				kv_slice_bytes % CMM_LINE_BYTES == 0U &&
				gd->out_sizes[gd->out_k_cache] == kv_slice_bytes &&
				gd->out_sizes[gd->out_v_cache] == kv_slice_bytes;
	bool tree_kv_direct = stage_tree &&
			      slot->k_tree.size >= gd->out_sizes[gd->out_k_cache] &&
			      slot->v_tree.size >= gd->out_sizes[gd->out_v_cache];
	const struct cmm_buf *k_out = decode_kv_direct ? &slot->k_cache
				    : (tree_kv_direct ? &slot->k_tree : &rt->k_out_buf);
	const struct cmm_buf *v_out = decode_kv_direct ? &slot->v_cache
				    : (tree_kv_direct ? &slot->v_tree : &rt->v_out_buf);
	size_t out_off = decode_kv_direct ? kv_byte_off : 0;

	memset(in_b, 0, sizeof(in_b));
	memset(out_b, 0, sizeof(out_b));

	in_b[gd->in_input] = (AX_ENGINE_IO_BUFFER_T){
		.phyAddr = in_buf->phy, .pVirAddr = in_buf->vir,
		.nSize = gd->in_sizes[gd->in_input],
	};
	in_b[gd->in_indices] = (AX_ENGINE_IO_BUFFER_T){
		.phyAddr = rt->indices_buf.phy, .pVirAddr = rt->indices_buf.vir,
		.nSize = gd->in_sizes[gd->in_indices],
	};
	in_b[gd->in_mask] = (AX_ENGINE_IO_BUFFER_T){
		.phyAddr = rt->mask_buf.phy, .pVirAddr = rt->mask_buf.vir,
		.nSize = gd->in_sizes[gd->in_mask],
	};
	if (gd->in_k_cache >= 0) {
		in_b[gd->in_k_cache] = (AX_ENGINE_IO_BUFFER_T){
			.phyAddr = slot->k_cache.phy, .pVirAddr = slot->k_cache.vir,
			.nSize = gd->in_sizes[gd->in_k_cache],
		};
	}
	if (gd->in_v_cache >= 0) {
		in_b[gd->in_v_cache] = (AX_ENGINE_IO_BUFFER_T){
			.phyAddr = slot->v_cache.phy, .pVirAddr = slot->v_cache.vir,
			.nSize = gd->in_sizes[gd->in_v_cache],
		};
	}

	out_b[gd->out_output] = (AX_ENGINE_IO_BUFFER_T){
		.phyAddr = out_buf->phy, .pVirAddr = out_buf->vir,
		.nSize = gd->out_sizes[gd->out_output],
	};
	out_b[gd->out_k_cache] = (AX_ENGINE_IO_BUFFER_T){
		.phyAddr = k_out->phy + out_off, .pVirAddr = (uint8_t *)k_out->vir + out_off,
		.nSize = gd->out_sizes[gd->out_k_cache],
	};
	out_b[gd->out_v_cache] = (AX_ENGINE_IO_BUFFER_T){
		.phyAddr = v_out->phy + out_off, .pVirAddr = (uint8_t *)v_out->vir + out_off,
		.nSize = gd->out_sizes[gd->out_v_cache],
	};

	AX_ENGINE_IO_T io = {
		.pInputs = in_b, .nInputSize = gd->n_inputs,
		.pOutputs = out_b, .nOutputSize = gd->n_outputs,
	};
	uint16_t layer = (uint16_t)(slot - rt->layers);
	uint64_t t = prof_start(rt);
	int rc = rt->AX_ENGINE_RunGroupIOSync(slot->handle, slot->ctx, gd->gid, &io);

	prof_finish(rt, t, AX_TRACK_AX_NPU, AX_OP_NPU_LAYER, layer, gd->gid, gd->io_bytes);
	if (rc != 0) {
		return -EIO;
	}

	if (decode_kv_direct || tree_kv_direct) {
		if (rt->prof.mode) {
			t = prof_tick();
			prof_event(&rt->prof, t, t, AX_TRACK_VM1_CPU, AX_OP_KV_COPY, layer, 1, 0);
		}
		return 0;
	}

	t = prof_start(rt);
	cmm_inv(rt, &rt->k_out_buf, 0, kv_slice_bytes);
	cmm_inv(rt, &rt->v_out_buf, 0, kv_slice_bytes);
	prof_finish(rt, t, AX_TRACK_CMM_DMA, AX_OP_CMM_INV, layer, gd->gid, 2 * kv_slice_bytes);
	t = prof_start(rt);
	void *k_dst = stage_tree ? slot->k_tree.vir : (uint8_t *)slot->k_cache.vir + kv_byte_off;
	void *v_dst = stage_tree ? slot->v_tree.vir : (uint8_t *)slot->v_cache.vir + kv_byte_off;

	memcpy(k_dst, rt->k_out_buf.vir, kv_slice_bytes);
	memcpy(v_dst, rt->v_out_buf.vir, kv_slice_bytes);
	prof_finish(rt, t, AX_TRACK_VM1_CPU, AX_OP_KV_COPY, layer, gd->gid, 2 * kv_slice_bytes);
	if (stage_tree) {
		return 0;
	}
	t = prof_start(rt);
	cmm_flush(rt, &slot->k_cache, kv_byte_off, kv_slice_bytes);
	cmm_flush(rt, &slot->v_cache, kv_byte_off, kv_slice_bytes);
	prof_finish(rt, t, AX_TRACK_CMM_DMA, AX_OP_CMM_FLUSH, layer, gd->gid, 2 * kv_slice_bytes);
	return 0;
}

static int run_post_and_sample(struct ax_llm_runtime *rt, const struct cmm_buf *last_hidden,
			       uint32_t token_row, uint32_t *next_token)
{
	uint64_t t;

	size_t row_bytes = (size_t)rt->hidden_size * sizeof(uint16_t);
	size_t row_off = (size_t)token_row * row_bytes;
	uint64_t in_phy = last_hidden->phy + row_off;
	void *in_vir = (uint8_t *)last_hidden->vir + row_off;

	if (row_off + rt->post_in.size > last_hidden->size || (row_off % 128U) != 0U) {
		if (last_hidden->cached) {
			t = prof_start(rt);
			cmm_inv(rt, last_hidden, row_off, row_bytes);
			prof_finish(rt, t, AX_TRACK_CMM_DMA, AX_OP_CMM_INV, AXNPU_PROF_NO_LAYER,
				    0, row_bytes);
		}
		memcpy(rt->post_in.vir, (const uint8_t *)last_hidden->vir + row_off, row_bytes);
		t = prof_start(rt);
		cmm_flush(rt, &rt->post_in, 0, row_bytes);
		prof_finish(rt, t, AX_TRACK_CMM_DMA, AX_OP_CMM_FLUSH, AXNPU_PROF_NO_LAYER, 0,
			    row_bytes);
		in_phy = rt->post_in.phy;
		in_vir = rt->post_in.vir;
	}
	AX_ENGINE_IO_BUFFER_T in_b = {
		.phyAddr = in_phy,
		.pVirAddr = in_vir,
		.nSize = (AX_U32)rt->post_in.size,
	};
	AX_ENGINE_IO_BUFFER_T out_b = {
		.phyAddr = rt->post_out.phy,
		.pVirAddr = rt->post_out.vir,
		.nSize = (AX_U32)rt->post_out.size,
	};
	AX_ENGINE_IO_T io = {
		.pInputs = &in_b, .nInputSize = 1,
		.pOutputs = &out_b, .nOutputSize = 1,
	};

	t = prof_start(rt);
	int rc = rt->AX_ENGINE_RunSync(rt->post_handle, &io);

	prof_finish(rt, t, AX_TRACK_AX_NPU, AX_OP_NPU_POST, AXNPU_PROF_NO_LAYER, 0,
		    rt->post_in.size + rt->post_out.size);
	if (rc != 0) {
		return -EIO;
	}
	t = prof_start(rt);
	cmm_inv(rt, &rt->post_out, 0, rt->post_out.size);
	prof_finish(rt, t, AX_TRACK_CMM_DMA, AX_OP_CMM_INV, AXNPU_PROF_NO_LAYER, 0,
		    rt->post_out.size);
	t = prof_start(rt);
	uint32_t tok = sample_logits_bf16_or_f32(rt->post_out.vir, rt->post_out_bf16,
						 rt->vocab_size, &rt->sampler);
	prof_finish(rt, t, AX_TRACK_VM1_CPU, AX_OP_SAMPLE_LOGITS, AXNPU_PROF_NO_LAYER,
		    rt->vocab_size, rt->post_out.size);
	if (rt->sampler.hist_len < MAX_HISTORY) {
		rt->sampler.history[rt->sampler.hist_len++] = tok;
	}
	if (next_token) {
		*next_token = tok;
	}
	return 0;
}

struct ax_llm_runtime *ax_llm_create(void)
{
	struct ax_llm_runtime *rt = calloc(1, sizeof(*rt));

	if (rt) {
		rt->sampler.rng = 42ULL;
	}
	return rt;
}

void ax_llm_unload(struct ax_llm_runtime *rt)
{
	if (!rt) {
		return;
	}
	if (rt->prof.ring) {
		rt->prof.ring->meta = (struct axnpu_prof_meta){0};
	}
	if (rt->single_handle && rt->eng_ready) {
		(void)rt->AX_ENGINE_DestroyHandle(rt->single_handle);
	}
	rt->single_handle = NULL;
	for (int i = 0; i < 3; i++) {
		AX_ENGINE_IO_BUFFER_T *b = (i == 2) ? &rt->single_out : &rt->single_in[i];

		if (b->pVirAddr && rt->sys_ready) {
			(void)rt->AX_SYS_MemFree(b->phyAddr, b->pVirAddr);
		}
		memset(b, 0, sizeof(*b));
	}

	for (uint32_t m = 0; m < ZAXB_MAX_LAYERS; m++) {
		if (rt->layers[m].handle && rt->eng_ready) {
			(void)rt->AX_ENGINE_DestroyHandle(rt->layers[m].handle);
		}
		rt->layers[m].handle = NULL;
		rt->layers[m].ctx = NULL;
		cmm_free(rt, &rt->layers[m].k_cache);
		cmm_free(rt, &rt->layers[m].v_cache);
		cmm_free(rt, &rt->layers[m].k_tree);
		cmm_free(rt, &rt->layers[m].v_tree);
		rt->layers[m].cmm_bytes = 0;
	}
	rt->n_layers = 0;

	if (rt->post_handle && rt->eng_ready) {
		(void)rt->AX_ENGINE_DestroyHandle(rt->post_handle);
	}
	rt->post_handle = NULL;
	rt->post_ctx = NULL;
	rt->post_cmm_bytes = 0;
	cmm_free(rt, &rt->post_in);
	cmm_free(rt, &rt->post_out);

	if (rt->vision_handle && rt->eng_ready) {
		(void)rt->AX_ENGINE_DestroyHandle(rt->vision_handle);
	}
	rt->vision_handle = NULL;
	rt->vision_ctx = NULL;
	rt->vision_cmm_bytes = 0;
	cmm_free(rt, &rt->vision_in);
	cmm_free(rt, &rt->vision_out);
	rt->vision_tokens = 0;
	rt->vision_ready = false;

	cmm_free(rt, &rt->hidden_a);
	cmm_free(rt, &rt->hidden_b);
	cmm_free(rt, &rt->indices_buf);
	cmm_free(rt, &rt->mask_buf);
	cmm_free(rt, &rt->k_out_buf);
	cmm_free(rt, &rt->v_out_buf);

	if (rt->file_mmap) {
		munmap(rt->file_mmap, rt->file_mmap_size);
		rt->file_mmap = NULL;
		rt->file_mmap_size = 0;
	} else if (rt->embed_ptr && !rt->embed_is_mmap) {
		free(rt->embed_ptr);
	}
	rt->embed_ptr = NULL;
	rt->embed_bytes = 0;
	rt->embed_is_mmap = false;

	free(rt->part_buf);
	rt->part_buf = NULL;
	rt->part_cap = rt->part_size = rt->part_received = 0;

	rt->loaded = false;
	ax_spec_destroy(&rt->spec);
	rt->multi_layer = false;
	rt->kv_pos = 0;
	invalidate_decode_mask(rt);
	rt->single_count = 0;
	rt->sampler.hist_len = 0;
}

void ax_llm_close_hw(struct ax_llm_runtime *rt)
{
	if (!rt) {
		return;
	}
	ax_llm_unload(rt);
	if (rt->eng_ready) {
		(void)rt->AX_ENGINE_Deinit();
		rt->eng_ready = false;
	}
	if (rt->sys_ready) {
		(void)rt->AX_SYS_Deinit();
		rt->sys_ready = false;
	}
	if (rt->eng_lib) {
		dlclose(rt->eng_lib);
	}
	if (rt->sys_lib) {
		dlclose(rt->sys_lib);
	}
	if (rt->math_lib) {
		dlclose(rt->math_lib);
	}
	rt->eng_lib = rt->sys_lib = rt->math_lib = NULL;
}

void ax_llm_destroy(struct ax_llm_runtime *rt)
{
	if (!rt) {
		return;
	}
	ax_llm_close_hw(rt);
	prof_close(&rt->prof);
	free(rt);
}

int ax_llm_open_hw(struct ax_llm_runtime *rt)
{
	if (!rt) {
		return -EINVAL;
	}
	if (rt->sys_ready && rt->eng_ready) {
		return 0;
	}
	AX_ENGINE_NPU_ATTR_T attr = { .eHardMode = AX_ENGINE_VIRTUAL_NPU_DISABLE };

	rt->math_lib = dlopen("libm.so.6", RTLD_NOW | RTLD_GLOBAL);
	rt->sys_lib = dlopen("libax_sys.so", RTLD_NOW | RTLD_GLOBAL);
	if (!rt->sys_lib) {
		goto missing;
	}
	rt->eng_lib = dlopen("libax_engine.so", RTLD_NOW | RTLD_LOCAL);
	if (!rt->eng_lib) {
		goto missing;
	}
#define RESOLVE_FN(lib, fn)                                                                        \
	do {                                                                                       \
		rt->fn = dlsym(rt->lib, #fn);                                                      \
		if (!rt->fn) {                                                                     \
			goto missing;                                                              \
		}                                                                                  \
	} while (0)
#define RES_SYS(fn) RESOLVE_FN(sys_lib, fn);
#define RES_ENG(fn) RESOLVE_FN(eng_lib, fn);
	SYS_FNS(RES_SYS)
	ENG_FNS(RES_ENG)
#undef RES_SYS
#undef RES_ENG
#undef RESOLVE_FN

	if (rt->AX_SYS_Init() != 0) {
		return -EIO;
	}
	rt->sys_ready = true;
	if (rt->AX_ENGINE_Init(&attr) != 0) {
		return -EIO;
	}
	rt->eng_ready = true;
	return 0;

missing:
	fprintf(stderr, "AX runtime: %s\n", dlerror());
	return -ENODEV;
}

static bool token_dtype(AX_ENGINE_DATA_TYPE_T t)
{
	return t == AX_ENGINE_DT_UINT32 || t == AX_ENGINE_DT_SINT32;
}

int ax_llm_load_single(struct ax_llm_runtime *rt, const void *data, size_t size)
{
	if (!rt || !rt->eng_ready || !data || !size) {
		return -EINVAL;
	}
	ax_llm_unload(rt);

	AX_ENGINE_IO_INFO_T *info = NULL;

	if (rt->AX_ENGINE_CreateHandle(&rt->single_handle, data, (AX_U32)size) != 0 ||
	    rt->AX_ENGINE_CreateContext(rt->single_handle) != 0 ||
	    rt->AX_ENGINE_GetIOInfo(rt->single_handle, &info) != 0 || !info) {
		ax_llm_unload(rt);
		return -EIO;
	}
	if (!info->nInputSize || info->nInputSize > 2 || info->nOutputSize != 1) {
		ax_llm_unload(rt);
		return -ENOTSUP;
	}
	AX_ENGINE_IOMETA_T *in = info->pInputs, *out = info->pOutputs;

	rt->single_logits = (out->eDataType == AX_ENGINE_DT_FLOAT32);
	if (!token_dtype(in->eDataType) || !in->nSize || (in->nSize % 4) ||
	    (info->nInputSize == 2 && (!token_dtype(in[1].eDataType) || in[1].nSize != 4)) ||
	    !out->nSize || (out->nSize % 4) ||
	    (!rt->single_logits && (!token_dtype(out->eDataType) || out->nSize != 4))) {
		ax_llm_unload(rt);
		return -ENOTSUP;
	}
	for (uint32_t i = 0; i < info->nInputSize; i++) {
		if (rt->AX_SYS_MemAlloc(&rt->single_in[i].phyAddr, &rt->single_in[i].pVirAddr,
					in[i].nSize, 128, (const AX_S8 *)"zllm_in") != 0) {
			ax_llm_unload(rt);
			return -ENOMEM;
		}
		rt->single_in[i].nSize = in[i].nSize;
	}
	if (rt->AX_SYS_MemAlloc(&rt->single_out.phyAddr, &rt->single_out.pVirAddr,
				out->nSize, 128, (const AX_S8 *)"zllm_out") != 0) {
		ax_llm_unload(rt);
		return -ENOMEM;
	}
	rt->single_out.nSize = out->nSize;
	rt->single_io = (AX_ENGINE_IO_T){
		.pInputs = rt->single_in, .nInputSize = info->nInputSize,
		.pOutputs = &rt->single_out, .nOutputSize = 1,
	};
	rt->vocab_size = rt->single_logits ? out->nSize / sizeof(float) : 0U;
	if (ax_spec_init(&rt->spec, MAX_HISTORY + 1U)) {
		ax_llm_unload(rt);
		return -ENOMEM;
	}
	rt->loaded = true;
	rt->multi_layer = false;
	return 0;
}

int ax_llm_part_begin(struct ax_llm_runtime *rt, uint32_t kind, uint32_t index,
		      uint32_t extra, size_t size)
{
	if (!rt || !rt->eng_ready || !size) {
		return -EINVAL;
	}
	if (kind == ZAXB_SEC_EMBED) {
		if (rt->embed_ptr && !rt->embed_is_mmap) {
			free(rt->embed_ptr);
		}
		rt->embed_ptr = malloc(size);
		if (!rt->embed_ptr) {
			return -ENOMEM;
		}
		rt->embed_bytes = size;
		rt->embed_is_mmap = false;
		rt->embed_dtype = (extra >> 16) & 0xffffU;
		rt->hidden_size = extra & 0xffffU;
		if (rt->hidden_size) {
			size_t esz = (rt->embed_dtype == ZAXB_DTYPE_FP32) ? 4U : 2U;
			rt->vocab_size = (uint32_t)(size / (rt->hidden_size * esz));
		}
	} else if (kind == ZAXB_SEC_LAYER || kind == ZAXB_SEC_POST || kind == ZAXB_SEC_VISION) {
		if (size > rt->part_cap) {
			uint8_t *nb = realloc(rt->part_buf, size);

			if (!nb) {
				return -ENOMEM;
			}
			rt->part_buf = nb;
			rt->part_cap = size;
		}
	} else {
		return -EINVAL;
	}
	rt->part_kind = kind;
	rt->part_index = index;
	rt->part_extra = extra;
	rt->part_size = size;
	rt->part_received = 0;
	return 0;
}

int ax_llm_part_chunk(struct ax_llm_runtime *rt, size_t offset, const void *data, size_t size)
{
	if (!rt || !data || !size || offset != rt->part_received ||
	    size > rt->part_size - rt->part_received) {
		return -EINVAL;
	}
	if (rt->part_kind == ZAXB_SEC_EMBED) {
		memcpy(rt->embed_ptr + offset, data, size);
		rt->part_received += size;
		return 0;
	}
	memcpy(rt->part_buf + offset, data, size);
	rt->part_received += size;
	if (rt->part_received < rt->part_size) {
		return 0;
	}
	int rc = 0;

	if (rt->part_kind == ZAXB_SEC_LAYER) {
		rc = instantiate_layer(rt, rt->part_index, rt->part_buf, rt->part_size);
	} else if (rt->part_kind == ZAXB_SEC_POST) {
		rc = instantiate_post(rt, rt->part_buf, rt->part_size);
	} else if (rt->part_kind == ZAXB_SEC_VISION) {
		rc = instantiate_vision(rt, rt->part_buf, rt->part_size);
	}
	rt->part_size = rt->part_received = 0;
	return rc;
}

int ax_llm_commit_multi(struct ax_llm_runtime *rt)
{
	if (!rt || !rt->eng_ready || !rt->embed_ptr || !rt->n_layers || !rt->post_handle) {
		return -EINVAL;
	}
	free(rt->part_buf);
	rt->part_buf = NULL;
	rt->part_cap = rt->part_size = rt->part_received = 0;

	int rc = allocate_shared_scratch(rt);

	if (!rc) {
		ax_spec_destroy(&rt->spec);
		rc = ax_spec_init(&rt->spec, rt->max_kv_len + 1U);
	}
	if (rc != 0) {
		return rc;
	}
	rt->loaded = true;
	rt->multi_layer = true;
	if (rt->prof.ring) {
		struct axnpu_prof_meta *meta = &rt->prof.ring->meta;

		meta->n_layers = rt->n_layers;
		meta->hidden_size = rt->hidden_size;
		meta->kv_dim = rt->layers[0].kv_dim;
		meta->vocab_size = rt->vocab_size;
	}
	ax_llm_kv_reset(rt);
	return 0;
}

static int load_file_to_mem(const char *path, void **buf_out, size_t *size_out)
{
	int fd = open(path, O_RDONLY);
	struct stat st;

	if (fd < 0) {
		return -errno;
	}
	if (fstat(fd, &st) != 0 || st.st_size <= 0) {
		close(fd);
		return -EINVAL;
	}
	void *p = mmap(NULL, (size_t)st.st_size, PROT_READ, MAP_PRIVATE, fd, 0);

	close(fd);
	if (p == MAP_FAILED) {
		return -errno;
	}
	*buf_out = p;
	*size_out = (size_t)st.st_size;
	return 0;
}

static int open_zaxb_file(struct ax_llm_runtime *rt, const char *path)
{
	void *map = NULL;
	size_t map_sz = 0;
	int rc = load_file_to_mem(path, &map, &map_sz);

	if (rc != 0) {
		return rc;
	}
	if (map_sz < sizeof(struct zaxb_header)) {
		munmap(map, map_sz);
		return -EINVAL;
	}
	const struct zaxb_header *hdr = (const struct zaxb_header *)map;

	if (hdr->magic != ZAXB_MAGIC || hdr->version != ZAXB_VERSION ||
	    hdr->sections_offset + (size_t)hdr->section_count * sizeof(struct zaxb_section) > map_sz) {
		munmap(map, map_sz);
		return -EINVAL;
	}
	ax_llm_unload(rt);
	rt->file_mmap = map;
	rt->file_mmap_size = map_sz;
	rt->vocab_size = hdr->vocab_size;
	rt->hidden_size = hdr->hidden_size;
	rt->embed_dtype = hdr->embed_dtype;

	const struct zaxb_section *secs =
		(const struct zaxb_section *)((const uint8_t *)map + hdr->sections_offset);

	for (uint32_t i = 0; i < hdr->section_count; i++) {
		if (secs[i].offset + secs[i].size > map_sz) {
			ax_llm_unload(rt);
			return -EINVAL;
		}
		const uint8_t *sec_p = (const uint8_t *)map + secs[i].offset;

		if (secs[i].kind == ZAXB_SEC_EMBED) {
			rt->embed_ptr = (uint8_t *)sec_p;
			rt->embed_bytes = secs[i].size;
			rt->embed_is_mmap = true;
		} else if (secs[i].kind == ZAXB_SEC_LAYER) {
			rc = instantiate_layer(rt, secs[i].index, sec_p, secs[i].size);
			if (rc != 0) {
				ax_llm_unload(rt);
				return rc;
			}
		} else if (secs[i].kind == ZAXB_SEC_POST) {
			rc = instantiate_post(rt, sec_p, secs[i].size);
			if (rc != 0) {
				ax_llm_unload(rt);
				return rc;
			}
		} else if (secs[i].kind == ZAXB_SEC_VISION) {
			rc = instantiate_vision(rt, sec_p, secs[i].size);
			if (rc != 0) {
				ax_llm_unload(rt);
				return rc;
			}
		}
	}
	rc = ax_llm_commit_multi(rt);
	if (rc != 0) {
		ax_llm_unload(rt);
	}
	return rc;
}

static int parse_layer_index(const char *name, uint32_t *idx_out)
{
	const char *p = strstr(name, "_l");

	while (p) {
		if (isdigit((unsigned char)p[2])) {
			const char *q = p + 2;
			uint32_t v = 0;

			while (isdigit((unsigned char)*q)) {
				v = v * 10U + (uint32_t)(*q - '0');
				q++;
			}
			if (!strcmp(q, "_together.axmodel") || !strcmp(q, ".axmodel")) {
				*idx_out = v;
				return 0;
			}
		}
		p = strstr(p + 2, "_l");
	}
	return -1;
}

static int open_model_dir(struct ax_llm_runtime *rt, const char *dir_path)
{
	DIR *d = opendir(dir_path);

	if (!d) {
		return -errno;
	}
	ax_llm_unload(rt);

	struct dirent *de;
	char full[512];
	int rc = 0;

	while ((de = readdir(d)) != NULL) {
		const char *nm = de->d_name;
		size_t nlen = strlen(nm);

		if (nm[0] == '.') {
			continue;
		}
		int len = snprintf(full, sizeof(full), "%s/%s", dir_path, nm);

		if (len < 0 || (size_t)len >= sizeof(full)) {
			rc = -ENAMETOOLONG;
			break;
		}

		uint32_t lidx = 0;

		if (nlen > 8 && !strcmp(nm + nlen - 8, ".axmodel")) {
			void *fmap = NULL;
			size_t fsz = 0;

			if (parse_layer_index(nm, &lidx) == 0) {
				rc = load_file_to_mem(full, &fmap, &fsz);
				if (!rc) {
					rc = instantiate_layer(rt, lidx, fmap, fsz);
					munmap(fmap, fsz);
				}
			} else if (strstr(nm, "post")) {
				rc = load_file_to_mem(full, &fmap, &fsz);
				if (!rc) {
					rc = instantiate_post(rt, fmap, fsz);
					munmap(fmap, fsz);
				}
			} else if (strstr(nm, "vit") || strstr(nm, "vision") || strstr(nm, "vpm")) {
				rc = load_file_to_mem(full, &fmap, &fsz);
				if (!rc) {
					rc = instantiate_vision(rt, fmap, fsz);
					munmap(fmap, fsz);
				}
			}
			if (rc != 0) {
				break;
			}
		} else if (strstr(nm, "embed") && nlen > 4 && !strcmp(nm + nlen - 4, ".bin")) {
			void *fmap = NULL;
			size_t fsz = 0;

			rc = load_file_to_mem(full, &fmap, &fsz);
			if (rc != 0) {
				break;
			}
			rt->file_mmap = fmap;
			rt->file_mmap_size = fsz;
			rt->embed_ptr = (uint8_t *)fmap;
			rt->embed_bytes = fsz;
			rt->embed_is_mmap = true;
			if (strstr(nm, "bfloat16") || strstr(nm, "bf16")) {
				rt->embed_dtype = ZAXB_DTYPE_BF16;
			} else if (strstr(nm, "fp16") || strstr(nm, "float16")) {
				rt->embed_dtype = ZAXB_DTYPE_FP16;
			} else if (strstr(nm, "fp32") || strstr(nm, "float32")) {
				rt->embed_dtype = ZAXB_DTYPE_FP32;
			} else {
				rt->embed_dtype = ZAXB_DTYPE_BF16;
			}
		}
	}
	closedir(d);
	if (rc == 0) {
		rc = ax_llm_commit_multi(rt);
	}
	if (rc != 0) {
		ax_llm_unload(rt);
	}
	return rc;
}

int ax_llm_open_path(struct ax_llm_runtime *rt, const char *path)
{
	struct stat st;

	if (!rt || !rt->eng_ready || !path || !path[0]) {
		return -EINVAL;
	}
	if (stat(path, &st) != 0) {
		return -errno;
	}
	if (S_ISDIR(st.st_mode)) {
		return open_model_dir(rt, path);
	}
	return open_zaxb_file(rt, path);
}

void ax_llm_kv_reset(struct ax_llm_runtime *rt)
{
	if (!rt) {
		return;
	}
	ax_spec_reset(&rt->spec);
	rt->kv_pos = 0;
	invalidate_decode_mask(rt);
	rt->single_count = 0;
	rt->sampler.hist_len = 0;
	rt->vision_ready = false;
	for (uint32_t m = 0; m < rt->n_layers; m++) {
		if (rt->layers[m].k_cache.vir) {
			memset(rt->layers[m].k_cache.vir, 0, rt->layers[m].k_cache.size);
			cmm_flush(rt, &rt->layers[m].k_cache, 0, rt->layers[m].k_cache.size);
		}
		if (rt->layers[m].v_cache.vir) {
			memset(rt->layers[m].v_cache.vir, 0, rt->layers[m].v_cache.size);
			cmm_flush(rt, &rt->layers[m].v_cache, 0, rt->layers[m].v_cache.size);
		}
	}
}

void ax_llm_set_sampler(struct ax_llm_runtime *rt, const struct zllm_npu_rpc_sample_cfg *cfg)
{
	if (!rt || !cfg) {
		return;
	}
	memcpy(&rt->sampler.temperature, &cfg->temperature_bits, sizeof(float));
	memcpy(&rt->sampler.top_p, &cfg->top_p_bits, sizeof(float));
	memcpy(&rt->sampler.rep_penalty, &cfg->rep_penalty_bits, sizeof(float));
	rt->sampler.top_k = cfg->top_k;
	rt->sampler.penalty_window = cfg->penalty_window;
	if (cfg->rng_seed) {
		rt->sampler.rng = cfg->rng_seed;
	}
}

int ax_llm_get_info(const struct ax_llm_runtime *rt, struct ax_llm_info *out)
{
	if (!rt || !out) {
		return -EINVAL;
	}
	memset(out, 0, sizeof(*out));
	if (!rt->loaded) {
		return -ENOENT;
	}
	uint64_t cmm = rt->post_cmm_bytes + rt->vision_cmm_bytes +
		       rt->post_out.size + rt->vision_in.size + rt->vision_out.size +
		       rt->hidden_a.size + rt->hidden_b.size +
		       rt->indices_buf.size + rt->mask_buf.size +
		       rt->k_out_buf.size + rt->v_out_buf.size;

	for (uint32_t m = 0; m < rt->n_layers; m++) {
		cmm += rt->layers[m].cmm_bytes + rt->layers[m].k_cache.size +
		       rt->layers[m].v_cache.size + rt->layers[m].k_tree.size +
		       rt->layers[m].v_tree.size;
	}
	out->n_layers = rt->n_layers;
	out->prefill_chunk = rt->prefill_chunk;
	out->max_kv_len = rt->max_kv_len;
	out->hidden_size = rt->hidden_size;
	out->vocab_size = rt->vocab_size;
	out->cmm_used_kib = read_cmm_kib((uint32_t)(cmm / 1024ULL));
	out->has_vision = (rt->vision_handle != NULL);
	out->multi_layer = rt->multi_layer;
	return 0;
}

static int run_single_step(struct ax_llm_runtime *rt, const uint32_t *tokens, uint32_t count,
			   uint32_t *next_token)
{
	if (rt->single_count + count > MAX_HISTORY) {
		return -ENOSPC;
	}
	memcpy(rt->single_hist + rt->single_count, tokens, count * sizeof(uint32_t));
	rt->single_count += count;

	uint32_t cap = rt->single_in[0].nSize / sizeof(uint32_t);

	if (rt->single_count > cap) {
		return -ENOSPC;
	}
	memset(rt->single_in[0].pVirAddr, 0, rt->single_in[0].nSize);
	memcpy(rt->single_in[0].pVirAddr, rt->single_hist, rt->single_count * sizeof(uint32_t));
	if (rt->single_io.nInputSize == 2) {
		memcpy(rt->single_in[1].pVirAddr, &rt->single_count, sizeof(rt->single_count));
	}
	uint64_t t = prof_start(rt);
	int rc = rt->AX_ENGINE_RunSync(rt->single_handle, &rt->single_io);

	prof_finish(rt, t, AX_TRACK_AX_NPU, AX_OP_NPU_LAYER, 0, 0,
		    (uint64_t)rt->single_in[0].nSize + rt->single_in[1].nSize + rt->single_out.nSize);
	if (rc != 0) {
		return -EIO;
	}
	if (rt->single_logits) {
		t = prof_start(rt);
		*next_token = sample_logits_bf16_or_f32(rt->single_out.pVirAddr, false,
							rt->vocab_size, &rt->sampler);
		prof_finish(rt, t, AX_TRACK_VM1_CPU, AX_OP_SAMPLE_LOGITS, AXNPU_PROF_NO_LAYER,
			    rt->vocab_size, rt->single_out.nSize);
	} else {
		memcpy(next_token, rt->single_out.pVirAddr, sizeof(*next_token));
	}
	return 0;
}

static void finish_mask(struct ax_llm_runtime *rt, uint64_t start, const struct group_desc *gd,
			uint32_t rows, size_t mask_off, size_t mask_bytes)
{
	size_t idx_bytes = (size_t)rows * gd->idx_elem_sz;
	size_t line_mask = CMM_LINE_BYTES - 1U;
	size_t begin = mask_off & ~line_mask;
	size_t end = (mask_off + mask_bytes + line_mask) & ~line_mask;

	prof_finish(rt, start, AX_TRACK_VM1_CPU, AX_OP_MASK_IDX_PREP, AXNPU_PROF_NO_LAYER,
		    gd->gid, idx_bytes + mask_bytes);
	start = prof_start(rt);
	cmm_flush(rt, &rt->mask_buf, begin, end - begin);
	prof_finish(rt, start, AX_TRACK_CMM_DMA, AX_OP_CMM_FLUSH, AXNPU_PROF_NO_LAYER,
		    gd->gid, end - begin);
}

static void prepare_decode_mask(struct ax_llm_runtime *rt, const struct group_desc *gd,
				uint64_t start)
{
	uint16_t *mask = rt->mask_buf.vir;
	uint32_t pos = rt->kv_pos;

	if (rt->decode_mask_gid == gd->gid && rt->decode_mask_pos + 1U == pos &&
	    pos > 0U && pos <= gd->kv_cap) {
		mask[pos - 1U] = 0;
		finish_mask(rt, start, gd, 1U, (size_t)(pos - 1U) * sizeof(*mask), sizeof(*mask));
	} else {
		for (uint32_t i = 0; i < gd->mask_elems; i++) {
			mask[i] = i < pos ? 0 : BF16_NEG_INF;
		}
		mask[gd->mask_elems - 1U] = 0;
		finish_mask(rt, start, gd, 1U, 0, (size_t)gd->mask_elems * sizeof(*mask));
		rt->decode_mask_gid = gd->gid;
	}
	rt->decode_mask_pos = pos;
}

static int decode_one_multi(struct ax_llm_runtime *rt, uint32_t token,
			    bool run_post, uint32_t *next_token)
{
	if (rt->kv_pos >= rt->max_kv_len) {
		return -ENOSPC;
	}
	const struct group_desc *gd0 = pick_decode_group(&rt->layers[0], rt->kv_pos);

	if (!gd0) {
		return -ENOSPC;
	}
	size_t row_bytes = (size_t)rt->hidden_size * sizeof(uint16_t);
	uint64_t t = prof_start(rt);

	embed_lookup_bf16(rt, token, (uint16_t *)rt->hidden_a.vir);
	prof_finish(rt, t, AX_TRACK_VM1_CPU, AX_OP_EMBED_LOOKUP, AXNPU_PROF_NO_LAYER, 1, row_bytes);
	t = prof_start(rt);
	cmm_flush(rt, &rt->hidden_a, 0, row_bytes);
	prof_finish(rt, t, AX_TRACK_CMM_DMA, AX_OP_CMM_FLUSH, AXNPU_PROF_NO_LAYER, 0, row_bytes);

	t = prof_start(rt);
	if (gd0->idx_elem_sz == 2U) {
		((uint16_t *)rt->indices_buf.vir)[0] = (uint16_t)rt->kv_pos;
	} else {
		((uint32_t *)rt->indices_buf.vir)[0] = rt->kv_pos;
	}

	prepare_decode_mask(rt, gd0, t);

	const struct cmm_buf *cur_in = &rt->hidden_a;
	const struct cmm_buf *cur_out = &rt->hidden_b;

	for (uint32_t m = 0; m < rt->n_layers; m++) {
		const struct group_desc *gd = pick_decode_group(&rt->layers[m], rt->kv_pos);

		if (!gd) {
			return -ENOSPC;
		}
		int rc = run_layer_group(rt, &rt->layers[m], gd, cur_in, cur_out, rt->kv_pos,
					 1U, false);

		if (rc != 0) {
			return rc;
		}
		const struct cmm_buf *tmp = cur_in;

		cur_in = cur_out;
		cur_out = tmp;
	}
	rt->kv_pos++;
	if (!run_post) {
		return 0;
	}
	return run_post_and_sample(rt, cur_in, 0U, next_token);
}

static int prefill_rows(struct ax_llm_runtime *rt, const struct group_desc *gd0,
			const uint32_t *tokens, uint32_t chunk, bool inject_vision,
			const struct ax_spec_tree *tree, const struct cmm_buf **last_out)
{
	uint32_t p = gd0->idx_elems;
	uint32_t kv_hist = gd0->kv_cap;
	size_t hid_bytes = (size_t)p * rt->hidden_size * sizeof(uint16_t);
	uint16_t *emb = rt->hidden_a.vir;
	uint64_t t = prof_start(rt);

	memset(emb, 0, hid_bytes);
	for (uint32_t i = 0; i < chunk; i++) {
		embed_lookup_bf16(rt, tokens[i], emb + (size_t)i * rt->hidden_size);
	}
	if (inject_vision && rt->vision_ready && rt->vision_tokens > 0 &&
	    rt->vision_tokens <= chunk) {
		memcpy(emb, rt->vision_out.vir,
		       (size_t)rt->vision_tokens * rt->hidden_size * sizeof(uint16_t));
		rt->vision_ready = false;
	}
	prof_finish(rt, t, AX_TRACK_VM1_CPU, AX_OP_EMBED_LOOKUP, AXNPU_PROF_NO_LAYER,
		    chunk, hid_bytes);
	t = prof_start(rt);
	cmm_flush(rt, &rt->hidden_a, 0, hid_bytes);
	prof_finish(rt, t, AX_TRACK_CMM_DMA, AX_OP_CMM_FLUSH, AXNPU_PROF_NO_LAYER, 0, hid_bytes);

	t = prof_start(rt);
	memset(rt->indices_buf.vir, 0, (size_t)p * gd0->idx_elem_sz);
	for (uint32_t i = 0; i < chunk; i++) {
		uint32_t pos = rt->kv_pos + (tree ? tree->depth[i] : i);

		if (gd0->idx_elem_sz == 2U) {
			((uint16_t *)rt->indices_buf.vir)[i] = (uint16_t)pos;
		} else {
			((uint32_t *)rt->indices_buf.vir)[i] = pos;
		}
	}
	size_t cols = (size_t)kv_hist + p;
	uint16_t *mask = rt->mask_buf.vir;

	if (tree) {
		ax_spec_mask(tree, rt->kv_pos, p, kv_hist, BF16_NEG_INF, mask);
	} else {
		for (size_t i = 0; i < p * cols; i++) {
			mask[i] = BF16_NEG_INF;
		}
		for (uint32_t r = 0; r < chunk; r++) {
			uint16_t *row = mask + r * cols;

			memset(row, 0, rt->kv_pos * sizeof(*row));
			memset(row + kv_hist, 0, (r + 1U) * sizeof(*row));
		}
	}
	finish_mask(rt, t, gd0, p, 0, p * cols * sizeof(uint16_t));

	const struct cmm_buf *cur_in = &rt->hidden_a;
	const struct cmm_buf *cur_out = &rt->hidden_b;

	for (uint32_t m = 0; m < rt->n_layers; m++) {
		const struct group_desc *gd = pick_prefill_group(&rt->layers[m], rt->kv_pos, chunk);

		if (!gd) {
			return -ENOSPC;
		}
		int rc = run_layer_group(rt, &rt->layers[m], gd, cur_in, cur_out,
					 rt->kv_pos, chunk, tree != NULL);
		if (rc != 0) {
			return rc;
		}
		const struct cmm_buf *tmp = cur_in;

		cur_in = cur_out;
		cur_out = tmp;
	}
	*last_out = cur_in;
	return 0;
}

int ax_llm_prefill(struct ax_llm_runtime *rt, const uint32_t *tokens, uint32_t count,
		   uint32_t *next_token)
{
	if (!rt || !rt->loaded || !tokens || !count) {
		return -EINVAL;
	}
	invalidate_decode_mask(rt);
	if (!rt->multi_layer) {
		uint32_t pos = rt->single_count;
		int rc = run_single_step(rt, tokens, count, next_token);

		if (!rc) {
			for (uint32_t i = 0; i < count; i++) {
				ax_spec_set_root(&rt->spec, pos + i, tokens[i]);
			}
		}
		return rc;
	}
	if (count > rt->max_kv_len - rt->kv_pos) {
		return -ENOSPC;
	}
	for (uint32_t i = 0; i < count && rt->sampler.hist_len < MAX_HISTORY; i++) {
		rt->sampler.history[rt->sampler.hist_len++] = tokens[i];
	}

	uint32_t done = 0;
	const struct cmm_buf *last_out = &rt->hidden_a;
	uint32_t last_row = 0;

	while (done < count) {
		uint32_t rem = count - done;
		uint32_t chunk = (rt->prefill_chunk > 1U && rem > rt->prefill_chunk)
				 ? rt->prefill_chunk : rem;
		const struct group_desc *gd0 =
			(rt->prefill_chunk > 1U)
			? pick_prefill_group(&rt->layers[0], rt->kv_pos, chunk)
			: NULL;

		if (!gd0) {
			/* Fallback to decode-step prefill when past prefill bucket capacity. */
			for (uint32_t i = 0; i < rem; i++) {
				bool is_last = (i + 1U == rem);
				int rc = decode_one_multi(rt, tokens[done + i], is_last,
							  is_last ? next_token : NULL);
				if (rc != 0) {
					return rc;
				}
				ax_spec_set_root(&rt->spec, rt->kv_pos - 1U, tokens[done + i]);
			}
			return 0;
		}

		int rc = prefill_rows(rt, gd0, tokens + done, chunk, done == 0, NULL, &last_out);

		if (rc) {
			return rc;
		}
		for (uint32_t i = 0; i < chunk; i++) {
			ax_spec_set_root(&rt->spec, rt->kv_pos + i, tokens[done + i]);
		}
		last_row = chunk - 1U;
		rt->kv_pos += chunk;
		done += chunk;
	}
	return run_post_and_sample(rt, last_out, last_row, next_token);
}

static int decode_single(struct ax_llm_runtime *rt, uint32_t token, uint32_t *next_token)
{
	uint32_t pos = rt->multi_layer ? rt->kv_pos : rt->single_count;
	uint64_t start = prof_tick();
	int rc = rt->multi_layer ? decode_one_multi(rt, token, true, next_token)
				 : run_single_step(rt, &token, 1U, next_token);

	if (!rc) {
		double us = (double)(prof_tick() - start) / AXNPU_PROF_TICKS_PER_US;

		ax_spec_record_single(&rt->spec, us);
		ax_spec_set_root(&rt->spec, pos, token);
	}
	return rc;
}

int ax_llm_decode(struct ax_llm_runtime *rt, uint32_t token, uint32_t *next_token)
{
	if (!rt || !rt->loaded) {
		return -EINVAL;
	}
	uint32_t pred;
	int rc = decode_single(rt, token, &pred);

	if (!rc) {
		ax_spec_feed(&rt->spec, pred);
		if (next_token) {
			*next_token = pred;
		}
	}
	return rc;
}

static bool is_stop_token(uint32_t token, uint32_t eos_1, uint32_t eos_2, uint32_t im_end)
{
	return token == eos_1 || token == eos_2 || token == im_end;
}

static bool tree_allowed(const struct ax_llm_runtime *rt)
{
	return rt->multi_layer && rt->sampler.temperature <= 0.0f &&
	       rt->sampler.rep_penalty <= 1.0f;
}

static bool tree_group_supported(const struct ax_llm_runtime *rt, uint32_t count,
				 const struct group_desc *gd0)
{
	if (!tree_allowed(rt) || !gd0 || !count || count > AX_SPEC_MAX_NODES ||
	    count > rt->max_kv_len - rt->kv_pos ||
	    rt->post_in.size != (size_t)rt->hidden_size * sizeof(uint16_t) ||
	    (gd0->idx_elem_sz == 2U && rt->kv_pos + count - 1U > UINT16_MAX)) {
		return false;
	}
	/* Indices and mask are shared across layers. Validate before any NPU work. */
	for (uint32_t m = 0; m < rt->n_layers; m++) {
		const struct layer_slot *slot = &rt->layers[m];
		const struct group_desc *gd = pick_prefill_group(slot, rt->kv_pos, count);
		size_t bytes = (size_t)gd0->idx_elems * slot->kv_dim * sizeof(uint16_t);
		size_t history = (size_t)rt->kv_pos * slot->kv_dim * sizeof(uint16_t);

		if (!gd || gd->idx_elems != gd0->idx_elems || gd->idx_elem_sz != gd0->idx_elem_sz ||
		    gd->kv_cap != gd0->kv_cap || gd->kv_dim != slot->kv_dim ||
		    gd->hidden_size != rt->hidden_size || gd->n_inputs > 8U || gd->n_outputs > 8U ||
		    gd->mask_elems != (size_t)gd->idx_elems * (gd->kv_cap + gd->idx_elems) ||
		    rt->kv_pos + count > slot->max_kv_len ||
		    (rt->kv_pos && (gd->in_k_cache < 0 || gd->in_v_cache < 0)) ||
		    (gd->in_k_cache >= 0 && (gd->in_sizes[gd->in_k_cache] < history ||
					     gd->in_sizes[gd->in_k_cache] > slot->k_cache.size)) ||
		    (gd->in_v_cache >= 0 && (gd->in_sizes[gd->in_v_cache] < history ||
					     gd->in_sizes[gd->in_v_cache] > slot->v_cache.size)) ||
		    gd->out_sizes[gd->out_k_cache] != bytes ||
		    gd->out_sizes[gd->out_v_cache] != bytes ||
		    gd->out_sizes[gd->out_output] != gd0->idx_elems * rt->post_in.size) {
			return false;
		}
	}
	return true;
}

static void commit_tree(struct ax_llm_runtime *rt, const uint32_t *path, uint32_t length)
{
	uint32_t max_row = 0;

	for (uint32_t j = 0; j < length; j++) {
		if (path[j] > max_row) {
			max_row = path[j];
		}
	}
	for (uint32_t m = 0; m < rt->n_layers; m++) {
		struct layer_slot *slot = &rt->layers[m];
		size_t bytes = (size_t)slot->kv_dim * sizeof(uint16_t);
		size_t inv_bytes = (size_t)(max_row + 1U) * bytes;

		cmm_inv(rt, &slot->k_tree, 0, inv_bytes);
		cmm_inv(rt, &slot->v_tree, 0, inv_bytes);
		ax_spec_commit_rows(slot->k_cache.vir, slot->k_tree.vir, slot->kv_dim,
				    rt->kv_pos, path, length);
		ax_spec_commit_rows(slot->v_cache.vir, slot->v_tree.vir, slot->kv_dim,
				    rt->kv_pos, path, length);
		cmm_flush(rt, &slot->k_cache, rt->kv_pos * bytes, length * bytes);
		cmm_flush(rt, &slot->v_cache, rt->kv_pos * bytes, length * bytes);
	}
	rt->kv_pos += length;
	invalidate_decode_mask(rt);
}

static int verify_tree_multi(struct ax_llm_runtime *rt, const struct ax_spec_tree *tree,
			     uint32_t max_out, uint32_t eos_1, uint32_t eos_2, uint32_t im_end,
			     uint32_t *out_tokens, uint32_t *out_count, uint32_t *stop_reason)
{
	const struct group_desc *gd0 = pick_prefill_group(&rt->layers[0], rt->kv_pos, tree->count);

	if (!tree_group_supported(rt, tree->count, gd0)) {
		return -ENOTSUP;
	}
	uint64_t start = prof_tick();
	const struct cmm_buf *last_out;

	invalidate_decode_mask(rt);
	int rc = prefill_rows(rt, gd0, tree->token, tree->count, false, tree, &last_out);

	if (rc) {
		return rc;
	}
	/* Post reads 128-byte aligned hidden rows directly from last_out in CMM. */
	uint32_t path[AX_SPEC_MAX_DEPTH + 1U];
	uint32_t length = 0, n = 0, hist_len = rt->sampler.hist_len;
	int16_t cur = 0;
	uint64_t post_start = prof_tick();

	while (cur >= 0 && n < max_out) {
		uint32_t pred;

		path[length++] = (uint32_t)cur;
		rc = run_post_and_sample(rt, last_out, (uint32_t)cur, &pred);
		if (rc) {
			rt->sampler.hist_len = hist_len;
			return rc;
		}
		if (is_stop_token(pred, eos_1, eos_2, im_end)) {
			*stop_reason = 1U;
			break;
		}
		out_tokens[n++] = pred;
		if (n == max_out) {
			break;
		}
		cur = ax_spec_child(tree, cur, pred);
	}
	uint64_t post_ticks = prof_tick() - post_start;

	commit_tree(rt, path, length);
	for (uint32_t j = 0; j < n; j++) {
		if (cur < 0 && j + 1U == n) {
			ax_spec_record_miss(&rt->spec, out_tokens[j]);
		}
		ax_spec_feed(&rt->spec, out_tokens[j]);
	}
	*out_count = n;
	ax_spec_record_tree(&rt->spec, tree, path, length,
			    (double)(prof_tick() - start - post_ticks) / AXNPU_PROF_TICKS_PER_US,
			    (double)post_ticks / AXNPU_PROF_TICKS_PER_US / length);
	prof_finish(rt, start, AX_TRACK_VM1_CPU, AX_OP_SPEC_VERIFY, AXNPU_PROF_NO_LAYER,
		    (tree->count << 16) | length, 0);
	return 0;
}

int ax_llm_decode_spec(struct ax_llm_runtime *rt, uint32_t token, uint32_t max_out,
		       uint32_t eos_1, uint32_t eos_2, uint32_t im_end,
		       uint32_t *out_tokens, uint32_t *out_count, uint32_t *out_stop_reason)
{
	if (!rt || !rt->loaded || !max_out || !out_tokens || !out_count || !out_stop_reason) {
		return -EINVAL;
	}
	*out_count = 0;
	*out_stop_reason = 0;
	if (tree_allowed(rt) && max_out > 1U && rt->max_kv_len - rt->kv_pos >= 4U) {
		struct ax_spec_tree tree;

		ax_spec_set_root(&rt->spec, rt->kv_pos, token);
		ax_spec_build(&rt->spec, &tree, rt->max_kv_len - rt->kv_pos);
		rt->spec.output_limit = max_out;
		if (ax_spec_should_try(&rt->spec, &tree)) {
			int rc = verify_tree_multi(rt, &tree, max_out, eos_1, eos_2, im_end,
						   out_tokens, out_count, out_stop_reason);

			if (rc != -ENOTSUP) {
				return rc;
			}
			rt->spec.rounds_skipped++;
		}
	} else {
		rt->spec.rounds_skipped++;
	}
	uint32_t pred;
	int rc = decode_single(rt, token, &pred);

	if (rc) {
		return rc;
	}
	if (is_stop_token(pred, eos_1, eos_2, im_end)) {
		*out_stop_reason = 1U;
	} else {
		out_tokens[0] = pred;
		*out_count = 1U;
		ax_spec_feed(&rt->spec, pred);
	}
	return 0;
}

void ax_llm_spec_stats(const struct ax_llm_runtime *rt, uint32_t *rounds,
		       uint32_t *accepted, uint32_t *drafted)
{
	if (rounds) {
		*rounds = rt ? rt->spec.rounds_tried : 0;
	}
	if (accepted) {
		*accepted = rt ? rt->spec.total_accepted : 0;
	}
	if (drafted) {
		*drafted = rt ? rt->spec.total_drafted : 0;
	}
}

int ax_llm_vision_encode(struct ax_llm_runtime *rt, const void *data, size_t size,
			 uint32_t *out_tokens, uint32_t *out_hidden)
{
	if (!rt || !rt->vision_handle || !data || size != rt->vision_in.size) {
		return -EINVAL;
	}
	memcpy(rt->vision_in.vir, data, size);
	cmm_flush(rt, &rt->vision_in, 0, size);

	AX_ENGINE_IO_BUFFER_T in_b = {
		.phyAddr = rt->vision_in.phy, .pVirAddr = rt->vision_in.vir,
		.nSize = (AX_U32)rt->vision_in.size,
	};
	AX_ENGINE_IO_BUFFER_T out_b = {
		.phyAddr = rt->vision_out.phy, .pVirAddr = rt->vision_out.vir,
		.nSize = (AX_U32)rt->vision_out.size,
	};
	AX_ENGINE_IO_T io = {
		.pInputs = &in_b, .nInputSize = 1,
		.pOutputs = &out_b, .nOutputSize = 1,
	};
	if (rt->AX_ENGINE_RunSyncV2(rt->vision_handle, rt->vision_ctx, &io) != 0) {
		return -EIO;
	}
	cmm_inv(rt, &rt->vision_out, 0, rt->vision_out.size);
	rt->vision_tokens = rt->hidden_size
			    ? (uint32_t)(rt->vision_out.size / (rt->hidden_size * sizeof(uint16_t)))
			    : 0U;
	rt->vision_ready = (rt->vision_tokens > 0);
	if (out_tokens) {
		*out_tokens = rt->vision_tokens;
	}
	if (out_hidden) {
		*out_hidden = rt->hidden_size;
	}
	return 0;
}

#else /* Host / non-AX build stub for rpc-verify mode */

struct ax_llm_runtime {
	struct profiler prof;
};

struct ax_llm_runtime *ax_llm_create(void)
{
	return calloc(1, sizeof(struct ax_llm_runtime));
}

void ax_llm_destroy(struct ax_llm_runtime *rt)
{
	if (rt) {
		prof_close(&rt->prof);
	}
	free(rt);
}

int ax_llm_open_hw(struct ax_llm_runtime *rt)
{
	(void)rt;
	return -ENODEV;
}

void ax_llm_close_hw(struct ax_llm_runtime *rt)
{
	(void)rt;
}

void ax_llm_unload(struct ax_llm_runtime *rt)
{
	(void)rt;
}

int ax_llm_load_single(struct ax_llm_runtime *rt, const void *d, size_t s)
{
	(void)rt;
	(void)d;
	(void)s;
	return -ENODEV;
}

int ax_llm_part_begin(struct ax_llm_runtime *rt, uint32_t k, uint32_t i, uint32_t e, size_t s)
{
	(void)rt;
	(void)k;
	(void)i;
	(void)e;
	(void)s;
	return -ENODEV;
}

int ax_llm_part_chunk(struct ax_llm_runtime *rt, size_t o, const void *d, size_t s)
{
	(void)rt;
	(void)o;
	(void)d;
	(void)s;
	return -ENODEV;
}

int ax_llm_commit_multi(struct ax_llm_runtime *rt)
{
	(void)rt;
	return -ENODEV;
}

int ax_llm_open_path(struct ax_llm_runtime *rt, const char *p)
{
	(void)rt;
	(void)p;
	return -ENODEV;
}

void ax_llm_kv_reset(struct ax_llm_runtime *rt)
{
	(void)rt;
}

void ax_llm_set_sampler(struct ax_llm_runtime *rt, const struct zllm_npu_rpc_sample_cfg *c)
{
	(void)rt;
	(void)c;
}

int ax_llm_get_info(const struct ax_llm_runtime *rt, struct ax_llm_info *o)
{
	(void)rt;
	(void)o;
	return -ENODEV;
}

int ax_llm_prefill(struct ax_llm_runtime *rt, const uint32_t *t, uint32_t c, uint32_t *n)
{
	(void)rt;
	(void)t;
	(void)c;
	(void)n;
	return -ENODEV;
}

int ax_llm_decode(struct ax_llm_runtime *rt, uint32_t t, uint32_t *n)
{
	(void)rt;
	(void)t;
	(void)n;
	return -ENODEV;
}

int ax_llm_decode_spec(struct ax_llm_runtime *rt, uint32_t token, uint32_t max_out,
		       uint32_t eos_1, uint32_t eos_2, uint32_t im_end,
		       uint32_t *out_tokens, uint32_t *out_count, uint32_t *out_stop_reason)
{
	(void)rt;
	(void)token;
	(void)max_out;
	(void)eos_1;
	(void)eos_2;
	(void)im_end;
	(void)out_tokens;
	(void)out_count;
	(void)out_stop_reason;
	return -ENODEV;
}

void ax_llm_spec_stats(const struct ax_llm_runtime *rt, uint32_t *rounds,
		       uint32_t *accepted, uint32_t *drafted)
{
	(void)rt;
	if (rounds) {
		*rounds = 0;
	}
	if (accepted) {
		*accepted = 0;
	}
	if (drafted) {
		*drafted = 0;
	}
}

int ax_llm_vision_encode(struct ax_llm_runtime *rt, const void *d, size_t s, uint32_t *ot,
			 uint32_t *oh)
{
	(void)rt;
	(void)d;
	(void)s;
	(void)ot;
	(void)oh;
	return -ENODEV;
}

#endif

int ax_llm_set_prof_ring(struct ax_llm_runtime *rt, void *ptr, size_t size)
{
	if (!rt || !ptr || size < sizeof(struct axnpu_prof_vm1) ||
	    (uintptr_t)ptr % _Alignof(struct axnpu_prof_vm1)) {
		return -EINVAL;
	}
	struct profiler *p = &rt->prof;

	prof_counters(p, false);
	p->ring = ptr;
	p->mode = AX_PROF_OFF;
	p->step = 0;
	p->ring->meta = (struct axnpu_prof_meta){0};
	axnpu_prof_reset(&p->ring->header, p->mode);
	return 0;
}

int ax_llm_prof_ctl(struct ax_llm_runtime *rt, uint64_t mode)
{
	if (!rt || !rt->prof.ring || mode > AX_PROF_RESET) {
		return -EINVAL;
	}
	struct profiler *p = &rt->prof;

	if (mode == AX_PROF_RESET) {
		p->step = 0;
		axnpu_prof_reset(&p->ring->header, p->mode);
	} else {
		prof_counters(p, mode == AX_PROF_PMU);
		set_npu_monitor(mode == AX_PROF_PMU);
		p->mode = p->ring->header.mode = (uint32_t)mode;
	}
	if (p->mode == AX_PROF_PMU) {
		read_irqs(p, NULL);
	}
	return 0;
}

void ax_llm_prof_step_begin(struct ax_llm_runtime *rt, uint32_t tokens, uint64_t request)
{
	struct profiler *p = &rt->prof;

	if (!p->mode) {
		return;
	}
	uint64_t tick = prof_tick();

	if (request) {
		prof_event(p, tick, tick, AX_TRACK_IPC, AX_OP_RPC_VM1_WAKE, AXNPU_PROF_NO_LAYER,
			   tokens, request);
	}
	if (p->mode == AX_PROF_PMU) {
		for (unsigned int i = 0; i < 4; i++) {
			p->before[i] = prof_counter(p, i);
		}
	}
	tick = prof_tick();
	prof_event(p, tick, tick, AX_TRACK_VM1_CPU, AX_OP_STEP_BEGIN, AXNPU_PROF_NO_LAYER,
		   p->step, tokens);
}

void ax_llm_prof_step_end(struct ax_llm_runtime *rt, uint32_t tokens)
{
	struct profiler *p = &rt->prof;

	if (!p->mode) {
		return;
	}
	uint64_t tick = prof_tick();

	prof_event(p, tick, tick, AX_TRACK_VM1_CPU, AX_OP_STEP_END, AXNPU_PROF_NO_LAYER,
		   p->step, tokens);
	if (p->mode == AX_PROF_PMU) {
		struct axnpu_prof_hw_snap snap = { .step = p->step };
		uint64_t *counts[] = { &snap.cycles, &snap.inst, &snap.l1d_refill, &snap.l2d_refill };
		uint64_t *head = &p->ring->header.hw_idx;
		uint64_t idx = __atomic_load_n(head, __ATOMIC_RELAXED);

		for (unsigned int i = 0; i < 4; i++) {
			uint64_t end = prof_counter(p, i);

			*counts[i] = end >= p->before[i] ? end - p->before[i] : 0;
		}
		snap.cmm_kib = read_cmm_kib(0);
		read_irqs(p, &snap);
		if (read_npu_freq_x10(&snap.npu_freq_mhz_x10)) {
			snap.flags |= AXNPU_PROF_HW_F_NPU_FREQ;
		}
		if (read_npu_util_x10(&snap.npu_util_pct_x10)) {
			snap.flags |= AXNPU_PROF_HW_F_NPU_UTIL;
		}
		ax_llm_spec_stats(rt, &snap.spec_rounds, &snap.spec_accepted, &snap.spec_drafted);
		if (snap.spec_rounds || snap.spec_drafted) {
			snap.flags |= AXNPU_PROF_HW_F_SPEC;
		}
		p->ring->hw[idx % AXNPU_PROF_HW_COUNT] = snap;
		__atomic_store_n(head, idx + 1U, __ATOMIC_RELEASE);
		prof_event(p, tick, prof_tick(), AX_TRACK_HW_SNAP, AX_OP_HW_PMU_SNAP,
			   AXNPU_PROF_NO_LAYER, p->step, idx);
	}
	p->step++;
}
