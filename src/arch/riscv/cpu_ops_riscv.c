/*
 * Copyright (c) 2026 Process Mission
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#include "cpu_ops.h"

#include <math.h>
#include <stdio.h>
#include <string.h>

#include "rvv_kernels.h"
#include "rvv_runtime.h"
#include "zllm_quant.h"

static char g_backend_name[48];
static bool g_backend_named;

static inline uint16_t rd_u16_le(const uint8_t *p)
{
	return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static inline uint32_t rd_u32_le(const uint8_t *p)
{
	return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
	       ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

static inline void unpack_k4_scale_min(uint32_t j, const uint8_t *q, uint8_t *d, uint8_t *m)
{
	if (j < 4U) {
		*d = q[j] & 63U;
		*m = q[j + 4U] & 63U;
	} else {
		*d = (uint8_t)((q[j + 4U] & 0x0fU) | ((q[j - 4U] >> 6) << 4));
		*m = (uint8_t)((q[j + 4U] >> 4) | ((q[j] >> 6) << 4));
	}
}

static inline int32_t rv_round_rne_clamp_i8(float v)
{
	float r = rintf(v);
	int32_t q = (int32_t)r;

	if (q > 127) {
		return 127;
	}
	if (q < -127) {
		return -127;
	}
	return q;
}

const char *zllm_cpu_backend_name(void)
{
	if (!g_backend_named) {
#if defined(CONFIG_ZLLM_RISCV_RVV)
		if (zllm_riscv_rvv_available()) {
			(void)snprintf(g_backend_name, sizeof(g_backend_name),
				       "RISC-V RVA23 RVV-%u",
				       zllm_riscv_rvv_vlen_bits());
		} else {
			(void)snprintf(g_backend_name, sizeof(g_backend_name),
				       "RISC-V RV64GC");
		}
#else
		(void)snprintf(g_backend_name, sizeof(g_backend_name), "RISC-V RV64GC");
#endif
		g_backend_named = true;
	}
	return g_backend_name;
}

uint32_t zllm_cpu_dotprod_level(void)
{
#if defined(CONFIG_ZLLM_RISCV_RVV)
	return zllm_riscv_rvv_available() ? 2U : 1U;
#else
	return 1U;
#endif
}

uint64_t zllm_cpu_fetch_add_u64(uint64_t *ptr, uint64_t val)
{
	return __atomic_fetch_add(ptr, val, __ATOMIC_RELAXED);
}

void zllm_cpu_signal_event(void)
{
	__atomic_thread_fence(__ATOMIC_RELEASE);
}

void zllm_cpu_wait_backoff(uint32_t *spins, uint32_t spin_limit)
{
	if (++(*spins) > spin_limit) {
		/* Zihintpause encoding (FENCE W, 0), architectural NOP if absent. */
		__asm__ volatile(".insn 0x0100000f" ::: "memory");
	} else {
		__asm__ volatile("" ::: "memory");
	}
}

void zllm_cpu_prefetch_l2(const void *addr)
{
	__builtin_prefetch(addr, 0, 2);
}

void zllm_cpu_rope_apply(float *vecs, const float *cos_tab, const float *sin_tab,
			 uint32_t n_heads, uint32_t head_dim)
{
#if defined(CONFIG_ZLLM_RISCV_RVV)
	if (zllm_riscv_rvv_enter()) {
		zllm_rvv_rope_apply(vecs, cos_tab, sin_tab, n_heads, head_dim);
		return;
	}
#endif
	uint32_t half = head_dim / 2U;

	for (uint32_t h = 0U; h < n_heads; ++h) {
		float *v0 = vecs + (size_t)h * head_dim;
		float *v1 = v0 + half;

		for (uint32_t i = 0U; i < half; ++i) {
			float x0 = v0[i];
			float x1 = v1[i];
			float c = cos_tab[i];
			float s = sin_tab[i];

			v0[i] = x0 * c - x1 * s;
			v1[i] = x1 * c + x0 * s;
		}
	}
}

void zllm_cpu_softmax_inplace(float *x, uint32_t n)
{
	if (n == 0U) {
		return;
	}
#if defined(CONFIG_ZLLM_RISCV_RVV)
	if (zllm_riscv_rvv_enter()) {
		zllm_rvv_softmax_inplace(x, n);
		return;
	}
#endif
	float maxv = x[0];

	for (uint32_t i = 1U; i < n; ++i) {
		if (x[i] > maxv) {
			maxv = x[i];
		}
	}
	float sum = 0.0f;

	for (uint32_t i = 0U; i < n; ++i) {
		float e = expf(x[i] - maxv);

		x[i] = e;
		sum += e;
	}
	float inv = 1.0f / sum;

	for (uint32_t i = 0U; i < n; ++i) {
		x[i] *= inv;
	}
}

void zllm_cpu_silu_mul_to(float *dst, const float *gate, const float *up, uint32_t n)
{
#if defined(CONFIG_ZLLM_RISCV_RVV)
	if (zllm_riscv_rvv_enter()) {
		zllm_rvv_silu_mul_to(dst, gate, up, n);
		return;
	}
#endif
	for (uint32_t i = 0U; i < n; ++i) {
		float g = gate[i];
		float sig = 1.0f / (1.0f + expf(-g));

		dst[i] = (g * sig) * up[i];
	}
}

void zllm_cpu_relu2_glu_to(float *dst, const float *gate, const float *up, uint32_t n)
{
#if defined(CONFIG_ZLLM_RISCV_RVV)
	if (zllm_riscv_rvv_enter()) {
		zllm_rvv_relu2_glu_to(dst, gate, up, n);
		return;
	}
#endif
	for (uint32_t i = 0U; i < n; ++i) {
		float g = (gate[i] > 0.0f) ? gate[i] : 0.0f;

		dst[i] = (g * g) * up[i];
	}
}

void zllm_cpu_rmsnorm_scale_f32(float *out, const float *x, const float *w,
				float scale, bool add_one, uint32_t n)
{
#if defined(CONFIG_ZLLM_RISCV_RVV)
	if (zllm_riscv_rvv_enter()) {
		zllm_rvv_rmsnorm_scale_f32(out, x, w, scale, add_one, n);
		return;
	}
#endif
	if (!w) {
		for (uint32_t i = 0U; i < n; ++i) {
			out[i] = x[i] * scale;
		}
		return;
	}
	if (add_one) {
		for (uint32_t i = 0U; i < n; ++i) {
			out[i] = x[i] * scale * (1.0f + w[i]);
		}
		return;
	}
	for (uint32_t i = 0U; i < n; ++i) {
		out[i] = x[i] * scale * w[i];
	}
}

void zllm_cpu_axpy_f32(float *dst, const float *src, float alpha, uint32_t n)
{
#if defined(CONFIG_ZLLM_RISCV_RVV)
	if (zllm_riscv_rvv_enter()) {
		zllm_rvv_axpy_f32(dst, src, alpha, n);
		return;
	}
#endif
	for (uint32_t i = 0U; i < n; ++i) {
		dst[i] += alpha * src[i];
	}
}

/*
 * RVV native 4x128 Q8_0 v2 tile layout (544 bytes per quad):
 *   bytes 0..511   : 4 blocks x 4 rows x 32 contiguous int8 weights
 *   bytes 512..543 : 4 blocks x 4 rows x 2 byte FP16 scales
 * Preserves the exact 544 byte tile stride and 4 row grouping used by transformer.c.
 */
void zllm_cpu_pack_q8_v2_tile(uint8_t *dst, const uint8_t *const rows[4], uint64_t k)
{
	uint64_t quads = k / 128ULL;

	for (uint64_t q = 0ULL; q < quads; ++q) {
		uint8_t *tile = dst + q * 544ULL;
		uint8_t *sp = tile + 512ULL;

		for (uint64_t blk = 0ULL; blk < 4ULL; ++blk) {
			uint64_t qoff = q * 128ULL + blk * 32ULL;
			uint64_t soff = k + (q * 4ULL + blk) * 2ULL;

			for (uint32_t row = 0U; row < 4U; ++row) {
				memcpy(tile + (blk * 4ULL + row) * 32ULL,
				       rows[row] + qoff, 32U);
				memcpy(sp + blk * 8ULL + row * 2ULL,
				       rows[row] + soff, 2U);
			}
		}
	}
}

void zllm_cpu_interleave_pair_4x2(float *out, const float even[4], const float odd[4])
{
	out[0] = even[0];
	out[1] = odd[0];
	out[2] = even[1];
	out[3] = odd[1];
	out[4] = even[2];
	out[5] = odd[2];
	out[6] = even[3];
	out[7] = odd[3];
}

uint32_t zllm_cpu_max_logit_range(const float *logits, uint32_t first,
				  uint32_t end, uint32_t best)
{
	if (first >= end) {
		return best;
	}
#if defined(CONFIG_ZLLM_RISCV_RVV)
	if (zllm_riscv_rvv_enter()) {
		return zllm_rvv_max_logit_range(logits, first, end, best);
	}
#endif
	uint32_t idx = (best == UINT32_MAX) ? first : best;
	float best_val = logits[idx];
	uint32_t start = (best == UINT32_MAX) ? (first + 1U) : first;

	for (uint32_t i = start; i < end; ++i) {
		if (logits[i] > best_val) {
			best_val = logits[i];
			idx = i;
		}
	}
	return idx;
}

float zllm_cpu_dot_f32(const float *a, const float *b, uint32_t n)
{
#if defined(CONFIG_ZLLM_RISCV_RVV)
	if (zllm_riscv_rvv_enter()) {
		return zllm_rvv_dot_f32(a, b, n);
	}
#endif
	float acc = 0.0f;

	for (uint32_t i = 0U; i < n; ++i) {
		acc += a[i] * b[i];
	}
	return acc;
}

float zllm_cpu_dot_i8_f32_32(const int8_t *q8, const float *x)
{
#if defined(CONFIG_ZLLM_RISCV_RVV)
	if (zllm_riscv_rvv_enter()) {
		return zllm_rvv_dot_i8_f32_32(q8, x);
	}
#endif
	float acc = 0.0f;

	for (uint32_t i = 0U; i < 32U; ++i) {
		acc += (float)q8[i] * x[i];
	}
	return acc;
}

double zllm_cpu_sum_sq_f32(const float *x, uint32_t n)
{
#if defined(CONFIG_ZLLM_RISCV_RVV)
	if (zllm_riscv_rvv_enter()) {
		return zllm_rvv_sum_sq_f32(x, n);
	}
#endif
	double ss = 0.0;

	for (uint32_t i = 0U; i < n; ++i) {
		double v = (double)x[i];

		ss += v * v;
	}
	return ss;
}

void zllm_cpu_fwht_butterfly_f32(float *buf, uint32_t n, float norm)
{
#if defined(CONFIG_ZLLM_RISCV_RVV)
	if (zllm_riscv_rvv_enter()) {
		zllm_rvv_fwht_butterfly_f32(buf, n, norm);
		return;
	}
#endif
	for (uint32_t h = 1U; h < n; h <<= 1) {
		uint32_t step = h << 1;

		for (uint32_t i = 0U; i < n; i += step) {
			for (uint32_t j = 0U; j < h; ++j) {
				float u = buf[i + j];
				float v = buf[i + j + h];

				buf[i + j] = u + v;
				buf[i + j + h] = u - v;
			}
		}
	}
	for (uint32_t i = 0U; i < n; ++i) {
		buf[i] *= norm;
	}
}

void zllm_cpu_quantize_q8_32(const float *x, int8_t *xq, float *xs, float *xsum, uint32_t k)
{
#if defined(CONFIG_ZLLM_RISCV_RVV)
	if (zllm_riscv_rvv_enter()) {
		zllm_rvv_quantize_q8_32(x, xq, xs, xsum, k);
		return;
	}
#endif
	uint32_t nb = k / 32U;

	for (uint32_t b = 0U; b < nb; ++b) {
		const float *xb = x + (size_t)b * 32U;
		float amax = 0.0f;
		float fsum = 0.0f;

		for (uint32_t j = 0U; j < 32U; ++j) {
			float v = xb[j];
			float a = fabsf(v);

			if (a > amax) {
				amax = a;
			}
			fsum += v;
		}
		float scale = amax * (1.0f / 127.0f);
		float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;

		xs[b] = scale;
		if (xsum) {
			xsum[b] = fsum;
		}
		int8_t *qb = xq + (size_t)b * 32U;

		for (uint32_t j = 0U; j < 32U; ++j) {
			qb[j] = (int8_t)rv_round_rne_clamp_i8(xb[j] * inv);
		}
	}
}

float zllm_cpu_dot_q8_0_q8(const void *row, const int8_t *xq, const float *xs, uint32_t k)
{
#if defined(CONFIG_ZLLM_RISCV_RVV)
	if (zllm_riscv_rvv_enter()) {
		return zllm_rvv_dot_q8_0_q8(row, xq, xs, k);
	}
#endif
	const uint8_t *p = (const uint8_t *)row;
	uint32_t nb = k / 32U;
	float sum = 0.0f;

	for (uint32_t b = 0U; b < nb; ++b) {
		const uint8_t *bp = p + (size_t)b * 34U;
		float d = zllm_f16_to_f32(rd_u16_le(bp));
		const int8_t *w = (const int8_t *)(bp + 2U);
		const int8_t *x = xq + (size_t)b * 32U;
		int32_t dot = 0;

		for (uint32_t j = 0U; j < 32U; ++j) {
			dot += (int32_t)w[j] * (int32_t)x[j];
		}
		sum += (float)dot * (d * xs[b]);
	}
	return sum;
}

float zllm_cpu_dot_asmbin_q8_v2_q8(const void *row, const int8_t *xq, const float *xs, uint32_t k)
{
#if defined(CONFIG_ZLLM_RISCV_RVV)
	if (zllm_riscv_rvv_enter()) {
		return zllm_rvv_dot_asmbin_q8_v2_q8(row, xq, xs, k);
	}
#endif
	const int8_t *qs = (const int8_t *)row;
	const uint8_t *sc = (const uint8_t *)row + k;
	uint32_t nb = k / 32U;
	float sum = 0.0f;

	for (uint32_t b = 0U; b < nb; ++b) {
		float d = zllm_f16_to_f32(rd_u16_le(sc + (size_t)b * 2U));
		const int8_t *w = qs + (size_t)b * 32U;
		const int8_t *x = xq + (size_t)b * 32U;
		int32_t dot = 0;

		for (uint32_t j = 0U; j < 32U; ++j) {
			dot += (int32_t)w[j] * (int32_t)x[j];
		}
		sum += (float)dot * (d * xs[b]);
	}
	return sum;
}

float zllm_cpu_dot_asmbin_q8_v1_q8(const void *row, const int8_t *xq, const float *xs, uint32_t k)
{
#if defined(CONFIG_ZLLM_RISCV_RVV)
	if (zllm_riscv_rvv_enter()) {
		return zllm_rvv_dot_asmbin_q8_v1_q8(row, xq, xs, k);
	}
#endif
	const int8_t *qs = (const int8_t *)row;
	const uint8_t *sc = (const uint8_t *)row + k;
	uint32_t nb = k / 32U;
	float sum = 0.0f;

	for (uint32_t b = 0U; b < nb; ++b) {
		float d;

		memcpy(&d, sc + (size_t)b * 4U, sizeof(d));
		const int8_t *w = qs + (size_t)b * 32U;
		const int8_t *x = xq + (size_t)b * 32U;
		int32_t dot = 0;

		for (uint32_t j = 0U; j < 32U; ++j) {
			dot += (int32_t)w[j] * (int32_t)x[j];
		}
		sum += (float)dot * (d * xs[b]);
	}
	return sum;
}

float zllm_cpu_dot_q4_0_q8(const void *row, const int8_t *xq, const float *xs, uint32_t k)
{
#if defined(CONFIG_ZLLM_RISCV_RVV)
	if (zllm_riscv_rvv_enter()) {
		return zllm_rvv_dot_q4_0_q8(row, xq, xs, k);
	}
#endif
	const uint8_t *p = (const uint8_t *)row;
	uint32_t nb = k / 32U;
	float sum = 0.0f;

	for (uint32_t b = 0U; b < nb; ++b) {
		const uint8_t *bp = p + (size_t)b * 18U;
		float d = zllm_f16_to_f32(rd_u16_le(bp));
		const uint8_t *q = bp + 2U;
		const int8_t *x = xq + (size_t)b * 32U;
		int32_t dot = 0;

		for (uint32_t j = 0U; j < 16U; ++j) {
			int32_t w0 = (int32_t)(q[j] & 0x0fU) - 8;
			int32_t w1 = (int32_t)(q[j] >> 4) - 8;

			dot += w0 * (int32_t)x[j] + w1 * (int32_t)x[j + 16U];
		}
		sum += (float)dot * (d * xs[b]);
	}
	return sum;
}

float zllm_cpu_dot_asmbin_q4_v4_q8(const void *row, const int8_t *xq, const float *xs, uint32_t k)
{
#if defined(CONFIG_ZLLM_RISCV_RVV)
	if (zllm_riscv_rvv_enter()) {
		return zllm_rvv_dot_asmbin_q4_v4_q8(row, xq, xs, k);
	}
#endif
	const uint8_t *packed = (const uint8_t *)row;
	const uint8_t *scales = packed + (k / 2U);
	uint32_t ng = k / 64U;
	float sum = 0.0f;

	for (uint32_t g = 0U; g < ng; ++g) {
		float d0 = zllm_f16_to_f32(rd_u16_le(scales + (size_t)(2U * g) * 2U));
		float d1 = zllm_f16_to_f32(rd_u16_le(scales + (size_t)(2U * g + 1U) * 2U));
		const uint8_t *gp = packed + (size_t)g * 32U;
		const int8_t *x0 = xq + (size_t)g * 64U;
		const int8_t *x1 = x0 + 32U;
		int32_t dot0 = 0;
		int32_t dot1 = 0;

		for (uint32_t j = 0U; j < 32U; ++j) {
			dot0 += ((int32_t)(gp[j] & 0x0fU) - 8) * (int32_t)x0[j];
			dot1 += ((int32_t)(gp[j] >> 4) - 8) * (int32_t)x1[j];
		}
		sum += (float)dot0 * (d0 * xs[2U * g]) + (float)dot1 * (d1 * xs[2U * g + 1U]);
	}
	return sum;
}

float zllm_cpu_dot_q4_k_q8(const void *row, const int8_t *xq, const float *xs,
			   const float *xsum, uint32_t k)
{
#if defined(CONFIG_ZLLM_RISCV_RVV)
	if (zllm_riscv_rvv_enter()) {
		return zllm_rvv_dot_q4_k_q8(row, xq, xs, xsum, k);
	}
#endif
	const uint8_t *p = (const uint8_t *)row;
	uint32_t nsb = k / 256U;
	float sum = 0.0f;

	for (uint32_t sb = 0U; sb < nsb; ++sb) {
		const uint8_t *bp = p + (size_t)sb * 144U;
		float d = zllm_f16_to_f32(rd_u16_le(bp));
		float dmin = zllm_f16_to_f32(rd_u16_le(bp + 2U));
		const uint8_t *scales = bp + 4U;
		const uint8_t *qs = bp + 16U;

		for (uint32_t chunk = 0U; chunk < 4U; ++chunk) {
			uint8_t sc0, mn0, sc1, mn1;

			unpack_k4_scale_min(2U * chunk, scales, &sc0, &mn0);
			unpack_k4_scale_min(2U * chunk + 1U, scales, &sc1, &mn1);
			uint32_t b0 = sb * 8U + 2U * chunk;
			uint32_t b1 = b0 + 1U;
			const uint8_t *q = qs + (size_t)chunk * 32U;
			const int8_t *x0 = xq + (size_t)b0 * 32U;
			const int8_t *x1 = x0 + 32U;
			int32_t dot0 = 0;
			int32_t dot1 = 0;

			for (uint32_t j = 0U; j < 32U; ++j) {
				dot0 += (int32_t)(q[j] & 0x0fU) * (int32_t)x0[j];
				dot1 += (int32_t)(q[j] >> 4) * (int32_t)x1[j];
			}
			sum += (d * (float)sc0 * xs[b0]) * (float)dot0 -
			       (dmin * (float)mn0) * xsum[b0] +
			       (d * (float)sc1 * xs[b1]) * (float)dot1 -
			       (dmin * (float)mn1) * xsum[b1];
		}
	}
	return sum;
}

float zllm_cpu_dot_v4_q4k_q8(const void *row, const int8_t *xq, const float *xs,
			     const float *xsum, uint32_t k)
{
#if defined(CONFIG_ZLLM_RISCV_RVV)
	if (zllm_riscv_rvv_enter()) {
		return zllm_rvv_dot_v4_q4k_q8(row, xq, xs, xsum, k);
	}
#endif
	const uint8_t *packed = (const uint8_t *)row;
	const uint8_t *hdrs = packed + (k / 2U);
	uint32_t nsb = k / 256U;
	float sum = 0.0f;

	for (uint32_t sb = 0U; sb < nsb; ++sb) {
		const uint8_t *h = hdrs + (size_t)sb * 16U;
		float d = zllm_f16_to_f32(rd_u16_le(h));
		float dm = zllm_f16_to_f32(rd_u16_le(h + 2U));
		uint32_t hb = rd_u32_le(h + 12U);

		for (uint32_t chunk = 0U; chunk < 4U; ++chunk) {
			uint32_t i0 = 2U * chunk;
			uint32_t i1 = i0 + 1U;
			uint32_t sc0 = (uint32_t)(h[4U + i0] & 0x0fU) |
				       (((hb >> (2U * i0)) & 3U) << 4);
			uint32_t mn0 = (uint32_t)(h[4U + i0] >> 4) |
				       (((hb >> (16U + 2U * i0)) & 3U) << 4);
			uint32_t sc1 = (uint32_t)(h[4U + i1] & 0x0fU) |
				       (((hb >> (2U * i1)) & 3U) << 4);
			uint32_t mn1 = (uint32_t)(h[4U + i1] >> 4) |
				       (((hb >> (16U + 2U * i1)) & 3U) << 4);
			uint32_t b0 = sb * 8U + i0;
			uint32_t b1 = sb * 8U + i1;
			const uint8_t *gp = packed + ((size_t)sb * 4U + chunk) * 32U;
			const int8_t *x0 = xq + (size_t)b0 * 32U;
			const int8_t *x1 = x0 + 32U;
			int32_t dot0 = 0;
			int32_t dot1 = 0;

			for (uint32_t j = 0U; j < 32U; ++j) {
				dot0 += (int32_t)(gp[j] & 0x0fU) * (int32_t)x0[j];
				dot1 += (int32_t)(gp[j] >> 4) * (int32_t)x1[j];
			}
			sum += (d * (float)sc0 * xs[b0]) * (float)dot0 -
			       (dm * (float)mn0) * xsum[b0] +
			       (d * (float)sc1 * xs[b1]) * (float)dot1 -
			       (dm * (float)mn1) * xsum[b1];
		}
	}
	return sum;
}

float zllm_cpu_dot_q6_k_q8(const void *row, const int8_t *xq, const float *xs, uint32_t k)
{
#if defined(CONFIG_ZLLM_RISCV_RVV)
	if (zllm_riscv_rvv_enter()) {
		return zllm_rvv_dot_q6_k_q8(row, xq, xs, k);
	}
#endif
	const uint8_t *p = (const uint8_t *)row;
	uint32_t nsb = k / 256U;
	float sum = 0.0f;

	for (uint32_t sb = 0U; sb < nsb; ++sb) {
		const uint8_t *bp = p + (size_t)sb * 210U;
		const uint8_t *ql = bp;
		const uint8_t *qh = bp + 128U;
		const int8_t *sc = (const int8_t *)(bp + 192U);
		float d = zllm_f16_to_f32(rd_u16_le(bp + 208U));

		for (uint32_t half = 0U; half < 2U; ++half) {
			const uint8_t *qlh = ql + (size_t)half * 64U;
			const uint8_t *qhh = qh + (size_t)half * 32U;
			const int8_t *sch = sc + (size_t)half * 8U;
			uint32_t hb = sb * 8U + half * 4U;

			for (uint32_t is = 0U; is < 2U; ++is) {
				uint32_t off = is * 16U;
				const int8_t *xb = xq + (size_t)hb * 32U + off;
				int32_t d1 = 0, d2 = 0, d3 = 0, d4 = 0;

				for (uint32_t j = 0U; j < 16U; ++j) {
					uint32_t l = off + j;
					int32_t w1 = (int32_t)((qlh[l] & 0x0fU) |
							       (((qhh[l] >> 0) & 3U) << 4)) - 32;
					int32_t w2 = (int32_t)((qlh[l + 32U] & 0x0fU) |
							       (((qhh[l] >> 2) & 3U) << 4)) - 32;
					int32_t w3 = (int32_t)((qlh[l] >> 4) |
							       (((qhh[l] >> 4) & 3U) << 4)) - 32;
					int32_t w4 = (int32_t)((qlh[l + 32U] >> 4) |
							       (((qhh[l] >> 6) & 3U) << 4)) - 32;

					d1 += w1 * (int32_t)xb[j];
					d2 += w2 * (int32_t)xb[j + 32U];
					d3 += w3 * (int32_t)xb[j + 64U];
					d4 += w4 * (int32_t)xb[j + 96U];
				}
				sum += d * ((float)sch[is + 0U] * xs[hb + 0U] * (float)d1 +
					    (float)sch[is + 2U] * xs[hb + 1U] * (float)d2 +
					    (float)sch[is + 4U] * xs[hb + 2U] * (float)d3 +
					    (float)sch[is + 6U] * xs[hb + 3U] * (float)d4);
			}
		}
	}
	return sum;
}

float zllm_cpu_dot_tq2_0_q8(const void *row, const int8_t *xq, const float *xs, uint32_t k)
{
#if defined(CONFIG_ZLLM_RISCV_RVV)
	if (zllm_riscv_rvv_enter()) {
		return zllm_rvv_dot_tq2_0_q8(row, xq, xs, k);
	}
#endif
	const uint8_t *p = (const uint8_t *)row;
	uint32_t nsb = k / 256U;
	float sum = 0.0f;

	for (uint32_t sb = 0U; sb < nsb; ++sb) {
		const uint8_t *bp = p + (size_t)sb * 66U;
		float d = zllm_f16_to_f32(rd_u16_le(bp + 64U));

		for (uint32_t half = 0U; half < 2U; ++half) {
			const uint8_t *q = bp + (size_t)half * 32U;
			uint32_t hb = sb * 8U + half * 4U;

			for (uint32_t l = 0U; l < 4U; ++l) {
				uint32_t sh = 2U * l;
				const int8_t *x = xq + (size_t)(hb + l) * 32U;
				int32_t dot = 0;

				for (uint32_t j = 0U; j < 32U; ++j) {
					int32_t t = (int32_t)((q[j] >> sh) & 3U) - 1;

					dot += t * (int32_t)x[j];
				}
				sum += (float)dot * (d * xs[hb + l]);
			}
		}
	}
	return sum;
}

float zllm_cpu_dot_q1_0_f32(const void *row, const float *x, uint32_t k)
{
#if defined(CONFIG_ZLLM_RISCV_RVV)
	if (zllm_riscv_rvv_enter()) {
		return zllm_rvv_dot_q1_0_f32(row, x, k);
	}
#endif
	const uint8_t *p = (const uint8_t *)row;
	uint32_t nb = k / 128U;
	float sum = 0.0f;

	for (uint32_t b = 0U; b < nb; ++b) {
		const uint8_t *bp = p + (size_t)b * 18U;
		float d = zllm_f16_to_f32(rd_u16_le(bp));
		const uint8_t *bits = bp + 2U;
		const float *xb = x + (size_t)b * 128U;
		float acc = 0.0f;

		for (uint32_t bi = 0U; bi < 16U; ++bi) {
			uint8_t mask = bits[bi];

			for (uint32_t bit = 0U; bit < 8U; ++bit) {
				float xv = xb[(size_t)bi * 8U + bit];

				acc += ((mask >> bit) & 1U) ? xv : -xv;
			}
		}
		sum += d * acc;
	}
	return sum;
}

float zllm_cpu_dot_f16_f32(const void *row, const float *x, uint32_t k)
{
#if defined(CONFIG_ZLLM_RISCV_RVV)
	if (zllm_riscv_rvv_enter()) {
		return zllm_rvv_dot_f16_f32(row, x, k);
	}
#endif
	const uint16_t *hp = (const uint16_t *)row;
	float sum = 0.0f;

	for (uint32_t i = 0U; i < k; ++i) {
		sum += zllm_f16_to_f32(hp[i]) * x[i];
	}
	return sum;
}

float zllm_cpu_dot_bf16_f32(const void *row, const float *x, uint32_t k)
{
#if defined(CONFIG_ZLLM_RISCV_RVV)
	if (zllm_riscv_rvv_enter()) {
		return zllm_rvv_dot_bf16_f32(row, x, k);
	}
#endif
	const uint16_t *bp = (const uint16_t *)row;
	float sum = 0.0f;

	for (uint32_t i = 0U; i < k; ++i) {
		sum += zllm_bf16_to_f32(bp[i]) * x[i];
	}
	return sum;
}

void zllm_cpu_deltanet_pass1(float *s_state, const float *k, float decay,
			     float *kv_out, uint32_t k_dim, uint32_t v_dim)
{
#if defined(CONFIG_ZLLM_RISCV_RVV)
	if (zllm_riscv_rvv_enter()) {
		zllm_rvv_deltanet_pass1(s_state, k, decay, kv_out, k_dim, v_dim);
		return;
	}
#endif
	memset(kv_out, 0, (size_t)v_dim * sizeof(float));
	for (uint32_t i = 0U; i < k_dim; ++i) {
		float *srow = s_state + (size_t)i * v_dim;
		float ki = k[i];

		for (uint32_t j = 0U; j < v_dim; ++j) {
			float sv = srow[j] * decay;

			srow[j] = sv;
			kv_out[j] += sv * ki;
		}
	}
}

void zllm_cpu_deltanet_pass2(float *s_state, const float *k, const float *delta,
			     const float *q, float *o_out, uint32_t k_dim, uint32_t v_dim)
{
#if defined(CONFIG_ZLLM_RISCV_RVV)
	if (zllm_riscv_rvv_enter()) {
		zllm_rvv_deltanet_pass2(s_state, k, delta, q, o_out, k_dim, v_dim);
		return;
	}
#endif
	memset(o_out, 0, (size_t)v_dim * sizeof(float));
	for (uint32_t i = 0U; i < k_dim; ++i) {
		float *srow = s_state + (size_t)i * v_dim;
		float ki = k[i];
		float qi = q[i];

		for (uint32_t j = 0U; j < v_dim; ++j) {
			float sv = srow[j] + ki * delta[j];

			srow[j] = sv;
			o_out[j] += sv * qi;
		}
	}
}

void zllm_cpu_sgemm_rows_nn(const float *A, const float *B, float *C,
			    uint32_t m0, uint32_t m1, uint32_t N, uint32_t K,
			    bool beta_one)
{
#if defined(CONFIG_ZLLM_RISCV_RVV)
	if (zllm_riscv_rvv_enter()) {
		zllm_rvv_sgemm_rows_nn(A, B, C, m0, m1, N, K, beta_one);
		return;
	}
#endif
	for (uint32_t i = m0; i < m1; ++i) {
		const float *arow = A + (size_t)i * K;
		float *crow = C + (size_t)i * N;

		if (!beta_one) {
			memset(crow, 0, (size_t)N * sizeof(float));
		}
		for (uint32_t k = 0U; k < K; ++k) {
			float av = arow[k];
			const float *brow = B + (size_t)k * N;

			for (uint32_t j = 0U; j < N; ++j) {
				crow[j] += av * brow[j];
			}
		}
	}
}

void zllm_cpu_sgemm_rows_nt(const float *A, const float *B, float *C,
			    uint32_t m0, uint32_t m1, uint32_t N, uint32_t K,
			    bool beta_one)
{
#if defined(CONFIG_ZLLM_RISCV_RVV)
	if (zllm_riscv_rvv_enter()) {
		zllm_rvv_sgemm_rows_nt(A, B, C, m0, m1, N, K, beta_one);
		return;
	}
#endif
	for (uint32_t i = m0; i < m1; ++i) {
		const float *arow = A + (size_t)i * K;
		float *crow = C + (size_t)i * N;

		for (uint32_t j = 0U; j < N; ++j) {
			const float *brow = B + (size_t)j * K;
			float acc = 0.0f;

			for (uint32_t k = 0U; k < K; ++k) {
				acc += arow[k] * brow[k];
			}
			crow[j] = beta_one ? (crow[j] + acc) : acc;
		}
	}
}

void zllm_cpu_sgemm_rows_tn(const float *A, const float *B, float *C,
			    uint32_t m0, uint32_t m1, uint32_t M, uint32_t N, uint32_t K,
			    bool beta_one)
{
#if defined(CONFIG_ZLLM_RISCV_RVV)
	if (zllm_riscv_rvv_enter()) {
		zllm_rvv_sgemm_rows_tn(A, B, C, m0, m1, M, N, K, beta_one);
		return;
	}
#endif
	for (uint32_t i = m0; i < m1; ++i) {
		float *crow = C + (size_t)i * N;

		if (!beta_one) {
			memset(crow, 0, (size_t)N * sizeof(float));
		}
		for (uint32_t k = 0U; k < K; ++k) {
			float av = A[(size_t)k * M + i];
			const float *brow = B + (size_t)k * N;

			for (uint32_t j = 0U; j < N; ++j) {
				crow[j] += av * brow[j];
			}
		}
	}
}
