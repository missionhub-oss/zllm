/*
 * Copyright (c) 2026 Process Mission
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#include "rvv_kernels.h"

#include <math.h>
#include <riscv_vector.h>
#include <string.h>

static inline float rv_f16_le(const uint8_t *p)
{
	_Float16 h;

	memcpy(&h, p, sizeof(h));
	return (float)h;
}

static inline float rv_f32_le(const uint8_t *p)
{
	float v;

	memcpy(&v, p, sizeof(v));
	return v;
}

static inline int32_t rvv_dot_s8_32(const int8_t *w, const int8_t *x)
{
	vint32m1_t vsum = __riscv_vmv_s_x_i32m1(0, 1);

	for (size_t i = 0U; i < 32U;) {
		size_t vl = __riscv_vsetvl_e8m2(32U - i);
		vint8m2_t vw = __riscv_vle8_v_i8m2(w + i, vl);
		vint8m2_t vx = __riscv_vle8_v_i8m2(x + i, vl);

		vsum = __riscv_vwredsum_vs_i16m4_i32m1(
			__riscv_vwmul_vv_i16m4(vw, vx, vl), vsum, vl);
		i += vl;
	}
	return __riscv_vmv_x_s_i32m1_i32(vsum);
}

void zllm_rvv_quantize_x_q8_0(const float *x, int8_t *xq, float *xs, uint64_t K)
{
	zllm_rvv_quantize_q8_32(x, xq, xs, NULL, (uint32_t)K);
}

void zllm_rvv_dequant_row_q8_0(const void *row_ptr, float *out, uint64_t K, uint32_t is_fp16)
{
	const int8_t *qs = (const int8_t *)row_ptr;
	const uint8_t *sc = (const uint8_t *)row_ptr + K;
	uint64_t nb = K / 32ULL;

	for (uint64_t b = 0ULL; b < nb; ++b) {
		float d = is_fp16 ? rv_f16_le(sc + b * 2ULL) : rv_f32_le(sc + b * 4ULL);
		const int8_t *qb = qs + b * 32ULL;
		float *ob = out + b * 32ULL;

		for (uint32_t j = 0U; j < 32U;) {
			size_t vl = __riscv_vsetvl_e32m4(32U - j);
			vint8m1_t vq = __riscv_vle8_v_i8m1(qb + j, vl);
			vfloat32m4_t vf = __riscv_vfcvt_f_x_v_f32m4(
				__riscv_vsext_vf4_i32m4(vq, vl), vl);

			__riscv_vse32_v_f32m4(ob + j, __riscv_vfmul_vf_f32m4(vf, d, vl), vl);
			j += (uint32_t)vl;
		}
	}
}

void zllm_rvv_matmul_q8_0_v2_range(const void *W, const int8_t *xq, const float *xs,
				   float *out, uint64_t K, uint64_t r0, uint64_t r1)
{
	const uint64_t nb = K / 32ULL;
	const uint64_t stride = K + nb * 2ULL;
	const uint8_t *base = (const uint8_t *)W;

	for (uint64_t r = r0; r < r1; ++r) {
		const int8_t *qs = (const int8_t *)(base + r * stride);
		const uint8_t *sc = base + r * stride + K;
		float acc = 0.0f;

		for (uint64_t b = 0ULL; b < nb; ++b) {
			float wd = rv_f16_le(sc + b * 2ULL);
			int32_t isum = rvv_dot_s8_32(qs + b * 32ULL, xq + b * 32ULL);

			acc += (float)isum * (wd * xs[b]);
		}
		out[r] = acc;
	}
}

void zllm_rvv_matmul_q8_0_v1_range(const void *W, const int8_t *xq, const float *xs,
				   float *out, uint64_t K, uint64_t r0, uint64_t r1)
{
	const uint64_t nb = K / 32ULL;
	const uint64_t stride = K + nb * 4ULL;
	const uint8_t *base = (const uint8_t *)W;

	for (uint64_t r = r0; r < r1; ++r) {
		const int8_t *qs = (const int8_t *)(base + r * stride);
		const uint8_t *sc = base + r * stride + K;
		float acc = 0.0f;

		for (uint64_t b = 0ULL; b < nb; ++b) {
			float wd = rv_f32_le(sc + b * 4ULL);
			int32_t isum = rvv_dot_s8_32(qs + b * 32ULL, xq + b * 32ULL);

			acc += (float)isum * (wd * xs[b]);
		}
		out[r] = acc;
	}
}

/*
 * RVV native 4 row packed Q8_0 v2 matmul: loads one 32 byte activation block
 * and reuses it across four contiguous 32 byte weight rows with minimal vsetvli.
 */
void zllm_rvv_matmul_q8_0_v2_packed(const void *W, const int8_t *xq, const float *xs,
				    float *out, uint64_t K, uint64_t r0, uint64_t r1)
{
	const uint64_t stride = K + (K / 16ULL);
	const uint64_t quads = K / 128ULL;
	const uint8_t *base = (const uint8_t *)W;
	const vint32m1_t vzero = __riscv_vmv_s_x_i32m1(0, 1);

	for (uint64_t r = r0; r < r1; r += 4ULL) {
		const uint8_t *tile = base + r * stride;
		float acc0 = 0.0f, acc1 = 0.0f, acc2 = 0.0f, acc3 = 0.0f;

		for (uint64_t q = 0ULL; q < quads; ++q) {
			const uint8_t *qp = tile + q * 544ULL;
			const uint8_t *sp = qp + 512ULL;

			for (uint64_t blk = 0ULL; blk < 4ULL; ++blk) {
				const int8_t *ax = xq + q * 128ULL + blk * 32ULL;
				const int8_t *w0 = (const int8_t *)(qp + blk * 128ULL);
				const int8_t *w1 = w0 + 32U;
				const int8_t *w2 = w0 + 64U;
				const int8_t *w3 = w0 + 96U;
				vint32m1_t s0 = vzero, s1 = vzero, s2 = vzero, s3 = vzero;

				for (size_t i = 0U; i < 32U;) {
					size_t vl = __riscv_vsetvl_e8m2(32U - i);
					vint8m2_t vx = __riscv_vle8_v_i8m2(ax + i, vl);
					vint16m4_t p0 = __riscv_vwmul_vv_i16m4(
						__riscv_vle8_v_i8m2(w0 + i, vl), vx, vl);
					vint16m4_t p1 = __riscv_vwmul_vv_i16m4(
						__riscv_vle8_v_i8m2(w1 + i, vl), vx, vl);
					vint16m4_t p2 = __riscv_vwmul_vv_i16m4(
						__riscv_vle8_v_i8m2(w2 + i, vl), vx, vl);
					vint16m4_t p3 = __riscv_vwmul_vv_i16m4(
						__riscv_vle8_v_i8m2(w3 + i, vl), vx, vl);

					s0 = __riscv_vwredsum_vs_i16m4_i32m1(p0, s0, vl);
					s1 = __riscv_vwredsum_vs_i16m4_i32m1(p1, s1, vl);
					s2 = __riscv_vwredsum_vs_i16m4_i32m1(p2, s2, vl);
					s3 = __riscv_vwredsum_vs_i16m4_i32m1(p3, s3, vl);
					i += vl;
				}
				float xd = xs[q * 4ULL + blk];
				const uint8_t *sb = sp + blk * 8ULL;

				acc0 += (float)__riscv_vmv_x_s_i32m1_i32(s0) * (rv_f16_le(sb + 0U) * xd);
				acc1 += (float)__riscv_vmv_x_s_i32m1_i32(s1) * (rv_f16_le(sb + 2U) * xd);
				acc2 += (float)__riscv_vmv_x_s_i32m1_i32(s2) * (rv_f16_le(sb + 4U) * xd);
				acc3 += (float)__riscv_vmv_x_s_i32m1_i32(s3) * (rv_f16_le(sb + 6U) * xd);
			}
		}
		out[r] = acc0;
		if (r + 1ULL < r1) {
			out[r + 1ULL] = acc1;
		}
		if (r + 2ULL < r1) {
			out[r + 2ULL] = acc2;
		}
		if (r + 3ULL < r1) {
			out[r + 3ULL] = acc3;
		}
	}
}

/*
 * 4 token batched RVV packed Q8_0 v2 matmul: loads four weight rows once per block
 * and reuses them across all four tokens (4x4 tile).
 */
void zllm_rvv_matmul_q8_0_packed_b4(const void *W, const int8_t *xq, const float *xs4,
				    float *out, uint64_t K, uint64_t r0, uint64_t r1, uint64_t ldo)
{
	const uint64_t stride = K + (K / 16ULL);
	const uint64_t quads = K / 128ULL;
	const uint8_t *base = (const uint8_t *)W;
	const vint32m1_t vzero = __riscv_vmv_s_x_i32m1(0, 1);

	for (uint64_t r = r0; r < r1; r += 4ULL) {
		const uint8_t *tile = base + r * stride;
		float acc[4][4];

		memset(acc, 0, sizeof(acc));
		for (uint64_t q = 0ULL; q < quads; ++q) {
			const uint8_t *qp = tile + q * 544ULL;
			const uint8_t *sp = qp + 512ULL;

			for (uint64_t blk = 0ULL; blk < 4ULL; ++blk) {
				const float *xd = xs4 + (q * 4ULL + blk) * 4ULL;
				const uint8_t *sb = sp + blk * 8ULL;
				float wd0 = rv_f16_le(sb + 0U);
				float wd1 = rv_f16_le(sb + 2U);
				float wd2 = rv_f16_le(sb + 4U);
				float wd3 = rv_f16_le(sb + 6U);
				const int8_t *w0 = (const int8_t *)(qp + blk * 128ULL);
				const int8_t *w1 = w0 + 32U;
				const int8_t *w2 = w0 + 64U;
				const int8_t *w3 = w0 + 96U;
				const uint64_t xoff = q * 128ULL + blk * 32ULL;
				const int8_t *ax0 = xq + 0ULL * K + xoff;
				const int8_t *ax1 = xq + 1ULL * K + xoff;
				const int8_t *ax2 = xq + 2ULL * K + xoff;
				const int8_t *ax3 = xq + 3ULL * K + xoff;

				for (size_t i = 0U; i < 32U;) {
					size_t vl = __riscv_vsetvl_e8m2(32U - i);
					vint8m2_t vw0 = __riscv_vle8_v_i8m2(w0 + i, vl);
					vint8m2_t vw1 = __riscv_vle8_v_i8m2(w1 + i, vl);
					vint8m2_t vw2 = __riscv_vle8_v_i8m2(w2 + i, vl);
					vint8m2_t vw3 = __riscv_vle8_v_i8m2(w3 + i, vl);
					const int8_t *axs[4] = { ax0 + i, ax1 + i, ax2 + i, ax3 + i };

					for (uint32_t t = 0U; t < 4U; ++t) {
						vint8m2_t vx = __riscv_vle8_v_i8m2(axs[t], vl);
						int32_t d0 = __riscv_vmv_x_s_i32m1_i32(
							__riscv_vwredsum_vs_i16m4_i32m1(
								__riscv_vwmul_vv_i16m4(vw0, vx, vl),
								vzero, vl));
						int32_t d1 = __riscv_vmv_x_s_i32m1_i32(
							__riscv_vwredsum_vs_i16m4_i32m1(
								__riscv_vwmul_vv_i16m4(vw1, vx, vl),
								vzero, vl));
						int32_t d2 = __riscv_vmv_x_s_i32m1_i32(
							__riscv_vwredsum_vs_i16m4_i32m1(
								__riscv_vwmul_vv_i16m4(vw2, vx, vl),
								vzero, vl));
						int32_t d3 = __riscv_vmv_x_s_i32m1_i32(
							__riscv_vwredsum_vs_i16m4_i32m1(
								__riscv_vwmul_vv_i16m4(vw3, vx, vl),
								vzero, vl));
						float xdt = xd[t];

						acc[t][0] += (float)d0 * (wd0 * xdt);
						acc[t][1] += (float)d1 * (wd1 * xdt);
						acc[t][2] += (float)d2 * (wd2 * xdt);
						acc[t][3] += (float)d3 * (wd3 * xdt);
					}
					i += vl;
				}
			}
		}
		for (uint32_t t = 0U; t < 4U; ++t) {
			float *ot = out + (uint64_t)t * ldo;

			for (uint32_t row = 0U; row < 4U && (r + row) < r1; ++row) {
				ot[r + row] = acc[t][row];
			}
		}
	}
}

void zllm_rvv_attention_values_128(float *out, const float *values, const float *scores,
				   uint64_t count)
{
	for (uint32_t d = 0U; d < 128U;) {
		size_t vl = __riscv_vsetvl_e32m4(128U - d);
		vfloat32m4_t acc = __riscv_vfmv_v_f_f32m4(0.0f, vl);

		for (uint64_t t = 0ULL; t < count; ++t) {
			vfloat32m4_t vv = __riscv_vle32_v_f32m4(values + t * 128ULL + d, vl);

			acc = __riscv_vfmacc_vf_f32m4(acc, scores[t], vv, vl);
		}
		__riscv_vse32_v_f32m4(out + d, acc, vl);
		d += (uint32_t)vl;
	}
}

void zllm_rvv_vec_add(float *dst, const float *src, uint64_t n)
{
	for (uint64_t i = 0ULL; i < n;) {
		size_t vl = __riscv_vsetvl_e32m4((size_t)(n - i));
		vfloat32m4_t vd = __riscv_vle32_v_f32m4(dst + i, vl);
		vfloat32m4_t vs = __riscv_vle32_v_f32m4(src + i, vl);

		__riscv_vse32_v_f32m4(dst + i, __riscv_vfadd_vv_f32m4(vd, vs, vl), vl);
		i += vl;
	}
}

void zllm_rvv_rmsnorm(float *out, const float *x, const float *w, uint64_t n, float eps)
{
	size_t vlmax = __riscv_vsetvlmax_e32m4();
	vfloat32m4_t vss = __riscv_vfmv_v_f_f32m4(0.0f, vlmax);

	for (uint64_t i = 0ULL; i < n;) {
		size_t vl = __riscv_vsetvl_e32m4((size_t)(n - i));
		vfloat32m4_t vx = __riscv_vle32_v_f32m4(x + i, vl);

		vss = __riscv_vfmacc_vv_f32m4_tu(vss, vx, vx, vl);
		i += vl;
	}
	float ss = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m4_f32m1(
		vss, __riscv_vfmv_s_f_f32m1(0.0f, 1), vlmax));
	float inv = 1.0f / sqrtf(ss / (float)n + eps);

	for (uint64_t i = 0ULL; i < n;) {
		size_t vl = __riscv_vsetvl_e32m4((size_t)(n - i));
		vfloat32m4_t vx = __riscv_vle32_v_f32m4(x + i, vl);
		vfloat32m4_t vw = __riscv_vle32_v_f32m4(w + i, vl);
		vfloat32m4_t vy = __riscv_vfmul_vv_f32m4(
			__riscv_vfmul_vf_f32m4(vx, inv, vl), vw, vl);

		__riscv_vse32_v_f32m4(out + i, vy, vl);
		i += vl;
	}
}

void zllm_rvv_rmsnorm_add(float *out, float *x, const float *w, uint64_t n,
			  const float *residual, float eps)
{
	size_t vlmax = __riscv_vsetvlmax_e32m4();
	vfloat32m4_t vss = __riscv_vfmv_v_f_f32m4(0.0f, vlmax);

	for (uint64_t i = 0ULL; i < n;) {
		size_t vl = __riscv_vsetvl_e32m4((size_t)(n - i));
		vfloat32m4_t vx = __riscv_vfadd_vv_f32m4(
			__riscv_vle32_v_f32m4(x + i, vl),
			__riscv_vle32_v_f32m4(residual + i, vl), vl);

		__riscv_vse32_v_f32m4(x + i, vx, vl);
		vss = __riscv_vfmacc_vv_f32m4_tu(vss, vx, vx, vl);
		i += vl;
	}
	float ss = __riscv_vfmv_f_s_f32m1_f32(__riscv_vfredusum_vs_f32m4_f32m1(
		vss, __riscv_vfmv_s_f_f32m1(0.0f, 1), vlmax));
	float inv = 1.0f / sqrtf(ss / (float)n + eps);

	for (uint64_t i = 0ULL; i < n;) {
		size_t vl = __riscv_vsetvl_e32m4((size_t)(n - i));
		vfloat32m4_t vx = __riscv_vle32_v_f32m4(x + i, vl);
		vfloat32m4_t vw = __riscv_vle32_v_f32m4(w + i, vl);
		vfloat32m4_t vy = __riscv_vfmul_vv_f32m4(
			__riscv_vfmul_vf_f32m4(vx, inv, vl), vw, vl);

		__riscv_vse32_v_f32m4(out + i, vy, vl);
		i += vl;
	}
}
