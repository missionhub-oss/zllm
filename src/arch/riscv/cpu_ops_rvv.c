/*
 * Copyright (c) 2026 Process Mission
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#include "rvv_kernels.h"

#include <math.h>
#include <riscv_vector.h>
#include <string.h>

static inline uint16_t rd_u16_le(const uint8_t *p)
{
	return (uint16_t)((uint16_t)p[0] | ((uint16_t)p[1] << 8));
}

static inline uint32_t rd_u32_le(const uint8_t *p)
{
	return (uint32_t)p[0] | ((uint32_t)p[1] << 8) |
	       ((uint32_t)p[2] << 16) | ((uint32_t)p[3] << 24);
}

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

/* Overflow free INT8 x INT8 -> INT16 -> INT32 dot over arbitrary len (typically 32). */
static inline int32_t rvv_dot_s8(const int8_t *w, const int8_t *x, size_t n)
{
	vint32m1_t vsum = __riscv_vmv_s_x_i32m1(0, 1);

	for (size_t i = 0U; i < n;) {
		size_t vl = __riscv_vsetvl_e8m2(n - i);
		vint8m2_t vw = __riscv_vle8_v_i8m2(w + i, vl);
		vint8m2_t vx = __riscv_vle8_v_i8m2(x + i, vl);
		vint16m4_t vp = __riscv_vwmul_vv_i16m4(vw, vx, vl);

		vsum = __riscv_vwredsum_vs_i16m4_i32m1(vp, vsum, vl);
		i += vl;
	}
	return __riscv_vmv_x_s_i32m1_i32(vsum);
}

static inline vfloat32m4_t fast_expf_rvv(vfloat32m4_t x, size_t vl)
{
	x = __riscv_vfmax_vf_f32m4(x, -88.0f, vl);
	x = __riscv_vfmin_vf_f32m4(x, 88.0f, vl);

	vfloat32m4_t scaled = __riscv_vfmul_vf_f32m4(x, 1.4426950408889634f, vl);
	vint32m4_t ki = __riscv_vfcvt_x_f_v_i32m4_rm(scaled, __RISCV_FRM_RNE, vl);
	vfloat32m4_t z = __riscv_vfcvt_f_x_v_f32m4(ki, vl);

	vfloat32m4_t r = __riscv_vfnmsac_vf_f32m4(x, 0.693359375f, z, vl);

	r = __riscv_vfnmsac_vf_f32m4(r, -2.12194440e-4f, z, vl);

	vfloat32m4_t p = __riscv_vfmv_v_f_f32m4(0.00138888892f, vl);

	p = __riscv_vfadd_vf_f32m4(__riscv_vfmul_vv_f32m4(p, r, vl), 0.00833333377f, vl);
	p = __riscv_vfadd_vf_f32m4(__riscv_vfmul_vv_f32m4(p, r, vl), 0.0416666679f, vl);
	p = __riscv_vfadd_vf_f32m4(__riscv_vfmul_vv_f32m4(p, r, vl), 0.1666666716f, vl);
	p = __riscv_vfadd_vf_f32m4(__riscv_vfmul_vv_f32m4(p, r, vl), 0.5f, vl);
	p = __riscv_vfadd_vf_f32m4(__riscv_vfmul_vv_f32m4(p, r, vl), 1.0f, vl);
	p = __riscv_vfadd_vf_f32m4(__riscv_vfmul_vv_f32m4(p, r, vl), 1.0f, vl);

	vint32m4_t exp_bits = __riscv_vsll_vx_i32m4(__riscv_vadd_vx_i32m4(ki, 127, vl), 23, vl);
	vfloat32m4_t pow2 = __riscv_vreinterpret_v_i32m4_f32m4(exp_bits);

	return __riscv_vfmul_vv_f32m4(p, pow2, vl);
}

void zllm_rvv_rope_apply(float *vecs, const float *cos_tab, const float *sin_tab,
			 uint32_t n_heads, uint32_t head_dim)
{
	uint32_t half = head_dim / 2U;

	for (uint32_t h = 0U; h < n_heads; ++h) {
		float *v0 = vecs + (size_t)h * head_dim;
		float *v1 = v0 + half;

		for (uint32_t i = 0U; i < half;) {
			size_t vl = __riscv_vsetvl_e32m4(half - i);
			vfloat32m4_t x0 = __riscv_vle32_v_f32m4(v0 + i, vl);
			vfloat32m4_t x1 = __riscv_vle32_v_f32m4(v1 + i, vl);
			vfloat32m4_t c = __riscv_vle32_v_f32m4(cos_tab + i, vl);
			vfloat32m4_t s = __riscv_vle32_v_f32m4(sin_tab + i, vl);
			vfloat32m4_t y0 = __riscv_vfnmsac_vv_f32m4(
				__riscv_vfmul_vv_f32m4(x0, c, vl), x1, s, vl);
			vfloat32m4_t y1 = __riscv_vfmacc_vv_f32m4(
				__riscv_vfmul_vv_f32m4(x1, c, vl), x0, s, vl);

			__riscv_vse32_v_f32m4(v0 + i, y0, vl);
			__riscv_vse32_v_f32m4(v1 + i, y1, vl);
			i += (uint32_t)vl;
		}
	}
}

void zllm_rvv_softmax_inplace(float *x, uint32_t n)
{
	if (n == 0U) {
		return;
	}

	vfloat32m1_t vmax_s = __riscv_vfmv_s_f_f32m1(x[0], 1);

	for (uint32_t i = 0U; i < n;) {
		size_t vl = __riscv_vsetvl_e32m4(n - i);
		vfloat32m4_t vx = __riscv_vle32_v_f32m4(x + i, vl);

		vmax_s = __riscv_vfredmax_vs_f32m4_f32m1(vx, vmax_s, vl);
		i += (uint32_t)vl;
	}
	float maxv = __riscv_vfmv_f_s_f32m1_f32(vmax_s);

	size_t vlmax = __riscv_vsetvlmax_e32m4();
	vfloat32m4_t vacc = __riscv_vfmv_v_f_f32m4(0.0f, vlmax);

	for (uint32_t i = 0U; i < n;) {
		size_t vl = __riscv_vsetvl_e32m4(n - i);
		vfloat32m4_t vx = __riscv_vle32_v_f32m4(x + i, vl);
		vfloat32m4_t ve = fast_expf_rvv(__riscv_vfsub_vf_f32m4(vx, maxv, vl), vl);

		__riscv_vse32_v_f32m4(x + i, ve, vl);
		vacc = __riscv_vfadd_vv_f32m4_tu(vacc, vacc, ve, vl);
		i += (uint32_t)vl;
	}
	vfloat32m1_t vsum_s = __riscv_vfredusum_vs_f32m4_f32m1(
		vacc, __riscv_vfmv_s_f_f32m1(0.0f, 1), vlmax);
	float inv_sum = 1.0f / __riscv_vfmv_f_s_f32m1_f32(vsum_s);

	for (uint32_t i = 0U; i < n;) {
		size_t vl = __riscv_vsetvl_e32m4(n - i);
		vfloat32m4_t vx = __riscv_vle32_v_f32m4(x + i, vl);

		__riscv_vse32_v_f32m4(x + i, __riscv_vfmul_vf_f32m4(vx, inv_sum, vl), vl);
		i += (uint32_t)vl;
	}
}

void zllm_rvv_silu_mul_to(float *dst, const float *gate, const float *up, uint32_t n)
{
	for (uint32_t i = 0U; i < n;) {
		size_t vl = __riscv_vsetvl_e32m4(n - i);
		vfloat32m4_t g = __riscv_vle32_v_f32m4(gate + i, vl);
		vfloat32m4_t u = __riscv_vle32_v_f32m4(up + i, vl);
		vfloat32m4_t e = fast_expf_rvv(__riscv_vfneg_v_f32m4(g, vl), vl);
		vfloat32m4_t denom = __riscv_vfadd_vf_f32m4(e, 1.0f, vl);
		vfloat32m4_t sig = __riscv_vfrdiv_vf_f32m4(denom, 1.0f, vl);
		vfloat32m4_t out = __riscv_vfmul_vv_f32m4(__riscv_vfmul_vv_f32m4(g, sig, vl), u, vl);

		__riscv_vse32_v_f32m4(dst + i, out, vl);
		i += (uint32_t)vl;
	}
}

void zllm_rvv_relu2_glu_to(float *dst, const float *gate, const float *up, uint32_t n)
{
	for (uint32_t i = 0U; i < n;) {
		size_t vl = __riscv_vsetvl_e32m4(n - i);
		vfloat32m4_t g = __riscv_vfmax_vf_f32m4(__riscv_vle32_v_f32m4(gate + i, vl),
							0.0f, vl);
		vfloat32m4_t u = __riscv_vle32_v_f32m4(up + i, vl);
		vfloat32m4_t out = __riscv_vfmul_vv_f32m4(__riscv_vfmul_vv_f32m4(g, g, vl), u, vl);

		__riscv_vse32_v_f32m4(dst + i, out, vl);
		i += (uint32_t)vl;
	}
}

void zllm_rvv_rmsnorm_scale_f32(float *out, const float *x, const float *w,
				float scale, bool add_one, uint32_t n)
{
	if (!w) {
		for (uint32_t i = 0U; i < n;) {
			size_t vl = __riscv_vsetvl_e32m4(n - i);
			vfloat32m4_t vx = __riscv_vle32_v_f32m4(x + i, vl);

			__riscv_vse32_v_f32m4(out + i, __riscv_vfmul_vf_f32m4(vx, scale, vl), vl);
			i += (uint32_t)vl;
		}
		return;
	}
	if (add_one) {
		for (uint32_t i = 0U; i < n;) {
			size_t vl = __riscv_vsetvl_e32m4(n - i);
			vfloat32m4_t vx = __riscv_vle32_v_f32m4(x + i, vl);
			vfloat32m4_t vw = __riscv_vfadd_vf_f32m4(__riscv_vle32_v_f32m4(w + i, vl),
								 1.0f, vl);
			vfloat32m4_t vy = __riscv_vfmul_vv_f32m4(
				__riscv_vfmul_vf_f32m4(vx, scale, vl), vw, vl);

			__riscv_vse32_v_f32m4(out + i, vy, vl);
			i += (uint32_t)vl;
		}
		return;
	}
	for (uint32_t i = 0U; i < n;) {
		size_t vl = __riscv_vsetvl_e32m4(n - i);
		vfloat32m4_t vx = __riscv_vle32_v_f32m4(x + i, vl);
		vfloat32m4_t vw = __riscv_vle32_v_f32m4(w + i, vl);
		vfloat32m4_t vy = __riscv_vfmul_vv_f32m4(
			__riscv_vfmul_vf_f32m4(vx, scale, vl), vw, vl);

		__riscv_vse32_v_f32m4(out + i, vy, vl);
		i += (uint32_t)vl;
	}
}

void zllm_rvv_axpy_f32(float *dst, const float *src, float alpha, uint32_t n)
{
	for (uint32_t i = 0U; i < n;) {
		size_t vl = __riscv_vsetvl_e32m4(n - i);
		vfloat32m4_t vd = __riscv_vle32_v_f32m4(dst + i, vl);
		vfloat32m4_t vs = __riscv_vle32_v_f32m4(src + i, vl);

		__riscv_vse32_v_f32m4(dst + i, __riscv_vfmacc_vf_f32m4(vd, alpha, vs, vl), vl);
		i += (uint32_t)vl;
	}
}

uint32_t zllm_rvv_max_logit_range(const float *logits, uint32_t first,
				  uint32_t end, uint32_t best)
{
	if (first >= end) {
		return best;
	}
	uint32_t idx = (best == UINT32_MAX) ? first : best;
	float best_val = logits[idx];
	uint32_t i = (best == UINT32_MAX) ? (first + 1U) : first;

	while (i < end) {
		size_t vl = __riscv_vsetvl_e32m4(end - i);
		vfloat32m4_t v = __riscv_vle32_v_f32m4(logits + i, vl);
		vfloat32m1_t cmax_s = __riscv_vfredmax_vs_f32m4_f32m1(
			v, __riscv_vfmv_s_f_f32m1(best_val, 1), vl);
		float cmax = __riscv_vfmv_f_s_f32m1_f32(cmax_s);

		if (cmax > best_val) {
			vbool8_t m = __riscv_vmfeq_vf_f32m4_b8(v, cmax, vl);
			long lane = __riscv_vfirst_m_b8(m, vl);

			if (lane >= 0) {
				best_val = cmax;
				idx = i + (uint32_t)lane;
			}
		}
		i += (uint32_t)vl;
	}
	return idx;
}

float zllm_rvv_dot_f32(const float *a, const float *b, uint32_t n)
{
	size_t vlmax = __riscv_vsetvlmax_e32m4();
	vfloat32m4_t vacc = __riscv_vfmv_v_f_f32m4(0.0f, vlmax);

	for (uint32_t i = 0U; i < n;) {
		size_t vl = __riscv_vsetvl_e32m4(n - i);
		vfloat32m4_t va = __riscv_vle32_v_f32m4(a + i, vl);
		vfloat32m4_t vb = __riscv_vle32_v_f32m4(b + i, vl);

		vacc = __riscv_vfmacc_vv_f32m4_tu(vacc, va, vb, vl);
		i += (uint32_t)vl;
	}
	vfloat32m1_t sum = __riscv_vfredusum_vs_f32m4_f32m1(
		vacc, __riscv_vfmv_s_f_f32m1(0.0f, 1), vlmax);

	return __riscv_vfmv_f_s_f32m1_f32(sum);
}

float zllm_rvv_dot_i8_f32_32(const int8_t *q8, const float *x)
{
	size_t vlmax = __riscv_vsetvlmax_e32m4();
	vfloat32m4_t vacc = __riscv_vfmv_v_f_f32m4(0.0f, vlmax);

	for (uint32_t i = 0U; i < 32U;) {
		size_t vl = __riscv_vsetvl_e32m4(32U - i);
		vint8m1_t vq = __riscv_vle8_v_i8m1(q8 + i, vl);
		vint32m4_t vi = __riscv_vsext_vf4_i32m4(vq, vl);
		vfloat32m4_t vf = __riscv_vfcvt_f_x_v_f32m4(vi, vl);
		vfloat32m4_t vx = __riscv_vle32_v_f32m4(x + i, vl);

		vacc = __riscv_vfmacc_vv_f32m4_tu(vacc, vf, vx, vl);
		i += (uint32_t)vl;
	}
	vfloat32m1_t sum = __riscv_vfredusum_vs_f32m4_f32m1(
		vacc, __riscv_vfmv_s_f_f32m1(0.0f, 1), vlmax);

	return __riscv_vfmv_f_s_f32m1_f32(sum);
}

double zllm_rvv_sum_sq_f32(const float *x, uint32_t n)
{
	size_t vlmax = __riscv_vsetvlmax_e64m4();
	vfloat64m4_t vacc = __riscv_vfmv_v_f_f64m4(0.0, vlmax);

	for (uint32_t i = 0U; i < n;) {
		size_t vl = __riscv_vsetvl_e32m2(n - i);
		vfloat32m2_t vx = __riscv_vle32_v_f32m2(x + i, vl);
		vfloat64m4_t vd = __riscv_vfwcvt_f_f_v_f64m4(vx, vl);

		vacc = __riscv_vfmacc_vv_f64m4_tu(vacc, vd, vd, vl);
		i += (uint32_t)vl;
	}
	vfloat64m1_t sum = __riscv_vfredusum_vs_f64m4_f64m1(
		vacc, __riscv_vfmv_s_f_f64m1(0.0, 1), vlmax);

	return __riscv_vfmv_f_s_f64m1_f64(sum);
}

void zllm_rvv_fwht_butterfly_f32(float *buf, uint32_t n, float norm)
{
	for (uint32_t h = 1U; h < n; h <<= 1) {
		uint32_t step = h << 1;

		if (h >= 4U) {
			for (uint32_t i = 0U; i < n; i += step) {
				for (uint32_t j = 0U; j < h;) {
					size_t vl = __riscv_vsetvl_e32m4(h - j);
					vfloat32m4_t u = __riscv_vle32_v_f32m4(buf + i + j, vl);
					vfloat32m4_t v = __riscv_vle32_v_f32m4(buf + i + j + h, vl);

					__riscv_vse32_v_f32m4(buf + i + j,
							      __riscv_vfadd_vv_f32m4(u, v, vl), vl);
					__riscv_vse32_v_f32m4(buf + i + j + h,
							      __riscv_vfsub_vv_f32m4(u, v, vl), vl);
					j += (uint32_t)vl;
				}
			}
		} else {
			for (uint32_t i = 0U; i < n; i += step) {
				for (uint32_t j = 0U; j < h; ++j) {
					float u = buf[i + j];
					float v = buf[i + j + h];

					buf[i + j] = u + v;
					buf[i + j + h] = u - v;
				}
			}
		}
	}
	for (uint32_t i = 0U; i < n;) {
		size_t vl = __riscv_vsetvl_e32m4(n - i);
		vfloat32m4_t v = __riscv_vle32_v_f32m4(buf + i, vl);

		__riscv_vse32_v_f32m4(buf + i, __riscv_vfmul_vf_f32m4(v, norm, vl), vl);
		i += (uint32_t)vl;
	}
}

void zllm_rvv_quantize_q8_32(const float *x, int8_t *xq, float *xs, float *xsum, uint32_t k)
{
	uint32_t nb = k / 32U;

	for (uint32_t b = 0U; b < nb; ++b) {
		const float *xb = x + (size_t)b * 32U;
		int8_t *qb = xq + (size_t)b * 32U;
		vfloat32m1_t vmax_s = __riscv_vfmv_s_f_f32m1(0.0f, 1);
		vfloat32m1_t vsum_s = __riscv_vfmv_s_f_f32m1(0.0f, 1);

		for (uint32_t j = 0U; j < 32U;) {
			size_t vl = __riscv_vsetvl_e32m4(32U - j);
			vfloat32m4_t vx = __riscv_vle32_v_f32m4(xb + j, vl);

			vmax_s = __riscv_vfredmax_vs_f32m4_f32m1(
				__riscv_vfabs_v_f32m4(vx, vl), vmax_s, vl);
			if (xsum) {
				vsum_s = __riscv_vfredosum_vs_f32m4_f32m1(vx, vsum_s, vl);
			}
			j += (uint32_t)vl;
		}
		float amax = __riscv_vfmv_f_s_f32m1_f32(vmax_s);
		float scale = amax * (1.0f / 127.0f);
		float inv = (amax > 0.0f) ? (127.0f / amax) : 0.0f;

		xs[b] = scale;
		if (xsum) {
			xsum[b] = __riscv_vfmv_f_s_f32m1_f32(vsum_s);
		}
		for (uint32_t j = 0U; j < 32U;) {
			size_t vl = __riscv_vsetvl_e32m4(32U - j);
			vfloat32m4_t vx = __riscv_vfmul_vf_f32m4(
				__riscv_vle32_v_f32m4(xb + j, vl), inv, vl);
			vint32m4_t qi = __riscv_vfcvt_x_f_v_i32m4_rm(vx, __RISCV_FRM_RNE, vl);

			qi = __riscv_vmax_vx_i32m4(qi, -127, vl);
			qi = __riscv_vmin_vx_i32m4(qi, 127, vl);
			vint16m2_t q16 = __riscv_vncvt_x_x_w_i16m2(qi, vl);
			vint8m1_t q8 = __riscv_vncvt_x_x_w_i8m1(q16, vl);

			__riscv_vse8_v_i8m1(qb + j, q8, vl);
			j += (uint32_t)vl;
		}
	}
}

float zllm_rvv_dot_q8_0_q8(const void *row, const int8_t *xq, const float *xs, uint32_t k)
{
	const uint8_t *p = (const uint8_t *)row;
	uint32_t nb = k / 32U;
	float sum = 0.0f;

	for (uint32_t b = 0U; b < nb; ++b) {
		const uint8_t *bp = p + (size_t)b * 34U;
		float d = rv_f16_le(bp);
		int32_t dot = rvv_dot_s8((const int8_t *)(bp + 2U), xq + (size_t)b * 32U, 32U);

		sum += (float)dot * (d * xs[b]);
	}
	return sum;
}

float zllm_rvv_dot_asmbin_q8_v2_q8(const void *row, const int8_t *xq, const float *xs, uint32_t k)
{
	const int8_t *qs = (const int8_t *)row;
	const uint8_t *sc = (const uint8_t *)row + k;
	uint32_t nb = k / 32U;
	float sum = 0.0f;

	for (uint32_t b = 0U; b < nb; ++b) {
		float d = rv_f16_le(sc + (size_t)b * 2U);
		int32_t dot = rvv_dot_s8(qs + (size_t)b * 32U, xq + (size_t)b * 32U, 32U);

		sum += (float)dot * (d * xs[b]);
	}
	return sum;
}

float zllm_rvv_dot_asmbin_q8_v1_q8(const void *row, const int8_t *xq, const float *xs, uint32_t k)
{
	const int8_t *qs = (const int8_t *)row;
	const uint8_t *sc = (const uint8_t *)row + k;
	uint32_t nb = k / 32U;
	float sum = 0.0f;

	for (uint32_t b = 0U; b < nb; ++b) {
		float d = rv_f32_le(sc + (size_t)b * 4U);
		int32_t dot = rvv_dot_s8(qs + (size_t)b * 32U, xq + (size_t)b * 32U, 32U);

		sum += (float)dot * (d * xs[b]);
	}
	return sum;
}

float zllm_rvv_dot_q4_0_q8(const void *row, const int8_t *xq, const float *xs, uint32_t k)
{
	const uint8_t *p = (const uint8_t *)row;
	uint32_t nb = k / 32U;
	float sum = 0.0f;

	for (uint32_t b = 0U; b < nb; ++b) {
		const uint8_t *bp = p + (size_t)b * 18U;
		float d = rv_f16_le(bp);
		const uint8_t *q = bp + 2U;
		const int8_t *x = xq + (size_t)b * 32U;
		vint32m1_t vsum = __riscv_vmv_s_x_i32m1(0, 1);

		for (size_t i = 0U; i < 16U;) {
			size_t vl = __riscv_vsetvl_e8m1(16U - i);
			vuint8m1_t vq = __riscv_vle8_v_u8m1(q + i, vl);
			vint8m1_t w0 = __riscv_vsub_vx_i8m1(
				__riscv_vreinterpret_v_u8m1_i8m1(__riscv_vand_vx_u8m1(vq, 0x0fU, vl)),
				8, vl);
			vint8m1_t w1 = __riscv_vsub_vx_i8m1(
				__riscv_vreinterpret_v_u8m1_i8m1(__riscv_vsrl_vx_u8m1(vq, 4U, vl)),
				8, vl);
			vint8m1_t x0 = __riscv_vle8_v_i8m1(x + i, vl);
			vint8m1_t x1 = __riscv_vle8_v_i8m1(x + 16U + i, vl);

			vsum = __riscv_vwredsum_vs_i16m2_i32m1(
				__riscv_vwmul_vv_i16m2(w0, x0, vl), vsum, vl);
			vsum = __riscv_vwredsum_vs_i16m2_i32m1(
				__riscv_vwmul_vv_i16m2(w1, x1, vl), vsum, vl);
			i += vl;
		}
		sum += (float)__riscv_vmv_x_s_i32m1_i32(vsum) * (d * xs[b]);
	}
	return sum;
}

float zllm_rvv_dot_asmbin_q4_v4_q8(const void *row, const int8_t *xq, const float *xs, uint32_t k)
{
	const uint8_t *packed = (const uint8_t *)row;
	const uint8_t *scales = packed + (k / 2U);
	uint32_t ng = k / 64U;
	float sum = 0.0f;

	for (uint32_t g = 0U; g < ng; ++g) {
		float d0 = rv_f16_le(scales + (size_t)(2U * g) * 2U);
		float d1 = rv_f16_le(scales + (size_t)(2U * g + 1U) * 2U);
		const uint8_t *gp = packed + (size_t)g * 32U;
		const int8_t *x0 = xq + (size_t)g * 64U;
		const int8_t *x1 = x0 + 32U;
		vint32m1_t vs0 = __riscv_vmv_s_x_i32m1(0, 1);
		vint32m1_t vs1 = __riscv_vmv_s_x_i32m1(0, 1);

		for (size_t i = 0U; i < 32U;) {
			size_t vl = __riscv_vsetvl_e8m2(32U - i);
			vuint8m2_t vq = __riscv_vle8_v_u8m2(gp + i, vl);
			vint8m2_t w0 = __riscv_vsub_vx_i8m2(
				__riscv_vreinterpret_v_u8m2_i8m2(__riscv_vand_vx_u8m2(vq, 0x0fU, vl)),
				8, vl);
			vint8m2_t w1 = __riscv_vsub_vx_i8m2(
				__riscv_vreinterpret_v_u8m2_i8m2(__riscv_vsrl_vx_u8m2(vq, 4U, vl)),
				8, vl);

			vs0 = __riscv_vwredsum_vs_i16m4_i32m1(
				__riscv_vwmul_vv_i16m4(w0, __riscv_vle8_v_i8m2(x0 + i, vl), vl),
				vs0, vl);
			vs1 = __riscv_vwredsum_vs_i16m4_i32m1(
				__riscv_vwmul_vv_i16m4(w1, __riscv_vle8_v_i8m2(x1 + i, vl), vl),
				vs1, vl);
			i += vl;
		}
		sum += (float)__riscv_vmv_x_s_i32m1_i32(vs0) * (d0 * xs[2U * g]) +
		       (float)__riscv_vmv_x_s_i32m1_i32(vs1) * (d1 * xs[2U * g + 1U]);
	}
	return sum;
}

static inline void rvv_dot_u4_pair_32(const uint8_t *q, const int8_t *x0, const int8_t *x1,
				      int32_t *dot0_out, int32_t *dot1_out)
{
	vint32m1_t vs0 = __riscv_vmv_s_x_i32m1(0, 1);
	vint32m1_t vs1 = __riscv_vmv_s_x_i32m1(0, 1);

	for (size_t i = 0U; i < 32U;) {
		size_t vl = __riscv_vsetvl_e8m2(32U - i);
		vuint8m2_t vq = __riscv_vle8_v_u8m2(q + i, vl);
		/* 4 bit unsigned values [0..15] fit directly as positive signed int8. */
		vint8m2_t w0 = __riscv_vreinterpret_v_u8m2_i8m2(__riscv_vand_vx_u8m2(vq, 0x0fU, vl));
		vint8m2_t w1 = __riscv_vreinterpret_v_u8m2_i8m2(__riscv_vsrl_vx_u8m2(vq, 4U, vl));

		vs0 = __riscv_vwredsum_vs_i16m4_i32m1(
			__riscv_vwmul_vv_i16m4(w0, __riscv_vle8_v_i8m2(x0 + i, vl), vl), vs0, vl);
		vs1 = __riscv_vwredsum_vs_i16m4_i32m1(
			__riscv_vwmul_vv_i16m4(w1, __riscv_vle8_v_i8m2(x1 + i, vl), vl), vs1, vl);
		i += vl;
	}
	*dot0_out = __riscv_vmv_x_s_i32m1_i32(vs0);
	*dot1_out = __riscv_vmv_x_s_i32m1_i32(vs1);
}

float zllm_rvv_dot_q4_k_q8(const void *row, const int8_t *xq, const float *xs,
			   const float *xsum, uint32_t k)
{
	const uint8_t *p = (const uint8_t *)row;
	uint32_t nsb = k / 256U;
	float sum = 0.0f;

	for (uint32_t sb = 0U; sb < nsb; ++sb) {
		const uint8_t *bp = p + (size_t)sb * 144U;
		float d = rv_f16_le(bp);
		float dmin = rv_f16_le(bp + 2U);
		const uint8_t *scales = bp + 4U;
		const uint8_t *qs = bp + 16U;

		for (uint32_t chunk = 0U; chunk < 4U; ++chunk) {
			uint8_t sc0, mn0, sc1, mn1;
			int32_t dot0, dot1;

			unpack_k4_scale_min(2U * chunk, scales, &sc0, &mn0);
			unpack_k4_scale_min(2U * chunk + 1U, scales, &sc1, &mn1);
			uint32_t b0 = sb * 8U + 2U * chunk;
			uint32_t b1 = b0 + 1U;
			const int8_t *x0 = xq + (size_t)b0 * 32U;

			rvv_dot_u4_pair_32(qs + (size_t)chunk * 32U, x0, x0 + 32U, &dot0, &dot1);
			sum += (d * (float)sc0 * xs[b0]) * (float)dot0 -
			       (dmin * (float)mn0) * xsum[b0] +
			       (d * (float)sc1 * xs[b1]) * (float)dot1 -
			       (dmin * (float)mn1) * xsum[b1];
		}
	}
	return sum;
}

float zllm_rvv_dot_v4_q4k_q8(const void *row, const int8_t *xq, const float *xs,
			     const float *xsum, uint32_t k)
{
	const uint8_t *packed = (const uint8_t *)row;
	const uint8_t *hdrs = packed + (k / 2U);
	uint32_t nsb = k / 256U;
	float sum = 0.0f;

	for (uint32_t sb = 0U; sb < nsb; ++sb) {
		const uint8_t *h = hdrs + (size_t)sb * 16U;
		float d = rv_f16_le(h);
		float dm = rv_f16_le(h + 2U);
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
			const int8_t *x0 = xq + (size_t)b0 * 32U;
			int32_t dot0, dot1;

			rvv_dot_u4_pair_32(packed + ((size_t)sb * 4U + chunk) * 32U,
					   x0, x0 + 32U, &dot0, &dot1);
			sum += (d * (float)sc0 * xs[b0]) * (float)dot0 -
			       (dm * (float)mn0) * xsum[b0] +
			       (d * (float)sc1 * xs[b1]) * (float)dot1 -
			       (dm * (float)mn1) * xsum[b1];
		}
	}
	return sum;
}

float zllm_rvv_dot_q6_k_q8(const void *row, const int8_t *xq, const float *xs, uint32_t k)
{
	const uint8_t *p = (const uint8_t *)row;
	uint32_t nsb = k / 256U;
	float sum = 0.0f;

	for (uint32_t sb = 0U; sb < nsb; ++sb) {
		const uint8_t *bp = p + (size_t)sb * 210U;
		const uint8_t *ql = bp;
		const uint8_t *qh = bp + 128U;
		const int8_t *sc = (const int8_t *)(bp + 192U);
		float d = rv_f16_le(bp + 208U);

		for (uint32_t half = 0U; half < 2U; ++half) {
			const uint8_t *qlh = ql + (size_t)half * 64U;
			const uint8_t *qhh = qh + (size_t)half * 32U;
			const int8_t *sch = sc + (size_t)half * 8U;
			uint32_t hb = sb * 8U + half * 4U;

			for (uint32_t is = 0U; is < 2U; ++is) {
				uint32_t off = is * 16U;
				const int8_t *xb = xq + (size_t)hb * 32U + off;
				vint32m1_t v1 = __riscv_vmv_s_x_i32m1(0, 1);
				vint32m1_t v2 = __riscv_vmv_s_x_i32m1(0, 1);
				vint32m1_t v3 = __riscv_vmv_s_x_i32m1(0, 1);
				vint32m1_t v4 = __riscv_vmv_s_x_i32m1(0, 1);

				for (size_t j = 0U; j < 16U;) {
					size_t vl = __riscv_vsetvl_e8m1(16U - j);
					vuint8m1_t ql0 = __riscv_vle8_v_u8m1(qlh + off + j, vl);
					vuint8m1_t ql1 = __riscv_vle8_v_u8m1(qlh + 32U + off + j, vl);
					vuint8m1_t qhv = __riscv_vle8_v_u8m1(qhh + off + j, vl);

					vint8m1_t w1 = __riscv_vsub_vx_i8m1(
						__riscv_vreinterpret_v_u8m1_i8m1(
							__riscv_vor_vv_u8m1(
								__riscv_vand_vx_u8m1(ql0, 0x0fU, vl),
								__riscv_vsll_vx_u8m1(
									__riscv_vand_vx_u8m1(qhv, 0x03U, vl),
									4U, vl),
								vl)),
						32, vl);
					vint8m1_t w2 = __riscv_vsub_vx_i8m1(
						__riscv_vreinterpret_v_u8m1_i8m1(
							__riscv_vor_vv_u8m1(
								__riscv_vand_vx_u8m1(ql1, 0x0fU, vl),
								__riscv_vsll_vx_u8m1(
									__riscv_vand_vx_u8m1(
										__riscv_vsrl_vx_u8m1(qhv, 2U, vl),
										0x03U, vl),
									4U, vl),
								vl)),
						32, vl);
					vint8m1_t w3 = __riscv_vsub_vx_i8m1(
						__riscv_vreinterpret_v_u8m1_i8m1(
							__riscv_vor_vv_u8m1(
								__riscv_vsrl_vx_u8m1(ql0, 4U, vl),
								__riscv_vsll_vx_u8m1(
									__riscv_vand_vx_u8m1(
										__riscv_vsrl_vx_u8m1(qhv, 4U, vl),
										0x03U, vl),
									4U, vl),
								vl)),
						32, vl);
					vint8m1_t w4 = __riscv_vsub_vx_i8m1(
						__riscv_vreinterpret_v_u8m1_i8m1(
							__riscv_vor_vv_u8m1(
								__riscv_vsrl_vx_u8m1(ql1, 4U, vl),
								__riscv_vsll_vx_u8m1(
									__riscv_vsrl_vx_u8m1(qhv, 6U, vl),
									4U, vl),
								vl)),
						32, vl);

					v1 = __riscv_vwredsum_vs_i16m2_i32m1(
						__riscv_vwmul_vv_i16m2(w1, __riscv_vle8_v_i8m1(xb + j, vl), vl),
						v1, vl);
					v2 = __riscv_vwredsum_vs_i16m2_i32m1(
						__riscv_vwmul_vv_i16m2(w2, __riscv_vle8_v_i8m1(xb + 32U + j, vl), vl),
						v2, vl);
					v3 = __riscv_vwredsum_vs_i16m2_i32m1(
						__riscv_vwmul_vv_i16m2(w3, __riscv_vle8_v_i8m1(xb + 64U + j, vl), vl),
						v3, vl);
					v4 = __riscv_vwredsum_vs_i16m2_i32m1(
						__riscv_vwmul_vv_i16m2(w4, __riscv_vle8_v_i8m1(xb + 96U + j, vl), vl),
						v4, vl);
					j += vl;
				}
				sum += d * ((float)sch[is + 0U] * xs[hb + 0U] *
						(float)__riscv_vmv_x_s_i32m1_i32(v1) +
					    (float)sch[is + 2U] * xs[hb + 1U] *
						(float)__riscv_vmv_x_s_i32m1_i32(v2) +
					    (float)sch[is + 4U] * xs[hb + 2U] *
						(float)__riscv_vmv_x_s_i32m1_i32(v3) +
					    (float)sch[is + 6U] * xs[hb + 3U] *
						(float)__riscv_vmv_x_s_i32m1_i32(v4));
			}
		}
	}
	return sum;
}

float zllm_rvv_dot_tq2_0_q8(const void *row, const int8_t *xq, const float *xs, uint32_t k)
{
	const uint8_t *p = (const uint8_t *)row;
	uint32_t nsb = k / 256U;
	float sum = 0.0f;

	for (uint32_t sb = 0U; sb < nsb; ++sb) {
		const uint8_t *bp = p + (size_t)sb * 66U;
		float d = rv_f16_le(bp + 64U);

		for (uint32_t half = 0U; half < 2U; ++half) {
			const uint8_t *q = bp + (size_t)half * 32U;
			uint32_t hb = sb * 8U + half * 4U;

			for (uint32_t l = 0U; l < 4U; ++l) {
				uint32_t sh = 2U * l;
				const int8_t *x = xq + (size_t)(hb + l) * 32U;
				vint32m1_t vs = __riscv_vmv_s_x_i32m1(0, 1);

				for (size_t j = 0U; j < 32U;) {
					size_t vl = __riscv_vsetvl_e8m2(32U - j);
					vuint8m2_t vq = __riscv_vle8_v_u8m2(q + j, vl);
					vint8m2_t vt = __riscv_vsub_vx_i8m2(
						__riscv_vreinterpret_v_u8m2_i8m2(
							__riscv_vand_vx_u8m2(
								__riscv_vsrl_vx_u8m2(vq, sh, vl),
								0x03U, vl)),
						1, vl);

					vs = __riscv_vwredsum_vs_i16m4_i32m1(
						__riscv_vwmul_vv_i16m4(
							vt, __riscv_vle8_v_i8m2(x + j, vl), vl),
						vs, vl);
					j += vl;
				}
				sum += (float)__riscv_vmv_x_s_i32m1_i32(vs) * (d * xs[hb + l]);
			}
		}
	}
	return sum;
}

float zllm_rvv_dot_q1_0_f32(const void *row, const float *x, uint32_t k)
{
	const uint8_t *p = (const uint8_t *)row;
	uint32_t nb = k / 128U;
	size_t vlmax = __riscv_vsetvlmax_e32m2();
	float sum = 0.0f;

	for (uint32_t b = 0U; b < nb; ++b) {
		const uint8_t *bp = p + (size_t)b * 18U;
		float d = rv_f16_le(bp);
		const uint8_t *bits = bp + 2U;
		const float *xb = x + (size_t)b * 128U;
		vfloat32m2_t vacc = __riscv_vfmv_v_f_f32m2(0.0f, vlmax);

		/*
		 * For VLEN >= 128, e32m2 yields vl that is a multiple of 8 (8, 16, 32, ...)
		 * across all 128 elements, aligning every vlm.v mask load to whole bytes.
		 */
		for (size_t idx = 0U; idx < 128U;) {
			size_t vl = __riscv_vsetvl_e32m2(128U - idx);
			vbool16_t pos = __riscv_vlm_v_b16(bits + (idx >> 3), vl);
			vbool16_t neg = __riscv_vmnot_m_b16(pos, vl);
			vfloat32m2_t vx = __riscv_vle32_v_f32m2(xb + idx, vl);
			vfloat32m2_t signed_x = __riscv_vfneg_v_f32m2_mu(neg, vx, vx, vl);

			vacc = __riscv_vfadd_vv_f32m2_tu(vacc, vacc, signed_x, vl);
			idx += vl;
		}
		vfloat32m1_t vsum = __riscv_vfredusum_vs_f32m2_f32m1(
			vacc, __riscv_vfmv_s_f_f32m1(0.0f, 1), vlmax);

		sum += d * __riscv_vfmv_f_s_f32m1_f32(vsum);
	}
	return sum;
}

float zllm_rvv_dot_f16_f32(const void *row, const float *x, uint32_t k)
{
	const _Float16 *hp = (const _Float16 *)row;
	size_t vlmax = __riscv_vsetvlmax_e32m4();
	vfloat32m4_t vacc = __riscv_vfmv_v_f_f32m4(0.0f, vlmax);

	for (uint32_t i = 0U; i < k;) {
		size_t vl = __riscv_vsetvl_e16m2(k - i);
		vfloat16m2_t vh = __riscv_vle16_v_f16m2(hp + i, vl);
		vfloat32m4_t vw = __riscv_vfwcvt_f_f_v_f32m4(vh, vl);
		vfloat32m4_t vx = __riscv_vle32_v_f32m4(x + i, vl);

		vacc = __riscv_vfmacc_vv_f32m4_tu(vacc, vw, vx, vl);
		i += (uint32_t)vl;
	}
	vfloat32m1_t sum = __riscv_vfredusum_vs_f32m4_f32m1(
		vacc, __riscv_vfmv_s_f_f32m1(0.0f, 1), vlmax);

	return __riscv_vfmv_f_s_f32m1_f32(sum);
}

float zllm_rvv_dot_bf16_f32(const void *row, const float *x, uint32_t k)
{
	const uint16_t *bp = (const uint16_t *)row;
	size_t vlmax = __riscv_vsetvlmax_e32m4();
	vfloat32m4_t vacc = __riscv_vfmv_v_f_f32m4(0.0f, vlmax);

	for (uint32_t i = 0U; i < k;) {
		size_t vl = __riscv_vsetvl_e16m2(k - i);
		vuint16m2_t vb = __riscv_vle16_v_u16m2(bp + i, vl);
		vuint32m4_t vu = __riscv_vsll_vx_u32m4(__riscv_vzext_vf2_u32m4(vb, vl), 16U, vl);
		vfloat32m4_t vw = __riscv_vreinterpret_v_u32m4_f32m4(vu);
		vfloat32m4_t vx = __riscv_vle32_v_f32m4(x + i, vl);

		vacc = __riscv_vfmacc_vv_f32m4_tu(vacc, vw, vx, vl);
		i += (uint32_t)vl;
	}
	vfloat32m1_t sum = __riscv_vfredusum_vs_f32m4_f32m1(
		vacc, __riscv_vfmv_s_f_f32m1(0.0f, 1), vlmax);

	return __riscv_vfmv_f_s_f32m1_f32(sum);
}

void zllm_rvv_deltanet_pass1(float *s_state, const float *k, float decay,
			     float *kv_out, uint32_t k_dim, uint32_t v_dim)
{
	memset(kv_out, 0, (size_t)v_dim * sizeof(float));
	for (uint32_t i = 0U; i < k_dim; ++i) {
		float *srow = s_state + (size_t)i * v_dim;
		float ki = k[i];

		for (uint32_t j = 0U; j < v_dim;) {
			size_t vl = __riscv_vsetvl_e32m4(v_dim - j);
			vfloat32m4_t sv = __riscv_vfmul_vf_f32m4(
				__riscv_vle32_v_f32m4(srow + j, vl), decay, vl);
			vfloat32m4_t kv = __riscv_vle32_v_f32m4(kv_out + j, vl);

			__riscv_vse32_v_f32m4(srow + j, sv, vl);
			__riscv_vse32_v_f32m4(kv_out + j,
					      __riscv_vfmacc_vf_f32m4(kv, ki, sv, vl), vl);
			j += (uint32_t)vl;
		}
	}
}

void zllm_rvv_deltanet_pass2(float *s_state, const float *k, const float *delta,
			     const float *q, float *o_out, uint32_t k_dim, uint32_t v_dim)
{
	memset(o_out, 0, (size_t)v_dim * sizeof(float));
	for (uint32_t i = 0U; i < k_dim; ++i) {
		float *srow = s_state + (size_t)i * v_dim;
		float ki = k[i];
		float qi = q[i];

		for (uint32_t j = 0U; j < v_dim;) {
			size_t vl = __riscv_vsetvl_e32m4(v_dim - j);
			vfloat32m4_t sv = __riscv_vfmacc_vf_f32m4(
				__riscv_vle32_v_f32m4(srow + j, vl), ki,
				__riscv_vle32_v_f32m4(delta + j, vl), vl);
			vfloat32m4_t ov = __riscv_vle32_v_f32m4(o_out + j, vl);

			__riscv_vse32_v_f32m4(srow + j, sv, vl);
			__riscv_vse32_v_f32m4(o_out + j,
					      __riscv_vfmacc_vf_f32m4(ov, qi, sv, vl), vl);
			j += (uint32_t)vl;
		}
	}
}

void zllm_rvv_sgemm_rows_nn(const float *A, const float *B, float *C,
			    uint32_t m0, uint32_t m1, uint32_t N, uint32_t K,
			    bool beta_one)
{
	for (uint32_t i = m0; i < m1; ++i) {
		const float *arow = A + (size_t)i * K;
		float *crow = C + (size_t)i * N;

		for (uint32_t j = 0U; j < N;) {
			size_t vl = __riscv_vsetvl_e32m4(N - j);
			vfloat32m4_t acc = beta_one ? __riscv_vle32_v_f32m4(crow + j, vl)
						    : __riscv_vfmv_v_f_f32m4(0.0f, vl);

			for (uint32_t k = 0U; k < K; ++k) {
				vfloat32m4_t bv = __riscv_vle32_v_f32m4(B + (size_t)k * N + j, vl);

				acc = __riscv_vfmacc_vf_f32m4(acc, arow[k], bv, vl);
			}
			__riscv_vse32_v_f32m4(crow + j, acc, vl);
			j += (uint32_t)vl;
		}
	}
}

void zllm_rvv_sgemm_rows_nt(const float *A, const float *B, float *C,
			    uint32_t m0, uint32_t m1, uint32_t N, uint32_t K,
			    bool beta_one)
{
	for (uint32_t i = m0; i < m1; ++i) {
		const float *arow = A + (size_t)i * K;
		float *crow = C + (size_t)i * N;

		for (uint32_t j = 0U; j < N; ++j) {
			float acc = zllm_rvv_dot_f32(arow, B + (size_t)j * K, K);

			crow[j] = beta_one ? (crow[j] + acc) : acc;
		}
	}
}

void zllm_rvv_sgemm_rows_tn(const float *A, const float *B, float *C,
			    uint32_t m0, uint32_t m1, uint32_t M, uint32_t N, uint32_t K,
			    bool beta_one)
{
	for (uint32_t i = m0; i < m1; ++i) {
		float *crow = C + (size_t)i * N;

		for (uint32_t j = 0U; j < N;) {
			size_t vl = __riscv_vsetvl_e32m4(N - j);
			vfloat32m4_t acc = beta_one ? __riscv_vle32_v_f32m4(crow + j, vl)
						    : __riscv_vfmv_v_f_f32m4(0.0f, vl);

			for (uint32_t k = 0U; k < K; ++k) {
				vfloat32m4_t bv = __riscv_vle32_v_f32m4(B + (size_t)k * N + j, vl);

				acc = __riscv_vfmacc_vf_f32m4(acc, A[(size_t)k * M + i], bv, vl);
			}
			__riscv_vse32_v_f32m4(crow + j, acc, vl);
			j += (uint32_t)vl;
		}
	}
}
