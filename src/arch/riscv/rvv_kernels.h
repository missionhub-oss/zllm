/*
 * Copyright (c) 2026 Process Mission
 *
 * SPDX-License-Identifier: Apache-2.0
 */

#ifndef ZLLM_ARCH_RISCV_RVV_KERNELS_H
#define ZLLM_ARCH_RISCV_RVV_KERNELS_H

#include <stdbool.h>
#include <stddef.h>
#include <stdint.h>

void zllm_rvv_rope_apply(float *vecs, const float *cos_tab, const float *sin_tab,
			 uint32_t n_heads, uint32_t head_dim);
void zllm_rvv_softmax_inplace(float *x, uint32_t n);
void zllm_rvv_silu_mul_to(float *dst, const float *gate, const float *up, uint32_t n);
void zllm_rvv_relu2_glu_to(float *dst, const float *gate, const float *up, uint32_t n);
void zllm_rvv_rmsnorm_scale_f32(float *out, const float *x, const float *w,
				float scale, bool add_one, uint32_t n);
void zllm_rvv_axpy_f32(float *dst, const float *src, float alpha, uint32_t n);
uint32_t zllm_rvv_max_logit_range(const float *logits, uint32_t first,
				  uint32_t end, uint32_t best);

float zllm_rvv_dot_f32(const float *a, const float *b, uint32_t n);
float zllm_rvv_dot_i8_f32_32(const int8_t *q8, const float *x);
double zllm_rvv_sum_sq_f32(const float *x, uint32_t n);
void zllm_rvv_fwht_butterfly_f32(float *buf, uint32_t n, float norm);

void zllm_rvv_quantize_q8_32(const float *x, int8_t *xq, float *xs, float *xsum, uint32_t k);
float zllm_rvv_dot_q8_0_q8(const void *row, const int8_t *xq, const float *xs, uint32_t k);
float zllm_rvv_dot_asmbin_q8_v2_q8(const void *row, const int8_t *xq, const float *xs, uint32_t k);
float zllm_rvv_dot_asmbin_q8_v1_q8(const void *row, const int8_t *xq, const float *xs, uint32_t k);
float zllm_rvv_dot_q4_0_q8(const void *row, const int8_t *xq, const float *xs, uint32_t k);
float zllm_rvv_dot_asmbin_q4_v4_q8(const void *row, const int8_t *xq, const float *xs, uint32_t k);
float zllm_rvv_dot_q4_k_q8(const void *row, const int8_t *xq, const float *xs,
			   const float *xsum, uint32_t k);
float zllm_rvv_dot_v4_q4k_q8(const void *row, const int8_t *xq, const float *xs,
			     const float *xsum, uint32_t k);
float zllm_rvv_dot_q6_k_q8(const void *row, const int8_t *xq, const float *xs, uint32_t k);
float zllm_rvv_dot_tq2_0_q8(const void *row, const int8_t *xq, const float *xs, uint32_t k);
float zllm_rvv_dot_q1_0_f32(const void *row, const float *x, uint32_t k);
float zllm_rvv_dot_f16_f32(const void *row, const float *x, uint32_t k);
float zllm_rvv_dot_bf16_f32(const void *row, const float *x, uint32_t k);

void zllm_rvv_deltanet_pass1(float *s_state, const float *k, float decay,
			     float *kv_out, uint32_t k_dim, uint32_t v_dim);
void zllm_rvv_deltanet_pass2(float *s_state, const float *k, const float *delta,
			     const float *q, float *o_out, uint32_t k_dim, uint32_t v_dim);

void zllm_rvv_sgemm_rows_nn(const float *A, const float *B, float *C,
			    uint32_t m0, uint32_t m1, uint32_t N, uint32_t K,
			    bool beta_one);
void zllm_rvv_sgemm_rows_nt(const float *A, const float *B, float *C,
			    uint32_t m0, uint32_t m1, uint32_t N, uint32_t K,
			    bool beta_one);
void zllm_rvv_sgemm_rows_tn(const float *A, const float *B, float *C,
			    uint32_t m0, uint32_t m1, uint32_t M, uint32_t N, uint32_t K,
			    bool beta_one);

void zllm_rvv_quantize_x_q8_0(const float *x, int8_t *xq, float *xs, uint64_t K);
void zllm_rvv_dequant_row_q8_0(const void *row_ptr, float *out, uint64_t K, uint32_t is_fp16);
void zllm_rvv_matmul_q8_0_v2_range(const void *W, const int8_t *xq, const float *xs,
				   float *out, uint64_t K, uint64_t r0, uint64_t r1);
void zllm_rvv_matmul_q8_0_v1_range(const void *W, const int8_t *xq, const float *xs,
				   float *out, uint64_t K, uint64_t r0, uint64_t r1);
void zllm_rvv_matmul_q8_0_v2_packed(const void *W, const int8_t *xq, const float *xs,
				    float *out, uint64_t K, uint64_t r0, uint64_t r1);
void zllm_rvv_matmul_q8_0_packed_b4(const void *W, const int8_t *xq, const float *xs4,
				    float *out, uint64_t K, uint64_t r0, uint64_t r1, uint64_t ldo);
void zllm_rvv_attention_values_128(float *out, const float *values, const float *scores,
				   uint64_t count);
void zllm_rvv_vec_add(float *dst, const float *src, uint64_t n);
void zllm_rvv_rmsnorm(float *out, const float *x, const float *w, uint64_t n, float eps);
void zllm_rvv_rmsnorm_add(float *out, float *x, const float *w, uint64_t n,
			  const float *residual, float eps);

#endif /* ZLLM_ARCH_RISCV_RVV_KERNELS_H */
