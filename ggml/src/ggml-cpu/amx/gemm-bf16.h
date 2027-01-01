#pragma once

#include "ggml.h"

// bf16 GEMM for the attention, the rows of A and the packed B come from F32 or F16

// false if the CPU or the build has no AMX-BF16
bool ggml_amx_bf16_init(void);

// one row of A, n is a multiple of 32
void ggml_amx_bf16_convert_row(ggml_bf16_t * dst, const void * x, ggml_type type, int64_t n);

// rows k and k + 1 of B[K, N], x1 can be NULL (zeros); K is a multiple of 32, N is a multiple of 16
// packed B: panels of 16 columns, [N/16][K/2][16][2]
void ggml_amx_bf16_pack_rows(ggml_bf16_t * dst, const void * x0, const void * x1, ggml_type type, int64_t k, int64_t K, int64_t N);

// C[M, N] = (is_acc ? C : 0) + A[M, K] * B[K, N]
void ggml_amx_bf16_gemm(float * C, int64_t ldc, const ggml_bf16_t * A, int64_t lda, const ggml_bf16_t * B, int64_t M, int64_t K, int64_t N, bool is_acc);
