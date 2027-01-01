#include "gemm-bf16.h"

#include "amx.h"
#include "mmq.h"

#include <algorithm>
#include <cstring>

#if defined(__AMX_BF16__) && defined(__AMX_INT8__) && defined(__AVX512BF16__) && defined(__AVX512VNNI__)

#include <immintrin.h>

bool ggml_amx_bf16_init(void) {
    return ggml_backend_amx_buffer_type() != nullptr;
}

static inline __m512 load_16(const void * x, ggml_type type, int64_t i) {
    return type == GGML_TYPE_F16 ? _mm512_cvtph_ps(_mm256_loadu_si256((const __m256i *) ((const ggml_fp16_t *) x + i)))
                                 : _mm512_loadu_ps((const float *) x + i);
}

static inline __m256i to_bf16(__m512 x) {
    return (__m256i) _mm512_cvtneps_pbh(x);
}

void ggml_amx_bf16_convert_row(ggml_bf16_t * dst, const void * x, ggml_type type, int64_t n) {
    for (int64_t i = 0; i < n; i += 32) {
        _mm512_storeu_si512(dst + i, (__m512i) _mm512_cvtne2ps_pbh(load_16(x, type, i + 16), load_16(x, type, i)));
    }
}

void ggml_amx_bf16_pack_rows(ggml_bf16_t * dst, const void * x0, const void * x1, ggml_type type, int64_t k, int64_t K, int64_t N) {
    for (int64_t n = 0; n < N; n += 16) {
        const __m512i lo = _mm512_cvtepu16_epi32(to_bf16(load_16(x0, type, n)));
        const __m512i hi = x1 ? _mm512_cvtepu16_epi32(to_bf16(load_16(x1, type, n))) : _mm512_setzero_si512();
        _mm512_storeu_si512(dst + n * K + k * 16, _mm512_or_si512(lo, _mm512_slli_epi32(hi, 16)));
    }
}

void ggml_amx_bf16_gemm(float * C, int64_t ldc, const ggml_bf16_t * A, int64_t lda, const ggml_bf16_t * B, int64_t M, int64_t K, int64_t N, bool is_acc) {
    const int sa = lda * sizeof(ggml_bf16_t);
    const int sc = ldc * sizeof(float);

    int rows = 0;
    for (int64_t m = 0; m < M; ) {
        // 32 rows, the rest in tiles of up to 16
        const bool two = M - m >= 32;
        const int  nr  = two ? 16 : std::min<int64_t>(16, M - m);
        if (nr != rows) {
            ggml_backend_amx_tile_config_64(nr);
            rows = nr;
        }
        const ggml_bf16_t * a = A + m * lda;
        for (int64_t n = 0; n < N; n += 32) {
            const bool twon = N - n >= 32;
            float * c = C + m * ldc + n;
            const ggml_bf16_t * b0 = B + n * K;
            const ggml_bf16_t * b1 = b0 + 16 * K;
            if (is_acc) {
                _tile_loadd(4, c, sc);
                if (twon) { _tile_loadd(6, c + 16, sc); }
                if (two)  { _tile_loadd(5, c + 16 * ldc, sc); }
                if (two && twon) { _tile_loadd(7, c + 16 * ldc + 16, sc); }
            } else {
                _tile_zero(4);
                _tile_zero(5);
                _tile_zero(6);
                _tile_zero(7);
            }
            for (int64_t k = 0; k < K; k += 32) {
                _tile_loadd(0, b0 + k * 16, 64);
                _tile_loadd(2, a + k, sa);
                _tile_dpbf16ps(4, 2, 0);
                if (twon) {
                    _tile_loadd(1, b1 + k * 16, 64);
                    _tile_dpbf16ps(6, 2, 1);
                }
                if (two) {
                    _tile_loadd(3, a + 16 * lda + k, sa);
                    _tile_dpbf16ps(5, 3, 0);
                    if (twon) {
                        _tile_dpbf16ps(7, 3, 1);
                    }
                }
            }
            _tile_stored(4, c, sc);
            if (twon) { _tile_stored(6, c + 16, sc); }
            if (two)  { _tile_stored(5, c + 16 * ldc, sc); }
            if (two && twon) { _tile_stored(7, c + 16 * ldc + 16, sc); }
        }
        m += two ? 32 : nr;
    }
    ggml_backend_amx_reset_tile_config();
}

#else

// not called without AMX-BF16
bool ggml_amx_bf16_init(void) { return false; }
void ggml_amx_bf16_convert_row(ggml_bf16_t *, const void *, ggml_type, int64_t) {}
void ggml_amx_bf16_pack_rows(ggml_bf16_t *, const void *, const void *, ggml_type, int64_t, int64_t, int64_t) {}
void ggml_amx_bf16_gemm(float *, int64_t, const ggml_bf16_t *, int64_t, const ggml_bf16_t *, int64_t, int64_t, int64_t, bool) {}

#endif
