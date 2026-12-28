#pragma once
#include "ggml-backend-impl.h"
#include "ggml-cpu-impl.h"
#include "ggml.h"

#ifdef __cplusplus
#    include <vector>
extern "C" {
#endif

// return true if op part of extra "accelerator"
bool ggml_cpu_extra_compute_forward(struct ggml_compute_params * params, struct ggml_tensor * op);

// one or two matrix multiplications with the same src[1] and the same shapes, to compute in one pass
struct ggml_cpu_mul_mat_group {
    int                  n_ops;
    struct ggml_tensor * ops[2];
    // dst[i] = ops[i] + lora_scale[i] * lora_b[i] * (lora_a[i] * src[1]), dst[i] == ops[i] if there is no LoRA adapter
    struct ggml_tensor * dst[2];
    const struct ggml_tensor * lora_a[2];
    const struct ggml_tensor * lora_b[2];
    float                lora_scale[2];
    struct ggml_tensor * glu; // GEGLU of dst[0] and dst[1], or NULL
};

#define GGML_CPU_LORA_MAX_RANK 64

// return false if not supported, the result does not depend on the thread
bool ggml_cpu_extra_compute_forward_mul_mat_group(struct ggml_compute_params * params, const struct ggml_cpu_mul_mat_group * group);

// experiment switches, bits of the environment variable GGML_CPU_TRY (default 0: all off)
enum ggml_cpu_try_bits {
    GGML_CPU_TRY_SPLIT_QUANT = 1,  // split activation quantization between threads, one barrier less, fewer and finer chunks
    GGML_CPU_TRY_PAIR        = 2,  // two MUL_MATs of the same input together
    GGML_CPU_TRY_GEGLU       = 4,  // GEGLU: split the columns when there are few rows
    GGML_CPU_TRY_TOP_K       = 8,  // TOP_K of one long row in all threads
    GGML_CPU_TRY_FA_BLOCKS   = 16, // split-KV flash attention: blocks of 16 cells
    GGML_CPU_TRY_STATIC      = 32, // MUL_MAT: a fixed range of rows per thread, no chunk counter
    GGML_CPU_TRY_UP_GATE     = 64, // MUL_MAT + MUL_MAT + GEGLU in one pass (needs PAIR and STATIC)
    GGML_CPU_TRY_LORA        = 128, // MUL_MAT with its LoRA adapter (A, B, SCALE, ADD) in one pass (needs PAIR and STATIC)
    GGML_CPU_TRY_QUEUE       = 256, // MUL_MAT with many rows: ranges from the chunk counter instead of the fixed ones
    GGML_CPU_TRY_FA_QT       = 512, // flash attention of many rows: transpose the Q tile once, not every K tile
};
int ggml_cpu_try(void);
bool ggml_cpu_extra_work_size(int n_threads, const struct ggml_tensor * op, size_t * size);

#ifdef __cplusplus
}

namespace ggml::cpu {
// register in tensor->extra
class tensor_traits {
  public:
    virtual ~tensor_traits();
    virtual bool work_size(int n_threads, const struct ggml_tensor * op, size_t & size)        = 0;
    virtual bool compute_forward(struct ggml_compute_params * params, struct ggml_tensor * op) = 0;

    // all ops use these traits; the result must not depend on the thread
    virtual bool compute_forward_mul_mat_group(struct ggml_compute_params * /* params */,
                                               const struct ggml_cpu_mul_mat_group * /* group */) {
        return false;
    }
};

class extra_buffer_type {
  public:
    virtual ~extra_buffer_type();
    virtual bool            supports_op(ggml_backend_dev_t dev, const struct ggml_tensor * op) = 0;
    virtual tensor_traits * get_tensor_traits(const struct ggml_tensor * op)                   = 0;
};
}  // namespace ggml::cpu

// implemented in ggml-cpu.cpp.
std::vector<ggml_backend_buffer_type_t> & ggml_backend_cpu_get_extra_buffer_types();

#endif
