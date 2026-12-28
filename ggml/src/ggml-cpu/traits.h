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
// compute two matrix multiplications with the same src[1] and the same shapes together, return false if not supported
// glu: GEGLU of the two results to compute in the same pass, or NULL
bool ggml_cpu_extra_compute_forward_mul_mat_pair(struct ggml_compute_params * params, struct ggml_tensor * op0, struct ggml_tensor * op1, struct ggml_tensor * glu);

// experiment switches, bits of the environment variable GGML_CPU_TRY (default 0: all off)
enum ggml_cpu_try_bits {
    GGML_CPU_TRY_SPLIT_QUANT = 1,  // split activation quantization between threads, one barrier less, fewer and finer chunks
    GGML_CPU_TRY_PAIR        = 2,  // two MUL_MATs of the same input together
    GGML_CPU_TRY_GEGLU       = 4,  // GEGLU: split the columns when there are few rows
    GGML_CPU_TRY_TOP_K       = 8,  // TOP_K of one long row in all threads
    GGML_CPU_TRY_FA_BLOCKS   = 16, // split-KV flash attention: blocks of 16 cells
    GGML_CPU_TRY_STATIC      = 32, // MUL_MAT: a fixed range of rows per thread, no chunk counter
    GGML_CPU_TRY_UP_GATE     = 64, // MUL_MAT + MUL_MAT + GEGLU in one pass (needs PAIR and STATIC)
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

    // both ops use these traits; the result must not depend on the thread
    virtual bool compute_forward_mul_mat_pair(struct ggml_compute_params * /* params */,
                                              struct ggml_tensor * /* op0 */,
                                              struct ggml_tensor * /* op1 */,
                                              struct ggml_tensor * /* glu */) {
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
