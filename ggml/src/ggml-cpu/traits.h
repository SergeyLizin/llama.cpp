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
    bool                 glu_only; // only the GLU reads dst[0] and dst[1], they do not have to be written
};

#define GGML_CPU_LORA_MAX_RANK 64

// return false if not supported, the result does not depend on the thread
bool ggml_cpu_extra_compute_forward_mul_mat_group(struct ggml_compute_params * params, const struct ggml_cpu_mul_mat_group * group);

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
