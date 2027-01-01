#pragma once
#include "common.h"

struct ggml_cpu_mul_mat_group;

size_t ggml_backend_amx_desired_wsize(const struct ggml_tensor * dst, int n_threads);

size_t ggml_backend_amx_get_alloc_size(const struct ggml_tensor * tensor);

void ggml_backend_amx_convert_weight(struct ggml_tensor * tensor, const void * data, size_t offset, size_t size);

// call it after the tile config of the thread was changed elsewhere
// tiles 0 and 1 (B) have 16 rows, the others (A and C) have up to 16, all are 64 bytes wide
// the int8 kernels cache their config, call reset after the last use of this one
void ggml_backend_amx_tile_config_64(int rows);
void ggml_backend_amx_reset_tile_config(void);

void ggml_backend_amx_mul_mat(const struct ggml_compute_params * params, struct ggml_tensor * dst);

// false if the group is not supported
bool ggml_backend_amx_mul_mat_group(const struct ggml_compute_params * params, const struct ggml_cpu_mul_mat_group * group);
