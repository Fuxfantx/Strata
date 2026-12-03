#pragma once

#include "common.h"

#ifdef __cplusplus
extern "C" {
#endif

void ggml_compute_forward_add_non_quantized(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_sub(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_mul(const struct ggml_compute_params * params, struct ggml_tensor * dst);

// x * sigmoid(gate), the gate broadcast along ne0: the port's own op, mirrored from the Vulkan shader.
void ggml_compute_forward_gated_mul(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_attn_merge(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_row_max(const struct ggml_compute_params * params, struct ggml_tensor * dst);
void ggml_compute_forward_div(const struct ggml_compute_params * params, struct ggml_tensor * dst);

#ifdef __cplusplus
}
#endif
