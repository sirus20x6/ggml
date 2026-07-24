#pragma once

#include "common.cuh"

bool ggml_cuda_int8_convrot_device_supported(int cc);

void ggml_cuda_op_mul_mat_int8_convrot(
    ggml_backend_cuda_context& ctx,
    const ggml_tensor* src0,
    const ggml_tensor* src1,
    ggml_tensor* dst,
    const char* src0_dd_i,
    const float* src1_ddf_i,
    const char* src1_ddq_i,
    float* dst_dd_i,
    int64_t row_low,
    int64_t row_high,
    int64_t src1_ncols,
    int64_t src1_padded_row_size,
    cudaStream_t stream);
