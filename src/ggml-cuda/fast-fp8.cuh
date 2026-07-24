#pragma once

#include "common.cuh"

bool ggml_cuda_fast_fp8_device_supported(int cc);

bool ggml_cuda_comfy_stochastic_e4m3fn_requantize(
    int device,
    cudaStream_t stream,
    ggml_tensor * tensor,
    uint32_t seed,
    uint32_t cuda_thread_capacity,
    const uint8_t * round_table,
    size_t round_table_size);

void ggml_cuda_op_mul_mat_fast_fp8(
    ggml_backend_cuda_context & ctx,
    const ggml_tensor * src0,
    const ggml_tensor * src1,
    ggml_tensor * dst,
    const char * src0_dd_i,
    const float * src1_ddf_i,
    const char * src1_ddq_i,
    float * dst_dd_i,
    int64_t row_low,
    int64_t row_high,
    int64_t src1_ncols,
    int64_t src1_padded_row_size,
    cudaStream_t stream);
