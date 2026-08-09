/*
 * The activation rotation/quantization and dequantization order in this file
 * follows comfy-kitchen v0.2.22, int8_linear.cu and cublas_gemm_int8.cu.
 *
 * SPDX-FileCopyrightText: Copyright (c) 2025 Comfy Org. All rights reserved.
 * SPDX-FileCopyrightText: Copyright (c) 2025 NVIDIA CORPORATION & AFFILIATES.
 * SPDX-License-Identifier: Apache-2.0
 */

#include "int8-convrot.cuh"

#include <cfloat>
#include <cinttypes>
#include <climits>
#include <cstdint>
#include <limits>

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

namespace {

    constexpr int kWarpSize  = 32;
    constexpr int kGroupSize = 256;

    __device__ __forceinline__ float warp_reduce_max(float value) {
        for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
            value = fmaxf(value, __shfl_down_sync(0xffffffff, value, offset));
        }
        return value;
    }

    template <int NumWarps>
    __device__ __forceinline__ float block_reduce_max(
        float value,
        float* warp_smem,
        float* block_smem) {
        const int lane = threadIdx.x & (kWarpSize - 1);
        const int warp = threadIdx.x >> 5;
        value          = warp_reduce_max(value);
        if (lane == 0) {
            warp_smem[warp] = value;
        }
        __syncthreads();
        if (warp == 0) {
            float total = lane < NumWarps ? warp_smem[lane] : 0.0f;
            total       = warp_reduce_max(total);
            if (lane == 0) {
                *block_smem = total;
            }
        }
        __syncthreads();
        return *block_smem;
    }

    template <int Stride>
    __device__ __forceinline__ void convrot_stage64(
        const float* src,
        float* dst,
        int lane) {
        const int base         = (lane % Stride) + (lane / Stride) * (4 * Stride);
        const float x0         = src[base];
        const float x1         = src[base + Stride];
        const float x2         = src[base + 2 * Stride];
        const float x3         = src[base + 3 * Stride];
        dst[base]              = 0.5f * (x0 + x1 + x2 - x3);
        dst[base + Stride]     = 0.5f * (x0 + x1 - x2 + x3);
        dst[base + 2 * Stride] = 0.5f * (x0 - x1 + x2 + x3);
        dst[base + 3 * Stride] = 0.5f * (-x0 + x1 + x2 + x3);
    }

    template <int Stride>
    __device__ __forceinline__ float convrot_stage64_store_absmax(
        const float* src,
        float* dst,
        int lane) {
        const int base         = (lane % Stride) + (lane / Stride) * (4 * Stride);
        const float x0         = src[base];
        const float x1         = src[base + Stride];
        const float x2         = src[base + 2 * Stride];
        const float x3         = src[base + 3 * Stride];
        const float y0         = 0.5f * (x0 + x1 + x2 - x3);
        const float y1         = 0.5f * (x0 + x1 - x2 + x3);
        const float y2         = 0.5f * (x0 - x1 + x2 + x3);
        const float y3         = 0.5f * (-x0 + x1 + x2 + x3);
        dst[base]              = y0;
        dst[base + Stride]     = y1;
        dst[base + 2 * Stride] = y2;
        dst[base + 3 * Stride] = y3;
        return fmaxf(fmaxf(fabsf(y0), fabsf(y1)),
                     fmaxf(fabsf(y2), fabsf(y3)));
    }

    template <int BlockThreads>
    __global__ void quantize_bf16_convrot64(
        const float* input,
        int8_t* output,
        float* scales,
        int k) {
        constexpr int group_threads    = 64;
        constexpr int groups_in_flight = BlockThreads / group_threads;
        constexpr int num_warps        = BlockThreads / kWarpSize;

        extern __shared__ float smem[];
        float* rotated_row = smem;
        float* temporary   = smem + k;
        __shared__ float warp_smem[num_warps];
        __shared__ float block_smem;

        const int row            = static_cast<int>(blockIdx.x);
        const int tid            = threadIdx.x;
        const int slot           = tid / group_threads;
        const int lane           = tid % group_threads;
        const int64_t row_offset = static_cast<int64_t>(row) * k;
        const int num_groups     = k / kGroupSize;
        float* buf0              = temporary + slot * (2 * kGroupSize);
        float* buf1              = buf0 + kGroupSize;
        float abs_max            = 0.0f;

        const int iterations =
            (num_groups + groups_in_flight - 1) / groups_in_flight;
        for (int iteration = 0; iteration < iterations; ++iteration) {
            const int group            = iteration * groups_in_flight + slot;
            const bool active          = group < num_groups;
            const int base             = lane * 4;
            const int group_col        = group * kGroupSize;
            const int64_t input_offset = row_offset + group_col + base;

            // Comfy's mixed-precision Linear receives BF16. ggml's graph stores
            // activations as F32, so recreate that boundary before H256.
            const float x0 = active ? __bfloat162float(__float2bfloat16_rn(input[input_offset])) : 0.0f;
            const float x1 = active ? __bfloat162float(__float2bfloat16_rn(input[input_offset + 1])) : 0.0f;
            const float x2 = active ? __bfloat162float(__float2bfloat16_rn(input[input_offset + 2])) : 0.0f;
            const float x3 = active ? __bfloat162float(__float2bfloat16_rn(input[input_offset + 3])) : 0.0f;
            buf1[base]     = 0.5f * (x0 + x1 + x2 - x3);
            buf1[base + 1] = 0.5f * (x0 + x1 - x2 + x3);
            buf1[base + 2] = 0.5f * (x0 - x1 + x2 + x3);
            buf1[base + 3] = 0.5f * (-x0 + x1 + x2 + x3);
            __syncthreads();

            convrot_stage64<4>(buf1, buf0, lane);
            __syncthreads();
            convrot_stage64<16>(buf0, buf1, lane);
            __syncthreads();
            if (active) {
                abs_max = fmaxf(
                    abs_max,
                    convrot_stage64_store_absmax<64>(
                        buf1, rotated_row + group_col, lane));
            }
            __syncthreads();
        }

        abs_max = block_reduce_max<num_warps>(
            abs_max, warp_smem, &block_smem);
        const float scale = fmaxf(
            fminf(abs_max, 3.38953139e38f) * (1.0f / 127.0f),
            1.0e-30f);
        if (tid == 0) {
            scales[row] = scale;
        }

        // These two BF16 conversions reproduce quant_div_float_to_float<BF16>:
        // both the rotated activation and its row scale are rounded before divide,
        // and the quotient is rounded again before nearbyintf (ties to even).
        const float scale_bf16 =
            __bfloat162float(__float2bfloat16_rn(scale));
        for (int col = tid; col < k; col += BlockThreads) {
            const int64_t index = row_offset + col;
            const float value_bf16 =
                __bfloat162float(__float2bfloat16_rn(rotated_row[col]));
            const float quotient_bf16 = __bfloat162float(
                __float2bfloat16_rn(value_bf16 / scale_bf16));
            float quantized = nearbyintf(quotient_bf16);
            quantized       = fminf(127.0f, fmaxf(-128.0f, quantized));
            output[index]   = static_cast<int8_t>(quantized);
        }
    }

    __global__ void dequantize_i32_to_bf16_f32(
        const int32_t* input,
        const float* activation_scales,
        const float* weight_scales,
        float* output,
        int64_t elements,
        int n) {
        const int64_t index =
            static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
        if (index >= elements) {
            return;
        }
        const int col     = static_cast<int>(index % n);
        const int row     = static_cast<int>(index / n);
        const float value = static_cast<float>(input[index]) *
                            activation_scales[row] * weight_scales[col];
        output[index] =
            __bfloat162float(__float2bfloat16_rn(value));
    }

    template <int WarpsPerBlock>
    __global__ void gemv_dequantize_bf16_f32(
        const int8_t* input,
        const int8_t* weight,
        const float* activation_scale,
        const float* weight_scales,
        float* output,
        int n,
        int k) {
        const int lane = threadIdx.x & (kWarpSize - 1);
        const int warp = threadIdx.x >> 5;
        const int row  = static_cast<int>(blockIdx.x) * WarpsPerBlock + warp;
        if (row >= n) {
            return;
        }
        const int* input4  = reinterpret_cast<const int*>(input);
        const int* weight4 = reinterpret_cast<const int*>(
            weight + static_cast<int64_t>(row) * k);
        int accumulator = 0;
        for (int index = lane; index < k / 4; index += kWarpSize) {
            accumulator = __dp4a(input4[index], weight4[index], accumulator);
        }
        for (int offset = kWarpSize / 2; offset > 0; offset >>= 1) {
            accumulator += __shfl_down_sync(0xffffffff, accumulator, offset);
        }
        if (lane == 0) {
            const float value = static_cast<float>(accumulator) *
                                activation_scale[0] * weight_scales[row];
            output[row] =
                __bfloat162float(__float2bfloat16_rn(value));
        }
    }

    struct int8_matmul_descriptors {
        cublasLtMatmulDesc_t operation        = nullptr;
        cublasLtMatrixLayout_t weight         = nullptr;
        cublasLtMatrixLayout_t activation     = nullptr;
        cublasLtMatrixLayout_t output         = nullptr;
        cublasLtMatmulPreference_t preference = nullptr;

        ~int8_matmul_descriptors() {
            if (preference != nullptr) {
                CUBLAS_CHECK(cublasLtMatmulPreferenceDestroy(preference));
            }
            if (output != nullptr) {
                CUBLAS_CHECK(cublasLtMatrixLayoutDestroy(output));
            }
            if (activation != nullptr) {
                CUBLAS_CHECK(cublasLtMatrixLayoutDestroy(activation));
            }
            if (weight != nullptr) {
                CUBLAS_CHECK(cublasLtMatrixLayoutDestroy(weight));
            }
            if (operation != nullptr) {
                CUBLAS_CHECK(cublasLtMatmulDescDestroy(operation));
            }
        }
    };

    template <int BlockThreads>
    void launch_quantize(
        const float* input,
        int8_t* output,
        float* scales,
        int64_t rows,
        int k,
        cudaStream_t stream) {
        constexpr int groups_in_flight = BlockThreads / 64;
        const size_t shared_bytes =
            (static_cast<size_t>(k) +
             groups_in_flight * 2 * kGroupSize) *
            sizeof(float);
        CUDA_CHECK(cudaFuncSetAttribute(
            quantize_bf16_convrot64<BlockThreads>,
            cudaFuncAttributeMaxDynamicSharedMemorySize,
            static_cast<int>(shared_bytes)));
        quantize_bf16_convrot64<BlockThreads><<<
            static_cast<unsigned int>(rows), BlockThreads, shared_bytes, stream>>>(
            input, output, scales, k);
    }

    static uint32_t cublaslt_pointer_alignment(const void* pointer) {
        GGML_ASSERT(pointer != nullptr);
        const uintptr_t address = reinterpret_cast<uintptr_t>(pointer);
        uint32_t alignment      = 1;
        while (alignment < 256 && address % (alignment * 2) == 0) {
            alignment *= 2;
        }
        return alignment;
    }

    template <typename T>
    static T* align_cublaslt_pointer(uint8_t* storage) {
        GGML_ASSERT(storage != nullptr);
        constexpr uintptr_t alignment = 256;
        const uintptr_t address       = reinterpret_cast<uintptr_t>(storage);
        return reinterpret_cast<T*>(
            (address + alignment - 1) & ~(alignment - 1));
    }

}  // namespace

bool ggml_cuda_int8_convrot_device_supported(int cc) {
    // The exact numerical oracle and deployment target are Blackwell. Widen
    // only after another architecture passes the same byte-level oracle.
    return cc >= GGML_CUDA_CC_BLACKWELL && cc < GGML_CUDA_CC_RUBIN;
}

void ggml_cuda_op_mul_mat_int8_convrot(
    ggml_backend_cuda_context& ctx,
    const ggml_tensor* src0,
    const ggml_tensor* src1,
    ggml_tensor* dst,
    const char* src0_dd_i,
    const float* src1_ddf_i,
    const char*,
    float* dst_dd_i,
    int64_t row_low,
    int64_t row_high,
    int64_t src1_ncols,
    int64_t,
    cudaStream_t stream) {
    const int64_t k = src0->ne[0];
    const int64_t n = row_high - row_low;
    const int64_t m = src1_ncols;
    GGML_ASSERT(src0->type == GGML_TYPE_I8_CONVROT);
    GGML_ASSERT(src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(row_low == 0 && row_high == src0->ne[1]);
    GGML_ASSERT(k >= kGroupSize && k % kGroupSize == 0 &&
                k <= 16384 && k <= INT_MAX);
    GGML_ASSERT(n > 0 && n <= INT_MAX && m > 0 && m <= INT_MAX);
    GGML_ASSERT(k % 4 == 0 && n % 4 == 0);
    GGML_ASSERT(ggml_is_contiguous(src0) &&
                ggml_is_contiguous(src1) &&
                ggml_is_contiguous(dst));
    GGML_ASSERT(src0->view_src == nullptr && dst->view_src == nullptr);
    GGML_ASSERT(src1->view_src == nullptr || src1->view_offs % 16 == 0);
    const ggml_tensor* weight_scales = dst->src[2];
    GGML_ASSERT(weight_scales != nullptr &&
                weight_scales->type == GGML_TYPE_F32 &&
                ggml_nelements(weight_scales) == n &&
                ggml_is_contiguous(weight_scales) &&
                weight_scales->data != nullptr);

    const int device = ggml_cuda_get_device();
    GGML_ASSERT(ggml_cuda_int8_convrot_device_supported(
        ggml_cuda_info().devices[device].cc));

    ggml_cuda_pool_alloc<int8_t> quantized_activation(
        ctx.pool(device), static_cast<size_t>(m * k));
    ggml_cuda_pool_alloc<float> activation_scales(
        ctx.pool(device), static_cast<size_t>(m));
    if (m == 1) {
        launch_quantize<512>(
            src1_ddf_i, quantized_activation.get(),
            activation_scales.get(), m, static_cast<int>(k), stream);
    } else if (k == 256) {
        launch_quantize<64>(
            src1_ddf_i, quantized_activation.get(),
            activation_scales.get(), m, static_cast<int>(k), stream);
    } else if (k == 2560) {
        launch_quantize<640>(
            src1_ddf_i, quantized_activation.get(),
            activation_scales.get(), m, static_cast<int>(k), stream);
    } else if (k == 6144) {
        launch_quantize<768>(
            src1_ddf_i, quantized_activation.get(),
            activation_scales.get(), m, static_cast<int>(k), stream);
    } else {
        launch_quantize<1024>(
            src1_ddf_i, quantized_activation.get(),
            activation_scales.get(), m, static_cast<int>(k), stream);
    }
    CUDA_CHECK(cudaGetLastError());

    if (m == 1) {
        constexpr int warps_per_block = 8;
        gemv_dequantize_bf16_f32<warps_per_block><<<
            static_cast<unsigned int>((n + warps_per_block - 1) /
                                      warps_per_block),
            warps_per_block * kWarpSize, 0, stream>>>(
            quantized_activation.get(),
            reinterpret_cast<const int8_t*>(src0_dd_i),
            activation_scales.get(),
            static_cast<const float*>(weight_scales->data),
            dst_dd_i,
            static_cast<int>(n),
            static_cast<int>(k));
        CUDA_CHECK(cudaGetLastError());
        return;
    }

    const size_t accumulator_bytes =
        static_cast<size_t>(m * n) * sizeof(int32_t);
    ggml_cuda_pool_alloc<uint8_t> accumulator_storage(
        ctx.pool(device), accumulator_bytes + 255);
    int32_t* accumulator =
        align_cublaslt_pointer<int32_t>(accumulator_storage.get());
    constexpr size_t workspace_bytes = 32u * 1024u * 1024u;
    ggml_cuda_pool_alloc<uint8_t> workspace_storage(
        ctx.pool(device), workspace_bytes + 255);
    uint8_t* workspace =
        align_cublaslt_pointer<uint8_t>(workspace_storage.get());
    int8_matmul_descriptors descriptors;
    CUBLAS_CHECK(cublasLtMatmulDescCreate(
        &descriptors.operation, CUBLAS_COMPUTE_32I, CUDA_R_32I));
    const cublasOperation_t transpose_weight = CUBLAS_OP_T;
    const cublasOperation_t keep_activation  = CUBLAS_OP_N;
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
        descriptors.operation, CUBLASLT_MATMUL_DESC_TRANSA,
        &transpose_weight, sizeof(transpose_weight)));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
        descriptors.operation, CUBLASLT_MATMUL_DESC_TRANSB,
        &keep_activation, sizeof(keep_activation)));
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(
        &descriptors.weight, CUDA_R_8I, k, n, k));
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(
        &descriptors.activation, CUDA_R_8I, k, m, k));
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(
        &descriptors.output, CUDA_R_32I, n, m, n));
    CUBLAS_CHECK(cublasLtMatmulPreferenceCreate(&descriptors.preference));
    size_t preferred_workspace = workspace_bytes;
    CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(
        descriptors.preference,
        CUBLASLT_MATMUL_PREF_MAX_WORKSPACE_BYTES,
        &preferred_workspace,
        sizeof(preferred_workspace)));
    // cuBLASLt's heuristic assumes 256-byte operands unless told otherwise.
    // ggml CUDA model buffers guarantee 128-byte alignment, and individual
    // packed tensors can therefore begin at 128 mod 256.  Selecting an
    // algorithm under the default promise and then passing such a tensor
    // makes cublasLtMatmul reject the otherwise valid INT8 GEMM at runtime.
    const uint32_t weight_alignment =
        cublaslt_pointer_alignment(src0_dd_i);
    const uint32_t activation_alignment =
        cublaslt_pointer_alignment(quantized_activation.get());
    const uint32_t output_alignment =
        cublaslt_pointer_alignment(accumulator);
    CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(
        descriptors.preference,
        CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_A_BYTES,
        &weight_alignment,
        sizeof(weight_alignment)));
    CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(
        descriptors.preference,
        CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_B_BYTES,
        &activation_alignment,
        sizeof(activation_alignment)));
    CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(
        descriptors.preference,
        CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_C_BYTES,
        &output_alignment,
        sizeof(output_alignment)));
    CUBLAS_CHECK(cublasLtMatmulPreferenceSetAttribute(
        descriptors.preference,
        CUBLASLT_MATMUL_PREF_MIN_ALIGNMENT_D_BYTES,
        &output_alignment,
        sizeof(output_alignment)));
    cublasLtMatmulHeuristicResult_t heuristic = {};
    int returned                              = 0;
    CUBLAS_CHECK(cublasLtMatmulAlgoGetHeuristic(
        ctx.cublaslt_handle(device),
        descriptors.operation,
        descriptors.weight,
        descriptors.activation,
        descriptors.output,
        descriptors.output,
        descriptors.preference,
        1,
        &heuristic,
        &returned));
    GGML_ASSERT(returned == 1);
    const int32_t alpha = 1;
    const int32_t beta  = 0;
    const cublasStatus_t matmul_status = cublasLtMatmul(
        ctx.cublaslt_handle(device),
        descriptors.operation,
        &alpha,
        src0_dd_i,
        descriptors.weight,
        quantized_activation.get(),
        descriptors.activation,
        &beta,
        accumulator,
        descriptors.output,
        accumulator,
        descriptors.output,
        &heuristic.algo,
        workspace,
        workspace_bytes,
        stream);
    if (matmul_status != CUBLAS_STATUS_SUCCESS) {
        GGML_LOG_ERROR(
            "native INT8 ConvRot cuBLASLt matmul failed on CUDA%d: "
            "status=%d, M=%" PRId64 ", N=%" PRId64 ", K=%" PRId64
            ", align(A/B/C)=%u/%u/%u\n",
            device,
            static_cast<int>(matmul_status),
            m,
            n,
            k,
            weight_alignment,
            activation_alignment,
            output_alignment);
        CUBLAS_CHECK(matmul_status);
    }

    constexpr int threads  = 256;
    const int64_t elements = m * n;
    dequantize_i32_to_bf16_f32<<<
        static_cast<unsigned int>((elements + threads - 1) / threads),
        threads, 0, stream>>>(
        accumulator,
        activation_scales.get(),
        static_cast<const float*>(weight_scales->data),
        dst_dd_i,
        elements,
        static_cast<int>(n));
    CUDA_CHECK(cudaGetLastError());
}

#else

bool ggml_cuda_int8_convrot_device_supported(int) {
    return false;
}

void ggml_cuda_op_mul_mat_int8_convrot(
    ggml_backend_cuda_context&,
    const ggml_tensor*,
    const ggml_tensor*,
    ggml_tensor*,
    const char*,
    const float*,
    const char*,
    float*,
    int64_t,
    int64_t,
    int64_t,
    int64_t,
    cudaStream_t) {
    GGML_ABORT("native INT8 ConvRot CUDA path is unavailable in this build");
}

#endif
