#include "fast-fp8.cuh"

#include <array>
#include <cinttypes>
#include <cstdint>
#include <limits>
#include <mutex>

#if !defined(GGML_USE_HIP) && !defined(GGML_USE_MUSA)

constexpr int comfy_fp8_block_size = 256;
constexpr size_t comfy_fp8_round_table_size = size_t{1} << 24;

__device__ __forceinline__ uint4 comfy_philox4x32(
        uint64_t seed, uint32_t subsequence, uint32_t offset) {
    constexpr uint32_t m0 = 0xd2511f53u;
    constexpr uint32_t m1 = 0xcd9e8d57u;
    constexpr uint32_t w0 = 0x9e3779b9u;
    constexpr uint32_t w1 = 0xbb67ae85u;
    uint4 counter = make_uint4(offset, 0u, subsequence, 0u);
    uint32_t key0 = static_cast<uint32_t>(seed);
    uint32_t key1 = static_cast<uint32_t>(seed >> 32);
    #pragma unroll
    for (int round = 0; round < 10; ++round) {
        const uint64_t p0 = static_cast<uint64_t>(counter.x) * m0;
        const uint64_t p1 = static_cast<uint64_t>(counter.z) * m1;
        counter = make_uint4(
            static_cast<uint32_t>(p1 >> 32) ^ counter.y ^ key0,
            static_cast<uint32_t>(p1),
            static_cast<uint32_t>(p0 >> 32) ^ counter.w ^ key1,
            static_cast<uint32_t>(p0));
        if (round != 9) {
            key0 += w0;
            key1 += w1;
        }
    }
    return counter;
}

__device__ __forceinline__ float comfy_e4m3fn_to_f32(uint8_t code) {
    const bool negative = (code & 0x80u) != 0;
    const uint8_t magnitude = code & 0x7fu;
    const int exponent = (magnitude >> 3) & 0x0f;
    const int mantissa = magnitude & 0x07;
    const float value = exponent == 0
                            ? ldexpf(static_cast<float>(mantissa), -9)
                            : ldexpf(static_cast<float>(8 + mantissa),
                                    exponent - 10);
    return negative ? -value : value;
}

template <typename T>
__device__ __forceinline__ uint16_t comfy_to_f16_bits(T value);

template <>
__device__ __forceinline__ uint16_t comfy_to_f16_bits(float value) {
    return __half_as_ushort(__float2half_rn(value));
}

template <>
__device__ __forceinline__ uint16_t comfy_to_f16_bits(half value) {
    return __half_as_ushort(value);
}

template <>
__device__ __forceinline__ uint16_t comfy_to_f16_bits(nv_bfloat16 value) {
    return __half_as_ushort(__float2half_rn(__bfloat162float(value)));
}

template <typename T>
__device__ __forceinline__ T comfy_from_f32(float value);

template <>
__device__ __forceinline__ float comfy_from_f32(float value) {
    return value;
}

template <>
__device__ __forceinline__ half comfy_from_f32(float value) {
    return __float2half_rn(value);
}

template <>
__device__ __forceinline__ nv_bfloat16 comfy_from_f32(float value) {
    return __float2bfloat16_rn(value);
}

template <typename T>
__global__ void comfy_stochastic_e4m3fn_requantize_kernel(
        T * values,
        uint64_t elements,
        uint64_t seed,
        const uint8_t * round_table) {
    const uint64_t subsequence =
        static_cast<uint64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    const uint64_t grid_threads =
        static_cast<uint64_t>(gridDim.x) * blockDim.x;
    const uint64_t stride4 = grid_threads * 4;
    uint64_t base = subsequence;
    uint32_t iteration = 0;
    while (base < elements) {
        const uint4 words = comfy_philox4x32(
            seed, static_cast<uint32_t>(subsequence), iteration++);
        const uint32_t random_words[4] = {
            words.x, words.y, words.z, words.w,
        };
        #pragma unroll
        for (uint32_t component = 0; component < 4; ++component) {
            const uint64_t index =
                base + static_cast<uint64_t>(component) * grid_threads;
            if (index >= elements) break;
            const uint16_t f16_bits = comfy_to_f16_bits(values[index]);
            const size_t table_index =
                (static_cast<size_t>(f16_bits) << 8) |
                static_cast<uint8_t>(random_words[component]);
            values[index] = comfy_from_f32<T>(
                comfy_e4m3fn_to_f32(round_table[table_index]));
        }
        base += stride4;
    }
}

static std::array<uint8_t *, GGML_CUDA_MAX_DEVICES> comfy_round_tables{};
static std::mutex comfy_round_tables_mutex;

static bool comfy_get_device_round_table(
        int device,
        const uint8_t * host_table,
        size_t table_size,
        uint8_t ** device_table) {
    if (device < 0 || device >= GGML_CUDA_MAX_DEVICES ||
        host_table == nullptr || device_table == nullptr ||
        table_size != comfy_fp8_round_table_size) {
        return false;
    }
    std::lock_guard<std::mutex> lock(comfy_round_tables_mutex);
    if (comfy_round_tables[device] == nullptr) {
        ggml_cuda_set_device(device);
        uint8_t * uploaded = nullptr;
        if (cudaMalloc(reinterpret_cast<void **>(&uploaded), table_size) !=
            cudaSuccess) {
            (void) cudaGetLastError();
            return false;
        }
        if (cudaMemcpy(uploaded, host_table, table_size,
                       cudaMemcpyHostToDevice) != cudaSuccess) {
            (void) cudaGetLastError();
            (void) cudaFree(uploaded);
            return false;
        }
        comfy_round_tables[device] = uploaded;
    }
    *device_table = comfy_round_tables[device];
    return true;
}

#endif

bool ggml_cuda_comfy_stochastic_e4m3fn_requantize(
        int device,
        cudaStream_t stream,
        ggml_tensor * tensor,
        uint32_t seed,
        uint32_t cuda_thread_capacity,
        const uint8_t * round_table,
        size_t round_table_size) {
#if defined(GGML_USE_HIP) || defined(GGML_USE_MUSA)
    GGML_UNUSED(device);
    GGML_UNUSED(stream);
    GGML_UNUSED(tensor);
    GGML_UNUSED(seed);
    GGML_UNUSED(cuda_thread_capacity);
    GGML_UNUSED(round_table);
    GGML_UNUSED(round_table_size);
    return false;
#else
    if (tensor == nullptr || tensor->data == nullptr ||
        tensor->buffer == nullptr || !ggml_is_contiguous(tensor)) {
        return false;
    }
    const int64_t signed_elements = ggml_nelements(tensor);
    if (signed_elements < 0 ||
        static_cast<uint64_t>(signed_elements) >
            std::numeric_limits<uint32_t>::max()) {
        return false;
    }
    if (signed_elements == 0) return true;
    const uint64_t elements = static_cast<uint64_t>(signed_elements);
    const uint64_t capacity_blocks =
        cuda_thread_capacity / comfy_fp8_block_size;
    const uint64_t requested_blocks =
        (elements + comfy_fp8_block_size - 1) / comfy_fp8_block_size;
    const uint64_t blocks = std::min(requested_blocks, capacity_blocks);
    if (blocks == 0 ||
        blocks > static_cast<uint64_t>(
                     std::numeric_limits<unsigned int>::max())) {
        return false;
    }

    uint8_t * device_round_table = nullptr;
    if (!comfy_get_device_round_table(
            device, round_table, round_table_size, &device_round_table)) {
        return false;
    }
    ggml_cuda_set_device(device);
    const dim3 grid(static_cast<unsigned int>(blocks));
    switch (tensor->type) {
        case GGML_TYPE_F32:
            comfy_stochastic_e4m3fn_requantize_kernel<<<
                grid, comfy_fp8_block_size, 0, stream>>>(
                    static_cast<float *>(tensor->data), elements, seed,
                    device_round_table);
            break;
        case GGML_TYPE_F16:
            comfy_stochastic_e4m3fn_requantize_kernel<<<
                grid, comfy_fp8_block_size, 0, stream>>>(
                    static_cast<half *>(tensor->data), elements, seed,
                    device_round_table);
            break;
        case GGML_TYPE_BF16:
            comfy_stochastic_e4m3fn_requantize_kernel<<<
                grid, comfy_fp8_block_size, 0, stream>>>(
                    static_cast<nv_bfloat16 *>(tensor->data), elements, seed,
                    device_round_table);
            break;
        default:
            return false;
    }
    const cudaError_t launch_error = cudaGetLastError();
    return launch_error == cudaSuccess;
#endif
}

#ifdef GGML_CUDA_NATIVE_FAST_FP8

static __global__ void fast_fp8_from_f32_kernel(
        const float * src, uint8_t * dst, int64_t nelements,
        const float * activation_scale) {
    const int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index >= nelements) {
        return;
    }

    // ComfyUI selects BF16 as FLUX/Krea's manual-cast dtype on Blackwell.  The
    // activation reaches fp8_linear as BF16, so preserve that rounding point
    // even though ggml keeps graph activations in F32.
    float value = __bfloat162float(__float2bfloat16(src[index]));
    if (activation_scale != nullptr) {
        value /= *activation_scale;
    }
    // Match Comfy Kitchen's quantize_fp8_tensor_kernel. Its dynamic path uses
    // fminf/fmaxf unconditionally (including their CUDA NaN selection rules),
    // while explicit code-3 keeps its established NaN-preserving behavior.
    if (activation_scale != nullptr || !isnan(value)) {
        value = fminf(448.0f, fmaxf(-448.0f, value));
    }
    dst[index] = __nv_cvt_float_to_fp8(value, __NV_SATFINITE, __NV_E4M3);
}

static void fast_fp8_from_f32(
        const float * src, uint8_t * dst, int64_t nelements,
        const float * activation_scale, cudaStream_t stream) {
    constexpr int block_size = 256;
    fast_fp8_from_f32_kernel<<<(nelements + block_size - 1) / block_size,
                                block_size, 0, stream>>>(
        src, dst, nelements, activation_scale);
}

static __global__ void fast_fp8_bf16_amax_kernel(
        const float * src, int64_t nelements, float * amax, int * has_nan) {
    constexpr int block_size = 256;
    __shared__ float block_max[block_size];
    __shared__ int block_nan[block_size];

    float local_max = 0.0f;
    int local_nan = 0;
    for (int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
         index < nelements;
         index += static_cast<int64_t>(blockDim.x) * gridDim.x) {
        const float value = __bfloat162float(__float2bfloat16(src[index]));
        if (isnan(value)) {
            local_nan = 1;
        } else {
            local_max = fmaxf(local_max, fabsf(value));
        }
    }
    block_max[threadIdx.x] = local_max;
    block_nan[threadIdx.x] = local_nan;
    __syncthreads();

    for (int stride = block_size / 2; stride > 0; stride /= 2) {
        if (threadIdx.x < stride) {
            block_max[threadIdx.x] =
                fmaxf(block_max[threadIdx.x], block_max[threadIdx.x + stride]);
            block_nan[threadIdx.x] |= block_nan[threadIdx.x + stride];
        }
        __syncthreads();
    }
    if (threadIdx.x == 0) {
        atomicMax(reinterpret_cast<unsigned int *>(amax),
                  __float_as_uint(block_max[0]));
        if (block_nan[0]) {
            atomicExch(has_nan, 1);
        }
    }
}

static __global__ void fast_fp8_finalize_activation_scale_kernel(
        float * activation_scale, const int * has_nan) {
    if (*has_nan) {
        *activation_scale = __int_as_float(0x7fffffff);
    } else {
        // TensorCoreFP8Layout receives a BF16 activation. Pinned torch.amax and its
        // `/ 448` therefore produce a BF16 scale before Params widens it to
        // F32 for scaled_mm. Preserve that otherwise easy-to-miss rounding.
        *activation_scale = __bfloat162float(
            __float2bfloat16(*activation_scale / 448.0f));
    }
}

static __global__ void fast_fp8_restore_activation_scale_kernel(
        float * dst, int64_t nelements, const float * activation_scale) {
    const int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index < nelements) {
        dst[index] *= *activation_scale;
    }
}

static __global__ void fast_fp8_bf16_to_f32_kernel(
        const nv_bfloat16 * src, float * dst, int64_t nelements) {
    const int64_t index = static_cast<int64_t>(blockIdx.x) * blockDim.x + threadIdx.x;
    if (index < nelements) {
        dst[index] = __bfloat162float(src[index]);
    }
}

struct fast_fp8_matmul_descriptors {
    cublasLtMatmulDesc_t operation = nullptr;
    cublasLtMatrixLayout_t weight = nullptr;
    cublasLtMatrixLayout_t activation = nullptr;
    cublasLtMatrixLayout_t output = nullptr;

    ~fast_fp8_matmul_descriptors() {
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

bool ggml_cuda_fast_fp8_device_supported(int cc) {
    // Phase one deliberately targets the live-proven Blackwell workstation
    // contract.  Other NVIDIA generations and CUDA-compatible vendors remain
    // rejected until they have their own numerical oracle.
    return cc >= GGML_CUDA_CC_BLACKWELL && cc < GGML_CUDA_CC_RUBIN;
}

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
        cudaStream_t stream) {
    GGML_UNUSED(src1_ddq_i);
    GGML_UNUSED(src1_padded_row_size);

    const int64_t k = src0->ne[0];
    const int64_t m = row_high - row_low;
    const int64_t n = src1_ncols;

    GGML_ASSERT(src0->type == GGML_TYPE_F8_E4M3FN_FAST);
    GGML_ASSERT(src1->type == GGML_TYPE_F32 && dst->type == GGML_TYPE_F32);
    GGML_ASSERT(row_low == 0 && row_high == src0->ne[1]);
    // Raw Blackwell Lt accepts M%4, but pinned torch.scaled_mm requires both
    // K and the stored weight's output dimension to be divisible by 16.  Keep
    // the public Comfy boundary so shapes that Comfy would dequantize do not
    // silently stay on this kernel.
    GGML_ASSERT(k > 0 && m > 0 && n > 0 && k % 16 == 0 && m % 16 == 0);
    GGML_ASSERT(ggml_is_contiguous(src0) && ggml_is_contiguous(src1) && ggml_is_contiguous(dst));
    // Flux commonly hands linear layers a contiguous, zero-offset reshape/view.
    // The CUDA dispatch pointer already includes ggml's absolute view offset, so
    // an aligned contiguous activation is byte-for-byte equivalent to a base
    // tensor. Keep weights and destinations view-free for the phase-one path.
    GGML_ASSERT(src0->view_src == nullptr && dst->view_src == nullptr);
    GGML_ASSERT(src1->view_src == nullptr || src1->view_offs % 16 == 0);
    GGML_ASSERT(reinterpret_cast<uintptr_t>(src0_dd_i) % 16 == 0);
    GGML_ASSERT(reinterpret_cast<uintptr_t>(src1_ddf_i) % 16 == 0);
    GGML_ASSERT(reinterpret_cast<uintptr_t>(dst_dd_i) % 16 == 0);

    const int device = ggml_cuda_get_device();
    GGML_ASSERT(ggml_cuda_fast_fp8_device_supported(ggml_cuda_info().devices[device].cc));

    const int32_t hint = ggml_get_op_params_i32(dst, 1);
    GGML_ASSERT(hint == GGML_HINT_NONE ||
                hint == GGML_HINT_FAST_FP8_DYNAMIC_ACTIVATION_SCALE);
    const bool dynamic_activation_scale =
        hint ==
        GGML_HINT_FAST_FP8_DYNAMIC_ACTIVATION_SCALE;
    const ggml_tensor * weight_scale = dst->src[2];
    const ggml_tensor * bias = dst->src[3];
    const bool fused_comfy_scaled_mm = weight_scale != nullptr;
    GGML_ASSERT(!fused_comfy_scaled_mm || dynamic_activation_scale);
    GGML_ASSERT(bias == nullptr || fused_comfy_scaled_mm);
    if (fused_comfy_scaled_mm) {
        GGML_ASSERT(weight_scale->type == GGML_TYPE_F32 &&
                    ggml_nelements(weight_scale) == 1 &&
                    ggml_is_contiguous(weight_scale) &&
                    weight_scale->view_src == nullptr &&
                    weight_scale->data != nullptr);
        GGML_ASSERT(bias == nullptr ||
                    (bias->type == GGML_TYPE_BF16 &&
                     ggml_nelements(bias) == m &&
                     ggml_is_contiguous(bias) &&
                     bias->view_src == nullptr && bias->data != nullptr));
    }
    ggml_cuda_pool_alloc<float> activation_scale(ctx.pool(device));
    ggml_cuda_pool_alloc<int> activation_has_nan(ctx.pool(device));
    const float * activation_scale_ptr = nullptr;
    if (dynamic_activation_scale) {
        activation_scale.alloc(1);
        activation_has_nan.alloc(1);
        CUDA_CHECK(cudaMemsetAsync(activation_scale.get(), 0, sizeof(float), stream));
        CUDA_CHECK(cudaMemsetAsync(activation_has_nan.get(), 0, sizeof(int), stream));
        constexpr int block_size = 256;
        int reduction_blocks = static_cast<int>((k * n + block_size - 1) / block_size);
        reduction_blocks = reduction_blocks < 1024 ? reduction_blocks : 1024;
        fast_fp8_bf16_amax_kernel<<<reduction_blocks, block_size, 0, stream>>>(
            src1_ddf_i, k * n, activation_scale.get(), activation_has_nan.get());
        fast_fp8_finalize_activation_scale_kernel<<<1, 1, 0, stream>>>(
            activation_scale.get(), activation_has_nan.get());
        CUDA_CHECK(cudaGetLastError());
        activation_scale_ptr = activation_scale.get();
    }

    ggml_cuda_pool_alloc<uint8_t> activation_fp8(ctx.pool(device), k * n);
    fast_fp8_from_f32(src1_ddf_i, activation_fp8.get(), k * n,
                      activation_scale_ptr, stream);
    CUDA_CHECK(cudaGetLastError());
    GGML_ASSERT(reinterpret_cast<uintptr_t>(activation_fp8.get()) % 16 == 0);

    fast_fp8_matmul_descriptors descriptors;
    CUBLAS_CHECK(cublasLtMatmulDescCreate(
        &descriptors.operation, CUBLAS_COMPUTE_32F, CUDA_R_32F));

    const cublasOperation_t transpose_weight = CUBLAS_OP_T;
    const cublasOperation_t keep_activation = CUBLAS_OP_N;
    const int8_t fast_accum = 0;
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
        descriptors.operation, CUBLASLT_MATMUL_DESC_TRANSA,
        &transpose_weight, sizeof(transpose_weight)));
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
        descriptors.operation, CUBLASLT_MATMUL_DESC_TRANSB,
        &keep_activation, sizeof(keep_activation)));
    // Explicit code-3 FAST retains the unit-scale/F32-output contract below.
    // Source-authored Comfy FP8 instead passes both tensorwise scales, BF16
    // bias, and BF16 output through this one Lt call.  That is the rounding
    // order used by pinned torch.nn.functional.scaled_mm; multiplying the
    // scales or adding the bias in later ggml nodes is observably different.
    CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
        descriptors.operation, CUBLASLT_MATMUL_DESC_FAST_ACCUM,
        &fast_accum, sizeof(fast_accum)));
    if (fused_comfy_scaled_mm) {
        const void * weight_scale_ptr = weight_scale->data;
        const void * activation_scale_lt_ptr = activation_scale_ptr;
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
            descriptors.operation, CUBLASLT_MATMUL_DESC_A_SCALE_POINTER,
            &weight_scale_ptr, sizeof(weight_scale_ptr)));
        CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
            descriptors.operation, CUBLASLT_MATMUL_DESC_B_SCALE_POINTER,
            &activation_scale_lt_ptr, sizeof(activation_scale_lt_ptr)));
        if (bias != nullptr) {
            const void * bias_ptr = bias->data;
            const cudaDataType_t bias_type = CUDA_R_16BF;
            const cublasLtEpilogue_t epilogue = CUBLASLT_EPILOGUE_BIAS;
            CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
                descriptors.operation, CUBLASLT_MATMUL_DESC_BIAS_POINTER,
                &bias_ptr, sizeof(bias_ptr)));
            CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
                descriptors.operation, CUBLASLT_MATMUL_DESC_BIAS_DATA_TYPE,
                &bias_type, sizeof(bias_type)));
            CUBLAS_CHECK(cublasLtMatmulDescSetAttribute(
                descriptors.operation, CUBLASLT_MATMUL_DESC_EPILOGUE,
                &epilogue, sizeof(epilogue)));
        }
    }

    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(
        &descriptors.weight, CUDA_R_8F_E4M3, k, m, k));
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(
        &descriptors.activation, CUDA_R_8F_E4M3, k, n, k));
    const cudaDataType_t output_type =
        fused_comfy_scaled_mm ? CUDA_R_16BF : CUDA_R_32F;
    CUBLAS_CHECK(cublasLtMatrixLayoutCreate(
        &descriptors.output, output_type, m, n, m));

    ggml_cuda_pool_alloc<nv_bfloat16> bf16_output(ctx.pool(device));
    void * output_ptr = dst_dd_i;
    if (fused_comfy_scaled_mm) {
        output_ptr = bf16_output.alloc(m * n);
    }

    const float alpha = 1.0f;
    const float beta = 0.0f;
    const cublasStatus_t status = cublasLtMatmul(
        ctx.cublaslt_handle(device), descriptors.operation,
        &alpha,
        src0_dd_i, descriptors.weight,
        activation_fp8.get(), descriptors.activation,
        &beta,
        output_ptr, descriptors.output,
        output_ptr, descriptors.output,
        nullptr, nullptr, 0, stream);
    if (status != CUBLAS_STATUS_SUCCESS) {
        GGML_LOG_ERROR(
            "native fast FP8 cuBLASLt matmul failed on CUDA%d: status=%d, M=%" PRId64
            ", N=%" PRId64 ", K=%" PRId64 "\n",
            device, static_cast<int>(status), m, n, k);
        CUBLAS_CHECK(status);
    }
    if (fused_comfy_scaled_mm) {
        constexpr int block_size = 256;
        fast_fp8_bf16_to_f32_kernel<<<
            (m * n + block_size - 1) / block_size, block_size, 0, stream>>>(
            bf16_output.get(), dst_dd_i, m * n);
        CUDA_CHECK(cudaGetLastError());
    } else if (dynamic_activation_scale) {
        constexpr int block_size = 256;
        fast_fp8_restore_activation_scale_kernel<<<
            (m * n + block_size - 1) / block_size, block_size, 0, stream>>>(
            dst_dd_i, m * n, activation_scale.get());
        CUDA_CHECK(cudaGetLastError());
    }
}

#else

bool ggml_cuda_fast_fp8_device_supported(int) {
    return false;
}

void ggml_cuda_op_mul_mat_fast_fp8(
        ggml_backend_cuda_context &,
        const ggml_tensor *,
        const ggml_tensor *,
        ggml_tensor *,
        const char *,
        const float *,
        const char *,
        float *,
        int64_t,
        int64_t,
        int64_t,
        int64_t,
        cudaStream_t) {
    GGML_ABORT("native fast FP8 CUDA path is unavailable in this build");
}

#endif
