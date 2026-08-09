#pragma once

#include "ggml.h"
#include "ggml-backend.h"

#ifdef  __cplusplus
extern "C" {
#endif

#ifdef GGML_USE_HIP
#define GGML_CUDA_NAME "ROCm"
#define GGML_CUBLAS_NAME "hipBLAS"
#elif defined(GGML_USE_MUSA)
#define GGML_CUDA_NAME "MUSA"
#define GGML_CUBLAS_NAME "muBLAS"
#else
#define GGML_CUDA_NAME "CUDA"
#define GGML_CUBLAS_NAME "cuBLAS"
#endif
#define GGML_CUDA_MAX_DEVICES       16

// backend API
GGML_BACKEND_API ggml_backend_t ggml_backend_cuda_init(int device);

GGML_BACKEND_API bool ggml_backend_is_cuda(ggml_backend_t backend);

// device buffer
GGML_BACKEND_API ggml_backend_buffer_type_t ggml_backend_cuda_buffer_type(int device);

// conduct allreduce operation between devices
GGML_BACKEND_API bool ggml_backend_cuda_allreduce_tensor(ggml_backend_t * backends, struct ggml_tensor ** tensors, size_t n_backends);

// split tensor buffer that splits matrices by rows across multiple devices
GGML_BACKEND_API ggml_backend_buffer_type_t ggml_backend_cuda_split_buffer_type(int main_device, const float * tensor_split);

// pinned host buffer for use with the CPU backend for faster copies between CPU and GPU
GGML_BACKEND_API ggml_backend_buffer_type_t ggml_backend_cuda_host_buffer_type(void);

GGML_BACKEND_API int  ggml_backend_cuda_get_device_count(void);
GGML_BACKEND_API void ggml_backend_cuda_get_device_description(int device, char * description, size_t description_size);
GGML_BACKEND_API void ggml_backend_cuda_get_device_memory(int device, size_t * free, size_t * total);
GGML_BACKEND_API uint32_t ggml_backend_cuda_get_device_thread_capacity(int device);

// Requantize an already-patched F32/F16/BF16 CUDA tensor in place with
// ComfyUI's CUDA E4M3FN stochastic-rounding contract. `round_table` is the
// exhaustive [F16 bits][random byte] -> E4M3FN code oracle.
GGML_BACKEND_API bool ggml_backend_cuda_comfy_stochastic_e4m3fn_requantize(
        ggml_backend_t backend,
        struct ggml_tensor * tensor,
        uint32_t seed,
        uint32_t cuda_thread_capacity,
        const uint8_t * round_table,
        size_t round_table_size);

// Optional flash-attention override.
//
// Lets an embedder supply its own attention implementation for FLASH_ATTN_EXT
// nodes without ggml knowing anything about it. This exists because a faster
// third-party attention kernel is an EAGER CUDA call needing real device
// pointers, and there is no other place to put one:
//
//   - graph construction has no data yet, and
//   - GGML_OP_CUSTOM is implemented by the CPU backend only, so routing through
//     it would force a device->host->device copy per attention call and be
//     slower than the kernel it replaces.
//
// `fn` is called at the top of flash-attention dispatch with the backend's own
// CUDA stream (as void*, to keep this header free of CUDA types) and the
// destination tensor, whose src[0..3] are Q, K, V, mask.
//
// Return true if the override handled the node. Return FALSE to decline, in
// which case ggml runs its normal kernel selection unchanged -- that is the
// contract for shapes, dtypes, or masks the override does not support, and it
// means declining is always safe.
//
// Set to NULL to remove. Intended to be set once during initialization; it is a
// plain global with no synchronization, so do not swap it while graphs are
// executing.
typedef bool (*ggml_backend_cuda_fattn_override_t)(void * stream, struct ggml_tensor * dst);
GGML_BACKEND_API void ggml_backend_cuda_set_fattn_override(ggml_backend_cuda_fattn_override_t fn);

GGML_BACKEND_API bool ggml_backend_cuda_register_host_buffer(void * buffer, size_t size);
GGML_BACKEND_API void ggml_backend_cuda_unregister_host_buffer(void * buffer);

GGML_BACKEND_API ggml_backend_reg_t ggml_backend_cuda_reg(void);

#ifdef  __cplusplus
}
#endif
