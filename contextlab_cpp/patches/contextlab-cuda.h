#pragma once
#include "ggml-backend.h"
#ifdef __cplusplus
extern "C" {
#endif
typedef void (*ggml_contextlab_cuda_fn)(struct ggml_tensor*, int layer, void* cuda_stream, void* user);
GGML_BACKEND_API void ggml_contextlab_set_cuda_hook(ggml_contextlab_cuda_fn, void*);
#ifdef __cplusplus
}
#endif
// Fixed-size marker beyond ggml_custom_op_params; not matched by user-editable names.
#define CTXLAB_CUSTOM_MAGIC 0x43545832
#define CTXLAB_CUSTOM_MAGIC_OFFSET 48
#define CTXLAB_CUSTOM_LAYER_OFFSET 52
