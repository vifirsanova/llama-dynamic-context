#pragma once
#include "llama.h"
#include "ggml.h"
#ifdef __cplusplus
extern "C" {
#endif
// Deliberately one hook per process. contextlab serializes all model operations.
// The callback is invoked AFTER scores/Q/K have been computed and BEFORE softmax.
typedef void (*llama_contextlab_hook_fn)(struct ggml_tensor* dst, int layer, void* user);
LLAMA_API void llama_contextlab_set_hook(llama_contextlab_hook_fn fn, void* user);
#ifdef __cplusplus
}
struct ggml_tensor* llama_contextlab_build(struct ggml_context*, struct ggml_tensor* scores,
                                           struct ggml_tensor* q, struct ggml_tensor* k,
                                           struct ggml_tensor* mask, int layer);
#endif
