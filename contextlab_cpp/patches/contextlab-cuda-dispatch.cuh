// Included only by the pinned ggml-cuda.cu. No CPU attention is called here.
#include "contextlab-cuda.h"
static ggml_contextlab_cuda_fn contextlab_cuda_fn = nullptr;
static void* contextlab_cuda_user = nullptr;
extern "C" void ggml_contextlab_set_cuda_hook(ggml_contextlab_cuda_fn fn, void* user) {
    contextlab_cuda_fn = fn;
    contextlab_cuda_user = user;
}
static bool contextlab_cuda_supports(const ggml_tensor* op) {
    if (op->op != GGML_OP_CUSTOM || op->type != GGML_TYPE_F32 || !op->src[0] || !op->src[1] ||
        !op->src[2])
        return false;
    int magic = 0;
    memcpy(&magic, reinterpret_cast<const char*>(op->op_params) + CTXLAB_CUSTOM_MAGIC_OFFSET,
           sizeof(magic));
    return magic == CTXLAB_CUSTOM_MAGIC;
}
static void contextlab_cuda_compute(ggml_backend_cuda_context& ctx, ggml_tensor* dst) {
    GGML_ASSERT(contextlab_cuda_supports(dst));
    GGML_ASSERT(contextlab_cuda_fn && "ContextLab CUDA callback missing; no CPU fallback");
    int layer = -1;
    memcpy(&layer, reinterpret_cast<const char*>(dst->op_params) + CTXLAB_CUSTOM_LAYER_OFFSET,
           sizeof(layer));
    contextlab_cuda_fn(dst, layer, reinterpret_cast<void*>(ctx.stream()), contextlab_cuda_user);
}
