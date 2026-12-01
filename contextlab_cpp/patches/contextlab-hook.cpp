#include "contextlab-hook.h"
#include "contextlab-cuda.h"
#include <cstring>
#include <cstdint>
static llama_contextlab_hook_fn hook_fn = nullptr;
static void* hook_user = nullptr;
extern "C" void llama_contextlab_set_hook(llama_contextlab_hook_fn fn, void* user) {
    hook_fn = fn;
    hook_user = user;
}
static void run_hook(ggml_tensor* dst, int ith, int, void* userdata) {
    if (ith)
        return;
    if (hook_fn) {
        hook_fn(dst, int(reinterpret_cast<intptr_t>(userdata)), hook_user);
        return;
    }
    GGML_ASSERT(ggml_is_contiguous(dst) && ggml_is_contiguous(dst->src[0]));
    std::memcpy(dst->data, dst->src[0]->data, ggml_nbytes(dst));
}
ggml_tensor* llama_contextlab_build(ggml_context* ctx, ggml_tensor* s, ggml_tensor* q, ggml_tensor* k,
                                    ggml_tensor* m, int layer) {
    ggml_tensor* args[] = {s, q, k, m};
    auto* out = ggml_custom_4d(ctx, GGML_TYPE_F32, s->ne[0], s->ne[1], s->ne[2], s->ne[3], args, 4,
                               run_hook, 1, reinterpret_cast<void*>(intptr_t(layer)));
    static_assert(GGML_MAX_OP_PARAMS >= CTXLAB_CUSTOM_LAYER_OFFSET + sizeof(int), "custom marker fits");
    const int magic = CTXLAB_CUSTOM_MAGIC;
    std::memcpy(reinterpret_cast<char*>(out->op_params) + CTXLAB_CUSTOM_MAGIC_OFFSET, &magic,
                sizeof(magic));
    std::memcpy(reinterpret_cast<char*>(out->op_params) + CTXLAB_CUSTOM_LAYER_OFFSET, &layer,
                sizeof(layer));
    ggml_set_name(out, "contextlab_pre_softmax");
    return out;
}
