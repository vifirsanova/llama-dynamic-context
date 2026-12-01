#pragma once
#include "ggml-backend.h"
#ifdef __cplusplus
extern "C" {
#endif
// One process-global audit, serialized by ContextLab's runtime/inference lock.
// Called AFTER scheduling/allocating and BEFORE executing ANY graph split.
typedef bool (*ggml_contextlab_sched_audit_fn)(struct ggml_tensor*, ggml_backend_t, void* user);
GGML_BACKEND_API void ggml_contextlab_set_sched_audit(ggml_contextlab_sched_audit_fn, void*);
GGML_BACKEND_API bool ggml_contextlab_audit_graph(ggml_backend_sched_t, struct ggml_cgraph*);
#ifdef __cplusplus
}
#endif
