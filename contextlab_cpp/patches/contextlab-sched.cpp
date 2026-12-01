#include "contextlab-sched.h"
static ggml_contextlab_sched_audit_fn audit_fn = nullptr;
static void* audit_user = nullptr;
extern "C" void ggml_contextlab_set_sched_audit(ggml_contextlab_sched_audit_fn fn, void* user) {
    audit_fn = fn;
    audit_user = user;
}
extern "C" bool ggml_contextlab_audit_graph(ggml_backend_sched_t sched, ggml_cgraph* graph) {
    if (!audit_fn)
        return true;
    for (int i = 0; i < ggml_graph_n_nodes(graph); i++) {
        auto* node = ggml_graph_node(graph, i);
        if (ggml_is_empty(node))
            continue;
        switch (node->op) {
        case GGML_OP_NONE:
        case GGML_OP_VIEW:
        case GGML_OP_RESHAPE:
        case GGML_OP_PERMUTE:
        case GGML_OP_TRANSPOSE:
            continue; // metadata only, no arithmetic
        default:
            break;
        }
        if (!audit_fn(node, ggml_backend_sched_get_tensor_backend(sched, node), audit_user))
            return false;
    }
    return true;
}
