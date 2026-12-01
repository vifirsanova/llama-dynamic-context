#pragma once
#include "contextlab/nn.hpp"
#include "llama.h"
#include "ggml.h"
namespace ctxlab {
json execution_identity(const json& runtime);
void require_artifact_execution(const json& metadata, const json& execution, const json& runtime);
struct Mode {
    std::string id = "full", family = "full", mask_kind = "multiply";
    double alpha = 1, trim_fraction = .15, threshold = .05;
    int block = 16, every_n = 2, sinks = 4, recent = 64, min_keep = 50;
    bool compact = true, collect_attention = false;
    double missing_score = .5;
    json save() const;
    static Mode load(const json&);
    bool gated() const {
        return family == "gate" || family == "random_gate";
    }
};
struct HookStats {
    uint64_t calls = 0, causal_edges = 0, eligible_edges = 0, decisions = 0, masked_edges = 0,
             score_changed = 0, negative_zeroed = 0;
    double mask_sum = 0, eligible_mask_sum = 0;
    uint64_t probability_rows = 0;
    std::vector<double> grad_logp;
    std::unordered_map<int, std::pair<double, uint64_t>> importance;
    json save() const;
    double mean_mask() const {
        return causal_edges ? mask_sum / causal_edges : 1;
    }
    double eligible_mean() const {
        return eligible_edges ? eligible_mask_sum / eligible_edges : 1;
    }
};
struct Generation {
    std::string text;
    std::vector<llama_token> tokens;
    double prefill_seconds = 0, decode_seconds = 0, first_token_seconds = 0;
    int prompt_tokens = 0, decoded_tokens = 0, stop_token = -1;
    json hook, kv_events = json::array();
    json save() const;
};
class Runtime;
class AttentionHook {
    Runtime* rt_;
    const GateNet* gate_ = nullptr;
    Mode mode_;
    bool training_ = false;
    double tau_ = 1;
    uint64_t seed_ = 0;
    mutable HookStats stats_;
    std::shared_ptr<CudaAttention> cuda_;
    void sync_cuda_stats() const;
    std::string error_;
    bool out_of_memory_ = false;
    // Prefix Q state: layer -> [kv head][position] -> grouped query vector.
    std::map<int, std::vector<std::map<int, std::vector<float>>>> q_history_;

  public:
    explicit AttentionHook(Runtime* r) : rt_(r) {}
    void begin(const Mode&, const GateNet*, bool training, double tau, uint64_t seed);
    static void callback(ggml_tensor*, int layer, void*);
    static void cuda_callback(ggml_tensor*, int layer, void* stream, void*);
    void compute(ggml_tensor*, int layer);
    const HookStats& stats() const {
        sync_cuda_stats();
        return stats_;
    }
    HookStats take_stats() const {
        return stats();
    }
    const std::string& error() const {
        return error_;
    }
    bool out_of_memory() const {
        return out_of_memory_;
    }
    void remap_positions(const std::map<int, int>& mapping);
};
class Runtime {
    llama_model* model_ = nullptr;
    llama_context* ctx_ = nullptr;
    const llama_vocab* vocab_ = nullptr;
    llama_batch batch_{};
    int batch_capacity_ = 0;
    Guard* guard_ = nullptr;
    json settings_;
    bool strict_cuda_ = true;
    uint64_t audited_nodes_ = 0, refused_cpu_nodes_ = 0;
    std::map<std::string, uint64_t> audited_ops_;
    std::set<std::string> audited_backends_;
    std::string execution_error_, numerical_identity_;
    std::vector<ggml_backend_dev_t> devices_;
    std::vector<llama_model_tensor_buft_override> tensor_overrides_;
    static bool audit_callback(ggml_tensor*, ggml_backend_t, void*);
    std::vector<int> batch_positions_;
    std::map<int, llama_token> position_tokens_;
    std::vector<json> kv_events_;
    Mode mode_;
    int next_pos_ = 0;
    uint64_t session_seed_ = 0;
    void decode_batch(const std::vector<llama_token>&, int offset, int n, bool all_logits = false);
    llama_token sample_token(const std::vector<float>&, uint64_t, double temperature, int top_k) const;

  public:
    AttentionHook hook;
    Runtime(const fs::path& model, const json& settings, Guard* guard = nullptr);
    ~Runtime();
    Runtime(const Runtime&) = delete;
    int dim() const;
    int head_dim() const;
    int context_size() const;
    int vocab_size() const;
    int kv_used() const;
    bool strict_cuda() const {
        return strict_cuda_;
    }
    json execution_status() const;
    const std::string& numerical_identity() const {
        return numerical_identity_;
    }
    double vector_dot(const std::vector<float>& a, const std::vector<float>& b) const;
    llama_context* context() const {
        return ctx_;
    }
    llama_model* model() const {
        return model_;
    }
    const std::vector<int>& batch_positions() const {
        return batch_positions_;
    }
    const std::map<int, llama_token>& position_tokens() const {
        return position_tokens_;
    }
    std::vector<int> cell_positions() const;
    std::vector<int> occupied_positions() const;
    std::vector<llama_token> tokenize(const std::string&, bool special = true) const;
    std::string detokenize(const std::vector<llama_token>&, bool special = false) const;
    std::string piece(llama_token, bool special = false) const;
    std::string format(const std::vector<Message>&, bool add_assistant = true) const;
    std::vector<float> last_logits() const;
    std::vector<float> forward_logits_at(const std::vector<llama_token>&, int row);
    std::vector<float> last_embedding() const;
    void reset(const Mode& mode = Mode{}, const GateNet* gate = nullptr, bool training = false,
               double tau = 1, uint64_t seed = 42);
    double prefill(const std::vector<llama_token>&);
    void append_tokens(const std::vector<llama_token>&);
    Generation generate(const std::vector<llama_token>&, int max_tokens, double temperature, int top_k,
                        uint64_t seed, bool already_prefilled = false);
    std::vector<float> embed(const std::vector<llama_token>&);
    double nll(const std::vector<llama_token>& prompt, const std::vector<llama_token>& answer);
    double response_kl(Runtime& teacher, const std::vector<llama_token>& prompt,
                       const std::vector<llama_token>& answer);
    json trim_cache(const Mode&, uint64_t seed, bool force = false);
    json state_summary() const;
    json resources() {
        return guard_ ? guard_->sample().to_json() : json::object();
    }
    void check();
};
std::string runtime_system_prompt();
} // namespace ctxlab
