#pragma once
// CUDA implementation boundary. No CUDA headers leak into ordinary C++ units.
// Host vectors here are explicit IO/checkpoint boundaries, never CPU tensor fallbacks.
#include <cstdint>
#include <memory>
#include <string>
#include <vector>
#include <utility>
struct ggml_tensor;
namespace ctxlab {
struct CudaInfo {
    std::string name, uuid;
    int device = 0, major = 0, minor = 0, driver = 0, runtime = 0, compiled = 0;
    uint64_t total_bytes = 0, free_bytes = 0;
};
bool cuda_compiled();
CudaInfo cuda_require_device(); // one visible CUDA device, logical device 0; throws, never falls back
struct CudaUpdate {
    double gradient_norm = 0, weight_delta = 0;
};
void cuda_adam(std::vector<float>& weights, std::vector<float>& first, std::vector<float>& second,
               uint64_t next_step, const std::vector<double>& gradient, double lr, double clip,
               double decay);
CudaUpdate cuda_policy_update(std::vector<float>& weights, std::vector<float>& first,
                              std::vector<float>& second, uint64_t next_step,
                              const std::vector<std::vector<double>>& score_gradients,
                              const std::vector<double>& utility, double baseline, double lr,
                              double decay);
double cuda_reward_pair(std::vector<float>& weights, std::vector<float>& first,
                        std::vector<float>& second, uint64_t next_step,
                        const std::vector<float>& chosen, const std::vector<float>& rejected, double lr,
                        double decay);
struct CudaCalibration {
    double mean = 0, sd = 1, accuracy = 0;
};
CudaCalibration
cuda_reward_calibrate(const std::vector<float>& weights,
                      const std::vector<std::pair<std::vector<float>, std::vector<float>>>& pairs);
double cuda_reward_score(const std::vector<float>& weights, const std::vector<float>& feature,
                         double mean, double sd);
std::vector<float> cuda_normalize(const std::vector<float>&);
double cuda_dot(const std::vector<float>&, const std::vector<float>&);
double cuda_logprob(const std::vector<float>& logits, int token);
double cuda_kl(const std::vector<float>& student, const std::vector<float>& teacher);
int cuda_sample(const std::vector<float>& logits, uint64_t seed, double temperature, int top_k);
struct CudaGateProbe {
    float z0 = 0, z1 = 0;
    std::vector<double> gradient;
};
CudaGateProbe cuda_gate_probe(const std::vector<float>& q, const std::vector<float>& k,
                              const std::vector<float>& weights, int hidden, double d_diff);
struct CudaHookConfig {
    int dim = 0, hidden = 0, layers = 0, kv_heads = 0, context = 0;
    int block = 16, every_n = 2, mask_kind = 0; // 0=multiply, 1=hard_additive, 2=soft_multiply
    bool gated = false, random = false, collect = false, probability = false, training = false;
    double alpha = 1, tau = 1;
    uint64_t seed = 0;
};
struct CudaHookSnapshot {
    uint64_t calls = 0, causal = 0, eligible = 0, decisions = 0, masked = 0, changed = 0,
             negative_zeroed = 0, probability_rows = 0;
    double mask_sum = 0, eligible_mask_sum = 0;
    std::vector<double> gradient, importance_sum;
    std::vector<uint64_t> importance_count;
};
class CudaAttention {
  public:
    virtual ~CudaAttention() = default;
    virtual void begin(const CudaHookConfig&, const std::vector<float>& weights) = 0;
    virtual void run(ggml_tensor* dst, int layer, const std::vector<int>& cell_positions,
                     const std::vector<int>& query_positions, void* cuda_stream) = 0;
    virtual CudaHookSnapshot snapshot() const = 0;
    virtual void remap_positions(const std::vector<int>& old_to_new) = 0;
};
std::shared_ptr<CudaAttention> make_cuda_attention();
} // namespace ctxlab
