#pragma once
#include "contextlab/common.hpp"
#include "contextlab/cuda.hpp"
namespace ctxlab {
struct Adam {
    bool use_cuda = false; // execution policy, set by Runtime; not a learned checkpoint field
    std::vector<float> first, second;
    uint64_t step = 0;
    void apply(std::vector<float>& w, const std::vector<double>& g, double lr, double clip = 1.0,
               double decay = 0.0);
    json save() const;
    void load(const json&);
};
// A pairwise Q/K MLP with shared LayerNorm affine parameters, matching the
// form [LN(q), LN(k), LN(q)*LN(k)] -> SiLU(hidden=64) -> two logits.
class GateNet {
    int d_ = 0, h_ = 0;
    size_t gamma_ = 0, beta_ = 0, w1_ = 0, b1_ = 0, w2_ = 0, b2_ = 0;

  public:
    struct Tape {
        std::vector<float> qz, kz, q, k, x, pre, hidden;
        float z0 = 0, z1 = 0;
    };
    std::vector<float> w;
    Adam adam;
    GateNet() = default;
    GateNet(int dim, int hidden, uint64_t seed, double alpha = .5);
    int dim() const {
        return d_;
    }
    int hidden() const {
        return h_;
    }
    Tape forward(const std::vector<float>& q, const std::vector<float>& k) const;
    void backward(const Tape&, double d_diff, std::vector<double>& grad) const;
    json save() const;
    static GateNet load(const json&);
};
CudaUpdate apply_policy_gradient(GateNet&, const std::vector<std::vector<double>>& score_gradients,
                                 const std::vector<double>& utility, double baseline, double lr,
                                 double decay);
class RewardHead {
  public:
    bool use_cuda = false;
    void set_cuda(bool enabled) {
        use_cuda = enabled;
        adam.use_cuda = enabled;
    }
    std::vector<float> w;
    Adam adam;
    double mean = 0, sd = 1, validation_accuracy = 0;
    bool judge_ok = false;
    size_t validation_n = 0;
    RewardHead() = default;
    explicit RewardHead(int d, uint64_t seed = 42);
    static std::vector<float> normalize(std::vector<float>);
    double raw(const std::vector<float>&) const;
    double score(const std::vector<float>& v) const;
    double train_pair(const std::vector<float>& chosen, const std::vector<float>& rejected, double lr,
                      double decay);
    void calibrate(const std::vector<std::pair<std::vector<float>, std::vector<float>>>&);
    json save() const;
    static RewardHead load(const json&);
};
void save_checkpoint(const fs::path&, const json& state, const std::string& fingerprint);
json load_checkpoint(const fs::path&, const std::string& fingerprint);
} // namespace ctxlab
