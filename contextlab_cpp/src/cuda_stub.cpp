#include "contextlab/cuda.hpp"
#include <stdexcept>
namespace ctxlab {
namespace {
[[noreturn]] void unavailable() {
    throw std::runtime_error("STRICT CUDA: this is a CPU-reference build. Rebuild with CTXLAB_CUDA=ON "
                             "using ./run.sh; CPU fallback is forbidden.");
}
} // namespace
bool cuda_compiled() {
    return false;
}
CudaInfo cuda_require_device() {
    unavailable();
}
void cuda_adam(std::vector<float>&, std::vector<float>&, std::vector<float>&, uint64_t,
               const std::vector<double>&, double, double, double) {
    unavailable();
}
CudaUpdate cuda_policy_update(std::vector<float>&, std::vector<float>&, std::vector<float>&, uint64_t,
                              const std::vector<std::vector<double>>&, const std::vector<double>&,
                              double, double, double) {
    unavailable();
}
double cuda_reward_pair(std::vector<float>&, std::vector<float>&, std::vector<float>&, uint64_t,
                        const std::vector<float>&, const std::vector<float>&, double, double) {
    unavailable();
}
CudaCalibration
cuda_reward_calibrate(const std::vector<float>&,
                      const std::vector<std::pair<std::vector<float>, std::vector<float>>>&) {
    unavailable();
}
double cuda_reward_score(const std::vector<float>&, const std::vector<float>&, double, double) {
    unavailable();
}
std::vector<float> cuda_normalize(const std::vector<float>&) {
    unavailable();
}
double cuda_dot(const std::vector<float>&, const std::vector<float>&) {
    unavailable();
}
double cuda_logprob(const std::vector<float>&, int) {
    unavailable();
}
double cuda_kl(const std::vector<float>&, const std::vector<float>&) {
    unavailable();
}
int cuda_sample(const std::vector<float>&, uint64_t, double, int) {
    unavailable();
}
CudaGateProbe cuda_gate_probe(const std::vector<float>&, const std::vector<float>&,
                              const std::vector<float>&, int, double) {
    unavailable();
}
std::shared_ptr<CudaAttention> make_cuda_attention() {
    unavailable();
}
} // namespace ctxlab
