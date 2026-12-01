#include "contextlab/nn.hpp"
namespace ctxlab {
void Adam::apply(std::vector<float>& w, const std::vector<double>& g, double lr, double clip,
                 double decay) {
    if (w.size() != g.size())
        throw std::runtime_error("Adam gradient shape");
    if (use_cuda) {
        cuda_adam(w, first, second, step + 1, g, lr, clip, decay);
        step++;
        return;
    }
    if (first.empty()) {
        first.assign(w.size(), 0);
        second.assign(w.size(), 0);
    }
    if (first.size() != w.size())
        throw std::runtime_error("Adam state shape");
    double n = 0;
    for (auto x : g)
        n += x * x;
    double scale = clip > 0 && n > clip * clip ? clip / std::sqrt(n) : 1;
    step++;
    double c1 = 1 - std::pow(.9, double(step)), c2 = 1 - std::pow(.999, double(step));
    for (size_t i = 0; i < w.size(); i++) {
        double v = g[i] * scale;
        first[i] = float(.9 * first[i] + .1 * v);
        second[i] = float(.999 * second[i] + .001 * v * v);
        w[i] = float(w[i] - lr * ((first[i] / c1) / (std::sqrt(second[i] / c2) + 1e-8) + decay * w[i]));
    }
}
json Adam::save() const {
    return {{"first", first}, {"second", second}, {"step", step}};
}
void Adam::load(const json& j) {
    first = j.at("first").get<std::vector<float>>();
    second = j.at("second").get<std::vector<float>>();
    step = j.at("step");
    if (first.size() != second.size())
        throw ConfigError("Invalid Adam state");
    for (auto& v : first)
        if (!std::isfinite(v))
            throw ConfigError("Nonfinite Adam state");
    for (auto& v : second)
        if (!std::isfinite(v) || v < 0)
            throw ConfigError("Invalid Adam second moment");
}
GateNet::GateNet(int d, int h, uint64_t seed, double alpha) : d_(d), h_(h) {
    if (d <= 0 || h <= 0 || d > 8192 || h > 512 || alpha <= 0 || alpha >= 1)
        throw ConfigError("Invalid gate dimensions/alpha");
    gamma_ = 0;
    beta_ = d_;
    w1_ = 2 * d_;
    b1_ = w1_ + size_t(h_) * 3 * d_;
    w2_ = b1_ + h_;
    b2_ = w2_ + 2 * h_;
    w.assign(b2_ + 2, 0);
    for (int i = 0; i < d_; i++)
        w[gamma_ + i] = 1;
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> n1(0, std::sqrt(2.f / (3 * d_))), n2(0, .01f);
    for (size_t i = w1_; i < b1_; i++)
        w[i] = n1(rng);
    for (size_t i = w2_; i < b2_; i++)
        w[i] = n2(rng);
    w[b2_ + 1] = float(std::log(alpha / (1 - alpha)));
}
GateNet::Tape GateNet::forward(const std::vector<float>& q, const std::vector<float>& k) const {
    if (int(q.size()) != d_ || int(k.size()) != d_)
        throw std::runtime_error("Gate input dimension");
    Tape t;
    t.qz.resize(d_);
    t.kz.resize(d_);
    t.q.resize(d_);
    t.k.resize(d_);
    auto norm = [&](const std::vector<float>& a, std::vector<float>& z, std::vector<float>& v) {
        double m = std::accumulate(a.begin(), a.end(), 0.) / d_, var = 0;
        for (float x : a)
            var += (x - m) * (x - m);
        double inv = 1 / std::sqrt(var / d_ + 1e-5);
        for (int i = 0; i < d_; i++) {
            z[i] = float((a[i] - m) * inv);
            v[i] = z[i] * w[gamma_ + i] + w[beta_ + i];
        }
    };
    norm(q, t.qz, t.q);
    norm(k, t.kz, t.k);
    t.x.resize(3 * d_);
    for (int i = 0; i < d_; i++) {
        t.x[i] = t.q[i];
        t.x[d_ + i] = t.k[i];
        t.x[2 * d_ + i] = t.q[i] * t.k[i];
    }
    t.pre.resize(h_);
    t.hidden.resize(h_);
    for (int h = 0; h < h_; h++) {
        double z = w[b1_ + h];
        for (int i = 0; i < 3 * d_; i++)
            z += w[w1_ + size_t(h) * 3 * d_ + i] * t.x[i];
        t.pre[h] = float(z);
        t.hidden[h] = float(z * sigmoid(z));
    }
    t.z0 = w[b2_];
    t.z1 = w[b2_ + 1];
    for (int h = 0; h < h_; h++) {
        t.z0 += w[w2_ + h] * t.hidden[h];
        t.z1 += w[w2_ + h_ + h] * t.hidden[h];
    }
    return t;
}
void GateNet::backward(const Tape& t, double dd, std::vector<double>& g) const {
    if (g.empty())
        g.assign(w.size(), 0);
    if (g.size() != w.size())
        throw std::runtime_error("Gate grad dimension");
    std::vector<double> dx(3 * d_, 0);
    g[b2_] -= dd;
    g[b2_ + 1] += dd;
    for (int h = 0; h < h_; h++) {
        g[w2_ + h] -= dd * t.hidden[h];
        g[w2_ + h_ + h] += dd * t.hidden[h];
        double s = sigmoid(t.pre[h]),
               dp = dd * (w[w2_ + h_ + h] - w[w2_ + h]) * (s + t.pre[h] * s * (1 - s));
        g[b1_ + h] += dp;
        for (int i = 0; i < 3 * d_; i++) {
            g[w1_ + size_t(h) * 3 * d_ + i] += dp * t.x[i];
            dx[i] += dp * w[w1_ + size_t(h) * 3 * d_ + i];
        }
    }
    for (int i = 0; i < d_; i++) {
        double dq = dx[i] + dx[2 * d_ + i] * t.k[i], dk = dx[d_ + i] + dx[2 * d_ + i] * t.q[i];
        g[gamma_ + i] += dq * t.qz[i] + dk * t.kz[i];
        g[beta_ + i] += dq + dk;
    }
}
json GateNet::save() const {
    return {{"kind", "ln-qk-product-mlp-two-logit"},
            {"dim", d_},
            {"hidden", h_},
            {"weights", w},
            {"adam", adam.save()}};
}
GateNet GateNet::load(const json& j) {
    GateNet g(j.at("dim"), j.at("hidden"), 42);
    auto v = j.at("weights").get<std::vector<float>>();
    if (v.size() != g.w.size())
        throw ConfigError("Gate checkpoint shape");
    for (float x : v)
        if (!std::isfinite(x))
            throw ConfigError("Nonfinite gate weight");
    g.w = std::move(v);
    g.adam.load(j.at("adam"));
    return g;
}
CudaUpdate apply_policy_gradient(GateNet& gate, const std::vector<std::vector<double>>& scores,
                                 const std::vector<double>& utility, double baseline, double lr,
                                 double decay) {
    if (scores.empty() || scores.size() != utility.size())
        throw ConfigError("Policy rollout/utility shape mismatch");
    if (gate.adam.use_cuda) {
        auto result = cuda_policy_update(gate.w, gate.adam.first, gate.adam.second, gate.adam.step + 1,
                                         scores, utility, baseline, lr, decay);
        gate.adam.step++;
        return result;
    }
    double total = std::accumulate(utility.begin(), utility.end(), 0.);
    std::vector<double> gradient(gate.w.size(), 0);
    for (size_t r = 0; r < scores.size(); r++) {
        if (scores[r].size() != gradient.size())
            throw ConfigError("Policy gradient shape mismatch");
        double b = scores.size() > 1 ? (total - utility[r]) / (scores.size() - 1) : baseline;
        for (size_t i = 0; i < gradient.size(); i++)
            gradient[i] -= (utility[r] - b) * scores[r][i] / scores.size();
    }
    double norm = 0;
    for (double x : gradient)
        norm += x * x;
    norm = std::sqrt(norm);
    if (!std::isfinite(norm))
        throw std::runtime_error("Nonfinite policy gradient");
    auto old = gate.w;
    gate.adam.apply(gate.w, gradient, lr, 1., decay);
    double delta = 0;
    for (size_t i = 0; i < old.size(); i++)
        delta += std::pow(double(old[i]) - gate.w[i], 2);
    return {norm, std::sqrt(delta)};
}
RewardHead::RewardHead(int d, uint64_t seed) : w(d, 0) {
    if (d <= 0 || d > 65536)
        throw ConfigError("Reward head dimension");
    std::mt19937_64 rng(seed);
    std::normal_distribution<float> n(0, .01f);
    for (float& x : w)
        x = n(rng);
}
std::vector<float> RewardHead::normalize(std::vector<float> v) {
    double norm = 0;
    for (float x : v)
        norm += x * x;
    norm = std::sqrt(norm);
    if (norm > 1e-12)
        for (float& x : v)
            x = float(x / norm);
    return v;
}
double RewardHead::raw(const std::vector<float>& v) const {
    if (v.size() != w.size())
        throw std::runtime_error("Reward dimension mismatch");
    if (use_cuda)
        return cuda_dot(w, v);
    double s = 0;
    for (size_t i = 0; i < w.size(); i++)
        s += w[i] * v[i];
    return s;
}
double RewardHead::score(const std::vector<float>& feature) const {
    if (use_cuda)
        return cuda_reward_score(w, feature, mean, sd);
    return (raw(feature) - mean) / std::max(sd, 1e-3);
}
double RewardHead::train_pair(const std::vector<float>& a, const std::vector<float>& b, double lr,
                              double decay) {
    if (use_cuda) {
        double loss = cuda_reward_pair(w, adam.first, adam.second, adam.step + 1, a, b, lr, decay);
        adam.step++;
        return loss;
    }
    double delta = raw(a) - raw(b);
    std::vector<double> g(w.size());
    for (size_t i = 0; i < w.size(); i++)
        g[i] = -sigmoid(-delta) * (a[i] - b[i]);
    adam.apply(w, g, lr, 1., decay);
    return softplus(-delta);
}
void RewardHead::calibrate(
    const std::vector<std::pair<std::vector<float>, std::vector<float>>>& pairs) {
    if (use_cuda) {
        auto result = cuda_reward_calibrate(w, pairs);
        validation_n = pairs.size();
        validation_accuracy = result.accuracy;
        mean = result.mean;
        sd = result.sd;
        judge_ok = validation_n >= 32 && validation_accuracy >= .55;
        return;
    }
    std::vector<double> v;
    size_t good = 0;
    for (auto& p : pairs) {
        double a = raw(p.first), b = raw(p.second);
        good += a > b;
        v.push_back(a);
        v.push_back(b);
    }
    validation_n = pairs.size();
    validation_accuracy = pairs.empty() ? 0 : double(good) / pairs.size();
    mean = v.empty() ? 0 : std::accumulate(v.begin(), v.end(), 0.) / v.size();
    double var = 0;
    for (double x : v)
        var += (x - mean) * (x - mean);
    sd = v.empty() ? 1 : std::max(1e-3, std::sqrt(var / v.size()));
    judge_ok = pairs.size() >= 32 && validation_accuracy >= .55;
}
json RewardHead::save() const {
    return {{"kind", "frozen-llm-last-token-bt-linear-head"},
            {"weights", w},
            {"adam", adam.save()},
            {"normalization_mean", mean},
            {"normalization_sd", sd},
            {"validation_accuracy", validation_accuracy},
            {"validation_n", validation_n},
            {"judge_validated", judge_ok}};
}
RewardHead RewardHead::load(const json& j) {
    auto w = j.at("weights").get<std::vector<float>>();
    RewardHead r(int(w.size()));
    for (float x : w)
        if (!std::isfinite(x))
            throw ConfigError("Nonfinite reward weight");
    r.w = std::move(w);
    r.adam.load(j.at("adam"));
    r.mean = j.at("normalization_mean");
    r.sd = j.at("normalization_sd");
    if (!std::isfinite(r.mean) || !std::isfinite(r.sd) || r.sd <= 0)
        throw ConfigError("Invalid reward calibration");
    r.validation_accuracy = j.at("validation_accuracy");
    r.validation_n = j.at("validation_n");
    r.judge_ok = j.at("judge_validated");
    return r;
}
void save_checkpoint(const fs::path& p, const json& state, const std::string& fp) {
    std::string payload = state.dump();
    atomic_json(p,
                {{"schema", 1},
                 {"recipe", RECIPE},
                 {"fingerprint", fp},
                 {"payload_sha256", sha256(payload)},
                 {"state", state}},
                true);
}
json load_checkpoint(const fs::path& p, const std::string& fp) {
    std::string error;
    for (auto f : {p, fs::path(p.string() + ".previous")}) {
        if (!fs::exists(f))
            continue;
        try {
            auto j = read_json(f);
            if (j.at("fingerprint") != fp)
                throw ConfigError("Checkpoint fingerprint mismatch: " + p.string());
            auto state = j.at("state");
            if (j.at("payload_sha256") != sha256(state.dump()))
                throw std::runtime_error("Checkpoint payload checksum mismatch");
            if (j.value("recipe", "") != RECIPE)
                throw ConfigError("Checkpoint recipe mismatch");
            return state;
        } catch (const ConfigError&) {
            throw;
        } catch (const std::exception& e) {
            error = e.what();
        }
    }
    throw std::runtime_error("Cannot resume checkpoint " + p.string() + ": " + error);
}
} // namespace ctxlab
