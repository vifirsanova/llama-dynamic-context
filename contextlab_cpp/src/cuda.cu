#include "contextlab/cuda.hpp"
#include "cuda_kernels.cuh"
#include "ggml.h"
#include <thrust/device_ptr.h>
#include <thrust/sort.h>
#include <thrust/system/cuda/execution_policy.h>
#include <algorithm>
#include <cstring>
#include <cstdlib>
#include <limits>
#include <sstream>
#include <stdexcept>
#include <utility>
namespace ctxlab {
namespace {
using namespace gpu;
void ck(cudaError_t code, const char* where) {
    if (code == cudaSuccess)
        return;
    if (code == cudaErrorMemoryAllocation)
        throw std::bad_alloc();
    throw std::runtime_error(std::string("STRICT CUDA: ") + where + ": " + cudaGetErrorString(code) +
                             "; CPU fallback forbidden");
}
void launched() {
    ck(cudaGetLastError(), "kernel launch");
}
template <class T> class Buffer {
    T* p_ = nullptr;
    size_t size_ = 0;

  public:
    Buffer() = default;
    explicit Buffer(size_t n) {
        resize(n);
    }
    Buffer(const Buffer&) = delete;
    Buffer& operator=(const Buffer&) = delete;
    ~Buffer() {
        if (p_)
            cudaFree(p_);
    }
    void resize(size_t n) {
        if (n == size_)
            return;
        if (p_)
            ck(cudaFree(p_), "free");
        p_ = nullptr;
        size_ = 0;
        if (n) {
            ck(cudaMalloc(reinterpret_cast<void**>(&p_), n * sizeof(T)), "allocate VRAM");
            size_ = n;
        }
    }
    void zero(cudaStream_t s = nullptr) {
        if (size_)
            ck(cudaMemsetAsync(p_, 0, size_ * sizeof(T), s), "zero");
    }
    T* get() const {
        return p_;
    }
    size_t size() const {
        return size_;
    }
    void put(const std::vector<T>& v, cudaStream_t s = nullptr) {
        resize(v.size());
        if (size_)
            ck(cudaMemcpyAsync(p_, v.data(), size_ * sizeof(T), cudaMemcpyHostToDevice, s), "upload");
    }
    std::vector<T> host(cudaStream_t s = nullptr) const {
        std::vector<T> v(size_);
        if (size_)
            ck(cudaMemcpyAsync(v.data(), p_, size_ * sizeof(T), cudaMemcpyDeviceToHost, s), "download");
        ck(cudaStreamSynchronize(s), "synchronize");
        return v;
    }
};
void vector_shape(size_t n, size_t m) {
    if (!n || n != m)
        throw std::runtime_error("CUDA vector shape mismatch");
}
__global__ void norm_grad(const double* g, size_t n, double clip, double* meta) {
    if (threadIdx.x || blockIdx.x)
        return;
    double ss = 0;
    for (size_t i = 0; i < n; i++)
        ss += g[i] * g[i];
    meta[0] = sqrt(ss);
    meta[1] = clip > 0 && ss > clip * clip ? clip / sqrt(ss) : 1;
}
__global__ void adam_kernel(float* w, float* m, float* v, const double* g, size_t n, uint64_t step,
                            double lr, double decay, const double* meta, int* error) {
    size_t i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    double grad = g[i] * meta[1], c1 = 1 - pow(.9, double(step)), c2 = 1 - pow(.999, double(step));
    float a = float(.9 * m[i] + .1 * grad), b = float(.999 * v[i] + .001 * grad * grad);
    float next = float(w[i] - lr * ((a / c1) / (sqrt(b / c2) + 1e-8) + decay * w[i]));
    if (!isfinite(next) || !isfinite(a) || !isfinite(b) || !isfinite(meta[0]))
        atomicExch(error, 1);
    w[i] = next;
    m[i] = a;
    v[i] = b;
}
__global__ void difference_kernel(const float* old, const float* now, size_t n, double* meta) {
    if (threadIdx.x || blockIdx.x)
        return;
    double v = 0;
    for (size_t i = 0; i < n; i++) {
        double d = double(old[i]) - now[i];
        v += d * d;
    }
    meta[2] = sqrt(v);
}
class DeviceAdam {
  public:
    Buffer<float> w, m, v;
    Buffer<double> grad, meta;
    Buffer<int> error;
    DeviceAdam(const std::vector<float>& hw, const std::vector<float>& hm, const std::vector<float>& hv)
        : w(hw.size()), m(hw.size()), v(hw.size()), grad(hw.size()), meta(3), error(1) {
        w.put(hw);
        if (hm.empty() && hv.empty()) {
            m.zero();
            v.zero();
        } else {
            vector_shape(hw.size(), hm.size());
            vector_shape(hw.size(), hv.size());
            m.put(hm);
            v.put(hv);
        }
        error.zero();
        meta.zero();
    }
    void update(uint64_t step, double lr, double clip, double decay) {
        norm_grad<<<1, 1>>>(grad.get(), grad.size(), clip, meta.get());
        launched();
        adam_kernel<<<(w.size() + 255) / 256, 256>>>(w.get(), m.get(), v.get(), grad.get(), w.size(),
                                                     step, lr, decay, meta.get(), error.get());
        launched();
    }
    void download(std::vector<float>& hw, std::vector<float>& hm, std::vector<float>& hv) {
        auto e = error.host();
        if (e[0])
            throw std::runtime_error("Nonfinite CUDA optimizer state");
        auto a = w.host(), b = m.host(), c = v.host();
        hw = std::move(a);
        hm = std::move(b);
        hv = std::move(c);
    }
};
__global__ void policy_gradient(const double* scores, const double* utilities, int samples, int n,
                                double baseline, double* grad) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    double sum = 0;
    for (int r = 0; r < samples; r++)
        sum += utilities[r];
    double g = 0;
    for (int r = 0; r < samples; r++) {
        double b = samples > 1 ? (sum - utilities[r]) / (samples - 1) : baseline;
        g -= (utilities[r] - b) * scores[size_t(r) * n + i] / samples;
    }
    grad[i] = g;
}
__global__ void reward_delta(const float* w, const float* a, const float* b, int n, double* meta) {
    if (threadIdx.x || blockIdx.x)
        return;
    double va = 0, vb = 0;
    for (int i = 0; i < n; i++) {
        va += double(w[i] * a[i]);
        vb += double(w[i] * b[i]);
    }
    double d = va - vb;
    meta[0] = -sig(-d);
    meta[1] = fmax(-d, 0.0) + log1p(exp(-fabs(d)));
}
__global__ void reward_gradient(const float* a, const float* b, int n, const double* meta, double* g) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        g[i] = meta[0] * double(a[i] - b[i]);
}
__global__ void vector_norm(const float* v, int n, double* scalar) {
    if (threadIdx.x || blockIdx.x)
        return;
    double s = 0;
    for (int i = 0; i < n; i++)
        s += double(v[i] * v[i]);
    scalar[0] = sqrt(s);
}
__global__ void vector_normalize(float* v, int n, const double* scalar) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n && scalar[0] > 1e-12)
        v[i] = float(v[i] / scalar[0]);
}
__global__ void vector_dot(const float* a, const float* b, int n, double* scalar) {
    if (threadIdx.x || blockIdx.x)
        return;
    double s = 0;
    for (int i = 0; i < n; i++)
        s += double(a[i] * b[i]);
    scalar[0] = s;
}
__global__ void reward_scores(const float* w, const float* features, int dim, int n, double* scores) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= n)
        return;
    double value = 0;
    for (int i = 0; i < dim; i++)
        value += double(w[i] * features[size_t(row) * dim + i]);
    scores[row] = value;
}
__global__ void reward_calibration(const double* scores, int pairs, double* out) {
    if (threadIdx.x || blockIdx.x)
        return;
    double mean = 0, var = 0, good = 0;
    for (int i = 0; i < 2 * pairs; i++)
        mean += scores[i];
    mean /= 2 * pairs;
    for (int i = 0; i < 2 * pairs; i++) {
        double d = scores[i] - mean;
        var += d * d;
    }
    for (int i = 0; i < pairs; i++)
        good += scores[2 * i] > scores[2 * i + 1];
    out[0] = mean;
    out[1] = fmax(1e-3, sqrt(var / (2 * pairs)));
    out[2] = good / pairs;
}
__global__ void reward_normalize_score(double* score, double mean, double sd) {
    if (!threadIdx.x && !blockIdx.x)
        score[0] = (score[0] - mean) / fmax(sd, 1e-3);
}
__global__ void logprob_kernel(const float* v, int n, int token, double* out) {
    if (threadIdx.x || blockIdx.x)
        return;
    float mx = -INFINITY;
    for (int i = 0; i < n; i++)
        mx = fmaxf(mx, v[i]);
    double z = 0;
    for (int i = 0; i < n; i++)
        z += exp(double(v[i] - mx));
    out[0] = v[token] - mx - log(z);
}
__global__ void kl_kernel(const float* x, const float* y, int n, double* out) {
    if (threadIdx.x || blockIdx.x)
        return;
    float mx = -INFINITY, my = -INFINITY;
    for (int i = 0; i < n; i++) {
        mx = fmaxf(mx, x[i]);
        my = fmaxf(my, y[i]);
    }
    double zx = 0, zy = 0;
    for (int i = 0; i < n; i++) {
        zx += exp(double(x[i] - mx));
        zy += exp(double(y[i] - my));
    }
    double lx = mx + log(zx), ly = my + log(zy), kl = 0;
    for (int i = 0; i < n; i++)
        kl += exp(y[i] - ly) * ((y[i] - ly) - (x[i] - lx));
    out[0] = kl;
}
struct TokenScore {
    float value;
    int id;
};
struct TokenLess {
    __host__ __device__ bool operator()(const TokenScore& a, const TokenScore& b) const {
        return a.value == b.value ? a.id < b.id : a.value > b.value;
    }
};
__global__ void token_scores(const float* l, TokenScore* scores, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < n)
        scores[i] = {l[i], i};
}
__global__ void token_sample(const TokenScore* scores, int k, uint64_t seed, double temp, int* out) {
    if (threadIdx.x || blockIdx.x)
        return;
    if (temp <= 0) {
        out[0] = scores[0].id;
        return;
    }
    double mx = scores[0].value, sum = 0;
    for (int i = 0; i < k; i++)
        sum += exp((scores[i].value - mx) / temp);
    double u = uniform(seed) * sum;
    for (int i = 0; i < k; i++) {
        u -= exp((scores[i].value - mx) / temp);
        if (u <= 0) {
            out[0] = scores[i].id;
            return;
        }
    }
    out[0] = scores[k - 1].id;
}
__global__ void probe_gate(const float* q, const float* k, const float* w, GateLayout l, double dd,
                           float* logits, double* gradient) {
    __shared__ GateScratch t;
    gate_forward(q, k, w, l, t);
    if (!threadIdx.x) {
        logits[0] = t.z0;
        logits[1] = t.z1;
    }
    gate_backward(w, l, t, dd, gradient);
}
struct TensorView {
    char* data;
    int type;
    int64_t ne[4];
    size_t nb[4];
};
TensorView view(const ggml_tensor* t) {
    TensorView v{};
    if (!t)
        return v;
    v.data = static_cast<char*>(t->data);
    v.type = int(t->type);
    std::memcpy(v.ne, t->ne, sizeof(v.ne));
    std::memcpy(v.nb, t->nb, sizeof(v.nb));
    return v;
}
__device__ inline float read_t(TensorView t, int i, int j = 0, int h = 0, int s = 0) {
    char* p =
        t.data + size_t(i) * t.nb[0] + size_t(j) * t.nb[1] + size_t(h) * t.nb[2] + size_t(s) * t.nb[3];
    return t.type == int(GGML_TYPE_F32) ? *reinterpret_cast<float*>(p)
                                        : __half2float(*reinterpret_cast<__half*>(p));
}
__device__ inline bool visible(TensorView mask, const int* positions, const int* queries, int ki,
                               int qi) {
    return positions[ki] >= 0 && positions[ki] <= queries[qi] &&
           (!mask.data || isfinite(read_t(mask, ki, qi)));
}
struct DeviceStats {
    uint64_t calls, causal, eligible, decisions, masked, changed, negative_zeroed, probability_rows;
    double mask_sum, eligible_mask_sum;
};
__device__ void add(DeviceStats& a, const DeviceStats& b) {
    a.calls += b.calls;
    a.causal += b.causal;
    a.eligible += b.eligible;
    a.decisions += b.decisions;
    a.masked += b.masked;
    a.changed += b.changed;
    a.negative_zeroed += b.negative_zeroed;
    a.probability_rows += b.probability_rows;
    a.mask_sum += b.mask_sum;
    a.eligible_mask_sum += b.eligible_mask_sum;
}
__global__ void store_queries(TensorView q, const int* queries, float* history, int* valid, int nkv,
                              int group, int context, int d, int nq) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= nkv * nq * d)
        return;
    int x = index % d, qi = (index / d) % nq, gh = index / (d * nq), p = queries[qi];
    float v = 0;
    for (int h = gh * group; h < (gh + 1) * group; h++)
        v += read_t(q, x, qi, h) / group;
    history[(size_t(gh) * context + p) * d + x] = v;
    if (!x)
        valid[gh * context + p] = 1;
}
__global__ void pool_keys(TensorView k, const int* positions, float* pools, int* counts, int nk,
                          int nkv, int blocks, int block, int d) {
    int index = blockIdx.x * blockDim.x + threadIdx.x;
    if (index >= nkv * blocks * d)
        return;
    int x = index % d, kb = (index / d) % blocks, gh = index / (d * blocks), n = 0;
    for (int ki = 0; ki < nk; ki++)
        n += positions[ki] >= 0 && positions[ki] / block == kb;
    float v = 0;
    if (n)
        for (int ki = 0; ki < nk; ki++)
            if (positions[ki] >= 0 && positions[ki] / block == kb)
                v += read_t(k, x, ki, gh) / n;
    pools[index] = v;
    if (!x)
        counts[gh * blocks + kb] = n;
}
__global__ void gate_rows(CudaHookConfig conf, GateLayout l, const float* history, const int* valid,
                          const float* kpools, const int* counts, const int* queries, int nq,
                          int blocks, int layer, const float* w, float* masks, double* gradients,
                          DeviceStats* rowstats) {
    int row = blockIdx.x, gh = row / nq, qi = row % nq, pos = queries[qi], qb = pos / conf.block,
        tid = threadIdx.x;
    __shared__ GateScratch t;
    __shared__ float qpool[MAX_D];
    for (int x = tid; x < l.d; x += blockDim.x) {
        float v = 0;
        int n = 0;
        for (int p = qb * conf.block; p <= pos; p++)
            if (valid[gh * conf.context + p]) {
                v += history[(size_t(gh) * conf.context + p) * l.d + x];
                n++;
            }
        qpool[x] = n ? v / n : 0;
    }
    __syncthreads();
    for (int kb = 0; kb < blocks; kb++) {
        if (kb > qb || !counts[gh * blocks + kb])
            continue;
        if (!tid)
            t.a = 1;
        __syncthreads();
        if (kb < qb) {
            uint64_t hash = decision_key(conf.seed, layer, gh, pos, kb);
            if (conf.random) {
                if (!tid)
                    t.a = uniform(hash) < conf.alpha;
            } else {
                gate_forward(qpool, kpools + (size_t(gh) * blocks + kb) * l.d, w, l, t);
                if (!tid) {
                    t.p = sig(double(t.z1 - t.z0) / conf.tau);
                    t.a = conf.mask_kind == 2
                              ? t.p
                              : (conf.training ? double(uniform(hash) < t.p) : double(t.p >= .5));
                }
                __syncthreads();
                if (conf.training)
                    gate_backward(w, l, t, (t.a - t.p) / conf.tau, gradients + size_t(row) * l.size);
            }
            if (!tid)
                rowstats[row].decisions++;
        }
        __syncthreads();
        if (!tid)
            masks[size_t(row) * blocks + kb] = float(t.a);
        __syncthreads();
    }
}
__global__ void apply_masks(TensorView src, TensorView dst, TensorView mask, const int* positions,
                            const int* queries, const float* masks, DeviceStats* rows, int nk, int nq,
                            int group, int blocks, int block, int kind) {
    int row = blockIdx.x, gh = row / nq, qi = row % nq, qb = queries[qi] / block;
    DeviceStats st{};
    for (int i = threadIdx.x; i < nk * group; i += blockDim.x) {
        int ki = i / group, h = gh * group + i % group;
        if (!visible(mask, positions, queries, ki, qi))
            continue;
        int kb = positions[ki] / block;
        double a = masks[size_t(row) * blocks + kb];
        float before = read_t(src, ki, qi, h), after = before;
        st.causal++;
        st.mask_sum += a;
        if (kb < qb) {
            st.eligible++;
            st.eligible_mask_sum += a;
        }
        if (a == 0)
            st.masked++;
        if (kind == 1 && a == 0)
            after = -INFINITY;
        else if (kind != 1)
            after = float(before * a);
        if (after != before) {
            st.changed++;
            if (before < 0 && after == 0)
                st.negative_zeroed++;
        }
        *reinterpret_cast<float*>(dst.data + size_t(ki) * dst.nb[0] + size_t(qi) * dst.nb[1] +
                                  size_t(h) * dst.nb[2]) = after;
    }
    __shared__ DeviceStats partial[THREADS];
    partial[threadIdx.x] = st;
    __syncthreads();
    if (!threadIdx.x) {
        DeviceStats sum{};
        sum.decisions = rows[row].decisions;
        for (int i = 0; i < blockDim.x; i++)
            add(sum, partial[i]);
        rows[row] = sum;
    }
}
__global__ void accumulate_stats(DeviceStats* total, const DeviceStats* rows, int n, bool probability,
                                 int probability_rows) {
    if (threadIdx.x || blockIdx.x)
        return;
    total->calls++;
    for (int i = 0; i < n; i++)
        add(*total, rows[i]);
    if (probability)
        total->probability_rows += probability_rows;
}
__global__ void reduce_grad(double* total, const double* partial, int rows, int n) {
    int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i >= n)
        return;
    double s = 0;
    for (int r = 0; r < rows; r++)
        s += partial[size_t(r) * n + i];
    total[i] += s;
}
__global__ void probability_norms(TensorView src, TensorView mask, const int* positions,
                                  const int* queries, double* norms, int nk, int nq, int nh, int d) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row >= nh * nq)
        return;
    int h = row / nq, qi = row % nq;
    double mx = -INFINITY, scale = sqrt(double(d));
    for (int ki = 0; ki < nk; ki++)
        if (visible(mask, positions, queries, ki, qi))
            mx = fmax(mx, double(read_t(src, ki, qi, h)) / scale);
    double z = 0;
    for (int ki = 0; ki < nk; ki++)
        if (visible(mask, positions, queries, ki, qi))
            z += exp(read_t(src, ki, qi, h) / scale - mx);
    norms[2 * row] = mx;
    norms[2 * row + 1] = z;
}
__global__ void collect_importance(TensorView src, TensorView mask, const int* positions,
                                   const int* queries, const double* norms, double* sums,
                                   uint64_t* counts, int nk, int nq, int nh, int d, bool probability) {
    int ki = blockIdx.x * blockDim.x + threadIdx.x;
    if (ki >= nk || positions[ki] < 0)
        return;
    double s = 0;
    uint64_t n = 0;
    for (int h = 0; h < nh; h++)
        for (int qi = 0; qi < nq; qi++)
            if (visible(mask, positions, queries, ki, qi)) {
                float v = read_t(src, ki, qi, h);
                if (probability) {
                    int row = h * nq + qi;
                    double z = norms[2 * row + 1];
                    if (z > 0) {
                        s += exp(v / sqrt(double(d)) - norms[2 * row]) / z;
                        n++;
                    }
                } else if (v > 0) {
                    s += v;
                    n++;
                }
            }
    sums[positions[ki]] += s;
    counts[positions[ki]] += n;
}
__global__ void remap_importance(const double* in, const uint64_t* counts, double* out,
                                 uint64_t* out_counts, const int* mapping, int n) {
    int p = blockIdx.x * blockDim.x + threadIdx.x;
    if (p < n && mapping[p] >= 0) {
        out[mapping[p]] = in[p];
        out_counts[mapping[p]] = counts[p];
    }
}
class CudaAttentionImpl final : public CudaAttention {
    CudaHookConfig c_{};
    GateLayout layout_{0, 0};
    Buffer<float> history_, weights_, kpools_, masks_;
    Buffer<int> valid_, positions_, queries_, counts_;
    Buffer<double> grad_, partial_grad_, importance_, norms_;
    Buffer<uint64_t> importance_count_;
    Buffer<DeviceStats> totals_, rows_;
    cudaStream_t last_ = nullptr;

  public:
    ~CudaAttentionImpl() override = default; // run/snapshot/begin synchronize before returning
    void begin(const CudaHookConfig& c, const std::vector<float>& w) override {
        ck(cudaSetDevice(0), "select device");
        c_ = c;
        layout_ = GateLayout(c.dim, c.hidden);
        if (c.dim <= 0 || c.dim > MAX_D || c.hidden > MAX_H || c.layers < 1 || c.context < 1 ||
            c.kv_heads < 1 || c.block < 1 || c.every_n < 1 || !std::isfinite(c.tau) || c.tau <= 0 ||
            (c.gated && !c.random && c.hidden < 1))
            throw std::runtime_error(
                "STRICT CUDA hook: unsupported dimensions (head<=256, hidden<=128)");
        if (c.gated && !c.random && int(w.size()) != layout_.size)
            throw std::runtime_error("CUDA gate weight shape");
        history_.resize(c.gated ? size_t(c.layers) * c.kv_heads * c.context * c.dim : 0);
        valid_.resize(c.gated ? size_t(c.layers) * c.kv_heads * c.context : 0);
        history_.zero();
        valid_.zero();
        weights_.put(w);
        grad_.resize(c.training && !c.random ? w.size() : 0);
        grad_.zero();
        importance_.resize(c.context);
        importance_.zero();
        importance_count_.resize(c.context);
        importance_count_.zero();
        totals_.resize(1);
        totals_.zero();
        ck(cudaStreamSynchronize(nullptr), "reset hook");
        last_ = nullptr;
    }
    void remap_positions(const std::vector<int>& mapping) override {
        vector_shape(mapping.size(), size_t(c_.context));
        Buffer<int> map;
        map.put(mapping, last_);
        Buffer<double> sums(c_.context);
        Buffer<uint64_t> counts(c_.context);
        sums.zero(last_);
        counts.zero(last_);
        valid_.zero(last_);
        remap_importance<<<(c_.context + 127) / 128, 128, 0, last_>>>(
            importance_.get(), importance_count_.get(), sums.get(), counts.get(), map.get(),
            c_.context);
        launched();
        ck(cudaMemcpyAsync(importance_.get(), sums.get(), c_.context * sizeof(double),
                           cudaMemcpyDeviceToDevice, last_),
           "remap importance");
        ck(cudaMemcpyAsync(importance_count_.get(), counts.get(), c_.context * sizeof(uint64_t),
                           cudaMemcpyDeviceToDevice, last_),
           "remap counts");
        ck(cudaStreamSynchronize(last_), "remap hook state");
    }
    void run(ggml_tensor* out, int layer, const std::vector<int>& cellpos,
             const std::vector<int>& querypos, void* stream) override {
        ck(cudaSetDevice(0), "select device");
        auto s = static_cast<cudaStream_t>(stream);
        last_ = s;
        auto* scores = out->src[0];
        auto* q = out->src[1];
        auto* k = out->src[2];
        auto* mask = out->src[3];
        if (layer < 0 || layer >= c_.layers || !scores || !q || !k || !scores->data || !out->data ||
            scores->type != GGML_TYPE_F32 || out->type != GGML_TYPE_F32 ||
            !ggml_is_contiguous(scores) || !ggml_is_contiguous(out) || q->ne[3] != 1 || k->ne[3] != 1 ||
            scores->ne[3] != 1 || (q->type != GGML_TYPE_F32 && q->type != GGML_TYPE_F16) ||
            (k->type != GGML_TYPE_F32 && k->type != GGML_TYPE_F16) ||
            (mask && mask->type != GGML_TYPE_F32 && mask->type != GGML_TYPE_F16))
            throw std::runtime_error("STRICT CUDA hook tensor/layout/type mismatch");
        int nk = int(scores->ne[0]), nq = int(scores->ne[1]), nh = int(scores->ne[2]),
            nkv = int(k->ne[2]), d = int(q->ne[0]);
        if (nkv != c_.kv_heads || d != c_.dim || k->ne[0] != d || nh % nkv ||
            int(querypos.size()) != nq || int(cellpos.size()) < nk)
            throw std::runtime_error("STRICT CUDA hook Q/K or position shape mismatch");
        for (int p : querypos)
            if (p < 0 || p >= c_.context)
                throw std::runtime_error("CUDA query position outside context");
        for (int i = 0; i < nk; i++)
            if (cellpos[i] >= c_.context)
                throw std::runtime_error("CUDA key position outside context");
        ck(cudaMemcpyAsync(out->data, scores->data, ggml_nbytes(out), cudaMemcpyDeviceToDevice, s),
           "score identity D2D");
        bool gated = c_.gated && layer % c_.every_n == 0;
        if (!gated && !c_.collect) {
            accumulate_stats<<<1, 1, 0, s>>>(totals_.get(), nullptr, 0, false, 0);
            launched();
            ck(cudaStreamSynchronize(s), "hook identity");
            return;
        }
        positions_.put(cellpos, s);
        queries_.put(querypos, s);
        int rows = nq * nkv, blocks = (c_.context + c_.block - 1) / c_.block;
        rows_.resize(gated ? rows : 0);
        rows_.zero(s);
        if (c_.collect) {
            norms_.resize(c_.probability ? size_t(2) * nh * nq : 0);
            if (c_.probability) {
                probability_norms<<<(nh * nq + 127) / 128, 128, 0, s>>>(
                    view(scores), view(mask), positions_.get(), queries_.get(), norms_.get(), nk, nq,
                    nh, d);
                launched();
            }
            collect_importance<<<(nk + 127) / 128, 128, 0, s>>>(
                view(scores), view(mask), positions_.get(), queries_.get(), norms_.get(),
                importance_.get(), importance_count_.get(), nk, nq, nh, d, c_.probability);
            launched();
        }
        if (gated) {
            auto* history = history_.get() + size_t(layer) * nkv * c_.context * d;
            auto* valid = valid_.get() + size_t(layer) * nkv * c_.context;
            store_queries<<<(nkv * nq * d + 127) / 128, 128, 0, s>>>(
                view(q), queries_.get(), history, valid, nkv, nh / nkv, c_.context, d, nq);
            launched();
            kpools_.resize(size_t(nkv) * blocks * d);
            counts_.resize(nkv * blocks);
            pool_keys<<<(nkv * blocks * d + 127) / 128, 128, 0, s>>>(
                view(k), positions_.get(), kpools_.get(), counts_.get(), nk, nkv, blocks, c_.block, d);
            launched();
            masks_.resize(size_t(rows) * blocks);
            masks_.zero(s);
            partial_grad_.resize(c_.training && !c_.random ? size_t(rows) * layout_.size : 0);
            partial_grad_.zero(s);
            gate_rows<<<rows, THREADS, 0, s>>>(
                c_, layout_, history, valid, kpools_.get(), counts_.get(), queries_.get(), nq, blocks,
                layer, weights_.get(), masks_.get(), partial_grad_.get(), rows_.get());
            launched();
            apply_masks<<<rows, THREADS, 0, s>>>(view(scores), view(out), view(mask), positions_.get(),
                                                 queries_.get(), masks_.get(), rows_.get(), nk, nq,
                                                 nh / nkv, blocks, c_.block, c_.mask_kind);
            launched();
            if (c_.training && !c_.random) {
                reduce_grad<<<(layout_.size + 255) / 256, 256, 0, s>>>(grad_.get(), partial_grad_.get(),
                                                                       rows, layout_.size);
                launched();
            }
        }
        accumulate_stats<<<1, 1, 0, s>>>(totals_.get(), rows_.get(), gated ? rows : 0,
                                         c_.collect && c_.probability, nh * nq);
        launched();
        // Graph capture is disabled: metadata changes on every decode. Synchronize here
        // to surface failures before any subsequent graph operation can hide them.
        ck(cudaStreamSynchronize(s), "attention/gate kernels");
    }
    CudaHookSnapshot snapshot() const override {
        auto v = totals_.host(last_).at(0);
        CudaHookSnapshot r;
        r.calls = v.calls;
        r.causal = v.causal;
        r.eligible = v.eligible;
        r.decisions = v.decisions;
        r.masked = v.masked;
        r.changed = v.changed;
        r.negative_zeroed = v.negative_zeroed;
        r.probability_rows = v.probability_rows;
        r.mask_sum = v.mask_sum;
        r.eligible_mask_sum = v.eligible_mask_sum;
        r.gradient = grad_.host(last_);
        r.importance_sum = importance_.host(last_);
        r.importance_count = importance_count_.host(last_);
        return r;
    }
};
} // namespace
bool cuda_compiled() {
    return true;
}
CudaInfo cuda_require_device() {
    const char* unified = std::getenv("GGML_CUDA_ENABLE_UNIFIED_MEMORY");
    if (unified && std::atoi(unified) != 0)
        throw std::runtime_error(
            "STRICT CUDA forbids GGML_CUDA_ENABLE_UNIFIED_MEMORY (no host oversubscription)");
    int n = 0;
    ck(cudaGetDeviceCount(&n), "enumerate GPU");
    if (n != 1)
        throw std::runtime_error("STRICT CUDA requires exactly one visible NVIDIA GPU. Select it with "
                                 "CUDA_VISIBLE_DEVICES; CPU fallback forbidden.");
    ck(cudaSetDevice(0), "select GPU");
    ck(cudaFree(nullptr), "initialize GPU");
    cudaDeviceProp p{};
    ck(cudaGetDeviceProperties(&p, 0), "device properties");
    if (p.major < 7)
        throw std::runtime_error("STRICT CUDA supports compute capability >=7.0");
    if (p.integrated)
        throw std::runtime_error("STRICT CUDA profile requires a discrete VRAM GPU");
    CudaInfo i;
    i.name = p.name;
    i.major = p.major;
    i.minor = p.minor;
    i.total_bytes = p.totalGlobalMem;
    i.compiled = CUDART_VERSION;
    ck(cudaDriverGetVersion(&i.driver), "driver version");
    ck(cudaRuntimeGetVersion(&i.runtime), "runtime version");
    size_t free = 0, total = 0;
    ck(cudaMemGetInfo(&free, &total), "VRAM query");
    i.free_bytes = free;
    std::ostringstream u;
    u << "GPU-" << std::hex;
    int index = 0;
    for (unsigned char b : p.uuid.bytes) {
        if (index == 4 || index == 6 || index == 8 || index == 10)
            u << '-';
        u.width(2);
        u.fill('0');
        u << unsigned(b);
        index++;
    }
    i.uuid = u.str();
    return i;
}
void cuda_adam(std::vector<float>& w, std::vector<float>& m, std::vector<float>& v, uint64_t step,
               const std::vector<double>& g, double lr, double clip, double decay) {
    vector_shape(w.size(), g.size());
    DeviceAdam a(w, m, v);
    a.grad.put(g);
    a.update(step, lr, clip, decay);
    a.download(w, m, v);
}
CudaUpdate cuda_policy_update(std::vector<float>& w, std::vector<float>& m, std::vector<float>& v,
                              uint64_t step, const std::vector<std::vector<double>>& scores,
                              const std::vector<double>& utility, double baseline, double lr,
                              double decay) {
    vector_shape(scores.size(), utility.size());
    std::vector<double> flat;
    flat.reserve(scores.size() * w.size());
    for (const auto& g : scores) {
        vector_shape(g.size(), w.size());
        flat.insert(flat.end(), g.begin(), g.end());
    }
    DeviceAdam a(w, m, v);
    Buffer<double> ds, du;
    ds.put(flat);
    du.put(utility);
    Buffer<float> old;
    old.put(w);
    policy_gradient<<<(w.size() + 255) / 256, 256>>>(ds.get(), du.get(), int(scores.size()),
                                                     int(w.size()), baseline, a.grad.get());
    launched();
    a.update(step, lr, 1, decay);
    difference_kernel<<<1, 1>>>(old.get(), a.w.get(), w.size(), a.meta.get());
    launched();
    auto meta = a.meta.host();
    a.download(w, m, v);
    return {meta[0], meta[2]};
}
double cuda_reward_pair(std::vector<float>& w, std::vector<float>& m, std::vector<float>& v,
                        uint64_t step, const std::vector<float>& chosen,
                        const std::vector<float>& rejected, double lr, double decay) {
    vector_shape(w.size(), chosen.size());
    vector_shape(w.size(), rejected.size());
    DeviceAdam a(w, m, v);
    Buffer<float> ca, re;
    ca.put(chosen);
    re.put(rejected);
    Buffer<double> meta(2);
    reward_delta<<<1, 1>>>(a.w.get(), ca.get(), re.get(), int(w.size()), meta.get());
    launched();
    reward_gradient<<<(w.size() + 255) / 256, 256>>>(ca.get(), re.get(), int(w.size()), meta.get(),
                                                     a.grad.get());
    launched();
    a.update(step, lr, 1, decay);
    double loss = meta.host()[1];
    a.download(w, m, v);
    return loss;
}
CudaCalibration
cuda_reward_calibrate(const std::vector<float>& w,
                      const std::vector<std::pair<std::vector<float>, std::vector<float>>>& pairs) {
    if (pairs.empty())
        return {};
    if (w.empty())
        throw std::runtime_error("Empty CUDA reward weights");
    std::vector<float> features;
    features.reserve(pairs.size() * 2 * w.size());
    for (const auto& p : pairs) {
        vector_shape(w.size(), p.first.size());
        vector_shape(w.size(), p.second.size());
        features.insert(features.end(), p.first.begin(), p.first.end());
        features.insert(features.end(), p.second.begin(), p.second.end());
    }
    Buffer<float> dw, df;
    dw.put(w);
    df.put(features);
    Buffer<double> scores(2 * pairs.size()), meta(3);
    reward_scores<<<(2 * pairs.size() + 127) / 128, 128>>>(dw.get(), df.get(), int(w.size()),
                                                           int(2 * pairs.size()), scores.get());
    launched();
    reward_calibration<<<1, 1>>>(scores.get(), int(pairs.size()), meta.get());
    launched();
    auto result = meta.host();
    for (double x : result)
        if (!std::isfinite(x))
            throw std::runtime_error("Nonfinite CUDA reward calibration");
    return {result[0], result[1], result[2]};
}
double cuda_reward_score(const std::vector<float>& w, const std::vector<float>& feature, double mean,
                         double sd) {
    vector_shape(w.size(), feature.size());
    Buffer<float> dw, df;
    dw.put(w);
    df.put(feature);
    Buffer<double> score(1);
    reward_scores<<<1, 1>>>(dw.get(), df.get(), int(w.size()), 1, score.get());
    launched();
    reward_normalize_score<<<1, 1>>>(score.get(), mean, sd);
    launched();
    auto result = score.host()[0];
    if (!std::isfinite(result))
        throw std::runtime_error("Nonfinite CUDA reward score");
    return result;
}
std::vector<float> cuda_normalize(const std::vector<float>& v) {
    if (v.empty())
        throw std::runtime_error("Empty CUDA vector");
    Buffer<float> a;
    a.put(v);
    Buffer<double> s(1);
    vector_norm<<<1, 1>>>(a.get(), int(v.size()), s.get());
    launched();
    vector_normalize<<<(v.size() + 255) / 256, 256>>>(a.get(), int(v.size()), s.get());
    launched();
    return a.host();
}
double cuda_dot(const std::vector<float>& x, const std::vector<float>& y) {
    vector_shape(x.size(), y.size());
    Buffer<float> a, b;
    a.put(x);
    b.put(y);
    Buffer<double> s(1);
    vector_dot<<<1, 1>>>(a.get(), b.get(), int(x.size()), s.get());
    launched();
    return s.host()[0];
}
double cuda_logprob(const std::vector<float>& l, int token) {
    if (token < 0 || token >= int(l.size()))
        throw std::runtime_error("CUDA token outside vocabulary");
    Buffer<float> a;
    a.put(l);
    Buffer<double> s(1);
    logprob_kernel<<<1, 1>>>(a.get(), int(l.size()), token, s.get());
    launched();
    return s.host()[0];
}
double cuda_kl(const std::vector<float>& x, const std::vector<float>& y) {
    vector_shape(x.size(), y.size());
    Buffer<float> a, b;
    a.put(x);
    b.put(y);
    Buffer<double> s(1);
    kl_kernel<<<1, 1>>>(a.get(), b.get(), int(x.size()), s.get());
    launched();
    return s.host()[0];
}
int cuda_sample(const std::vector<float>& logits, uint64_t seed, double temp, int topk) {
    if (logits.empty())
        throw std::runtime_error("Empty CUDA logits");
    Buffer<float> l;
    l.put(logits);
    Buffer<TokenScore> s(logits.size());
    Buffer<int> out(1);
    token_scores<<<(logits.size() + 255) / 256, 256>>>(l.get(), s.get(), int(logits.size()));
    launched();
    auto begin = thrust::device_pointer_cast(s.get());
    thrust::sort(thrust::cuda::par, begin, begin + logits.size(), TokenLess{});
    launched();
    int k = topk <= 0 ? int(logits.size()) : std::min(topk, int(logits.size()));
    token_sample<<<1, 1>>>(s.get(), k, seed, temp, out.get());
    launched();
    return out.host()[0];
}
CudaGateProbe cuda_gate_probe(const std::vector<float>& q, const std::vector<float>& k,
                              const std::vector<float>& w, int hidden, double dd) {
    vector_shape(q.size(), k.size());
    GateLayout l(int(q.size()), hidden);
    if (l.d > MAX_D || hidden < 1 || hidden > MAX_H || int(w.size()) != l.size)
        throw std::runtime_error("CUDA probe gate dimensions");
    Buffer<float> a, b, c, logits(2);
    a.put(q);
    b.put(k);
    c.put(w);
    Buffer<double> grad(w.size());
    grad.zero();
    probe_gate<<<1, THREADS>>>(a.get(), b.get(), c.get(), l, dd, logits.get(), grad.get());
    launched();
    auto z = logits.host();
    return {z[0], z[1], grad.host()};
}
std::shared_ptr<CudaAttention> make_cuda_attention() {
    return std::make_shared<CudaAttentionImpl>();
}
} // namespace ctxlab
