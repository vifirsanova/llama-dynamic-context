#pragma once
#include <cuda_runtime.h>
#include <cuda_fp16.h>
#include <cstdint>
#include <cmath>
namespace ctxlab::gpu {
constexpr int MAX_D = 256, MAX_H = 128, THREADS = 128;
struct GateLayout {
    int d, h, gamma, beta, w1, b1, w2, b2, size;
    __host__ __device__ GateLayout(int dim, int hidden) : d(dim), h(hidden) {
        gamma = 0;
        beta = d;
        w1 = 2 * d;
        b1 = w1 + h * 3 * d;
        w2 = b1 + h;
        b2 = w2 + 2 * h;
        size = b2 + 2;
    }
};
struct GateScratch {
    float qz[MAX_D], kz[MAX_D], q[MAX_D], k[MAX_D], x[3 * MAX_D], pre[MAX_H], hidden[MAX_H];
    double dp[MAX_H], dx[3 * MAX_D], mq, mk, iq, ik, p, a;
    float z0, z1;
};
__device__ inline double sig(double x) {
    return x >= 0 ? 1.0 / (1.0 + exp(-x)) : exp(x) / (1.0 + exp(x));
}
__device__ inline uint64_t mix(uint64_t x) {
    x += 0x9e3779b97f4a7c15ULL;
    x = (x ^ (x >> 30)) * 0xbf58476d1ce4e5b9ULL;
    x = (x ^ (x >> 27)) * 0x94d049bb133111ebULL;
    return x ^ (x >> 31);
}
__device__ inline double uniform(uint64_t key) {
    // Must match common.cpp uniform01: the key is mixed once more here.
    return (double(mix(key) >> 11) + 0.5) / 9007199254740992.0;
}
__device__ inline uint64_t decision_key(uint64_t seed, int layer, int head, int pos, int block) {
    uint64_t x = mix(seed ^ uint64_t(layer));
    x = mix(x ^ uint64_t(head));
    x = mix(x ^ uint64_t(pos));
    return mix(x ^ uint64_t(block));
}
// Every thread in a block must enter these helpers. Reductions have a fixed order;
// gradient accumulation is per query/head, then a separate deterministic reduction.
__device__ inline void gate_forward(const float* qi, const float* ki, const float* w, GateLayout l,
                                    GateScratch& t) {
    const int tid = int(threadIdx.x);
    if (!tid) {
        double mq = 0, mk = 0;
        for (int i = 0; i < l.d; i++) {
            mq += qi[i];
            mk += ki[i];
        }
        mq /= l.d;
        mk /= l.d;
        double vq = 0, vk = 0;
        for (int i = 0; i < l.d; i++) {
            vq += (qi[i] - mq) * (qi[i] - mq);
            vk += (ki[i] - mk) * (ki[i] - mk);
        }
        t.mq = mq;
        t.mk = mk;
        t.iq = 1.0 / sqrt(vq / l.d + 1e-5);
        t.ik = 1.0 / sqrt(vk / l.d + 1e-5);
    }
    __syncthreads();
    for (int i = tid; i < l.d; i += blockDim.x) {
        t.qz[i] = float((qi[i] - t.mq) * t.iq);
        t.kz[i] = float((ki[i] - t.mk) * t.ik);
        t.q[i] = t.qz[i] * w[l.gamma + i] + w[l.beta + i];
        t.k[i] = t.kz[i] * w[l.gamma + i] + w[l.beta + i];
        t.x[i] = t.q[i];
        t.x[l.d + i] = t.k[i];
        t.x[2 * l.d + i] = t.q[i] * t.k[i];
    }
    __syncthreads();
    for (int h = tid; h < l.h; h += blockDim.x) {
        double z = w[l.b1 + h];
        for (int i = 0; i < 3 * l.d; i++)
            z += double(w[l.w1 + h * 3 * l.d + i] * t.x[i]);
        t.pre[h] = float(z);
        t.hidden[h] = float(z * sig(z));
    }
    __syncthreads();
    if (!tid) {
        float z0 = w[l.b2], z1 = w[l.b2 + 1];
        for (int h = 0; h < l.h; h++) {
            z0 += w[l.w2 + h] * t.hidden[h];
            z1 += w[l.w2 + l.h + h] * t.hidden[h];
        }
        t.z0 = z0;
        t.z1 = z1;
    }
    __syncthreads();
}
__device__ inline void gate_backward(const float* w, GateLayout l, GateScratch& t, double dd,
                                     double* grad) {
    int tid = int(threadIdx.x);
    for (int h = tid; h < l.h; h += blockDim.x) {
        double s = sig(t.pre[h]);
        t.dp[h] = dd * double(w[l.w2 + l.h + h] - w[l.w2 + h]) * (s + t.pre[h] * s * (1 - s));
    }
    __syncthreads();
    for (int i = tid; i < 3 * l.d; i += blockDim.x) {
        double x = 0;
        for (int h = 0; h < l.h; h++)
            x += t.dp[h] * w[l.w1 + h * 3 * l.d + i];
        t.dx[i] = x;
    }
    __syncthreads();
    for (int p = tid; p < l.size; p += blockDim.x) {
        double v = 0;
        if (p < l.beta) {
            int i = p;
            double dq = t.dx[i] + t.dx[2 * l.d + i] * t.k[i],
                   dk = t.dx[l.d + i] + t.dx[2 * l.d + i] * t.q[i];
            v = dq * t.qz[i] + dk * t.kz[i];
        } else if (p < l.w1) {
            int i = p - l.beta;
            v = t.dx[i] + t.dx[2 * l.d + i] * t.k[i] + t.dx[l.d + i] + t.dx[2 * l.d + i] * t.q[i];
        } else if (p < l.b1) {
            int off = p - l.w1, h = off / (3 * l.d), i = off % (3 * l.d);
            v = t.dp[h] * t.x[i];
        } else if (p < l.w2)
            v = t.dp[p - l.b1];
        else if (p < l.w2 + l.h)
            v = -dd * t.hidden[p - l.w2];
        else if (p < l.b2)
            v = dd * t.hidden[p - l.w2 - l.h];
        else
            v = (p == l.b2 ? -dd : dd);
        grad[p] += v;
    }
    __syncthreads();
}
} // namespace ctxlab::gpu
