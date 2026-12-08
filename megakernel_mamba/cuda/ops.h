#pragma once
#include <cmath>

constexpr float EPS = 1e-5f; // Taken directly from mamba_ssm
constexpr int THREADS_PER_GEMV_IN_ROW = 32;
constexpr int THREADS_PER_GEMV_OUT_ROW = 32;
constexpr int THREADS_PER_STATE_CHANNEL = 32;
constexpr int THREADS_PER_NORM = 1024;

__device__ inline float silu(const float x) { return x / (1.0f + expf(-x)); }

__device__ inline float softplus(const float x) {
    if (x > 20) return x;
    return log1pf(expf(x));
}

__device__ inline float reduce(float val, const int threads) {
    for (int d = 1; d < threads; d *= 2) {
        val += __shfl_xor_sync(0xffffffff, val, d);
    }
    return val;
}

__device__ inline float dot_row_in(const float* v, const float* W, const int row,
                                   const int cols, const int offset) {
    float sum = 0.0f;
    for (int i = 4 * offset; i < cols; i += 4 * THREADS_PER_GEMV_IN_ROW) {
        const float4 w = *reinterpret_cast<const float4*>(&W[row * cols + i]);
        const float4 x = *reinterpret_cast<const float4*>(&v[i]);
        sum += w.x * x.x + w.y * x.y + w.z * x.z + w.w * x.w;
    }
    return sum;
}

__device__ inline float dot_row_out(const float* v, const float* W, const int row,
                                    const int cols, const int offset) {
    float sum = 0.0f;
    for (int i = 4 * offset; i < cols; i += 4 * THREADS_PER_GEMV_OUT_ROW) {
        const float4 w = *reinterpret_cast<const float4*>(&W[row * cols + i]);
        const float4 x = *reinterpret_cast<const float4*>(&v[i]);
        sum += w.x * x.x + w.y * x.y + w.z * x.z + w.w * x.w;
    }
    return sum;
}

__device__ inline float compute_gate(const float* y, const float* z, float* g,
                                     const int size) {
    float partial = 0.0f;
    for (int i = threadIdx.x; i < size; i += blockDim.x) {
        const float gate = y[i] * silu(z[i]);
        g[i] = gate;
        partial += gate * gate;
    }
    return partial;
}

__device__ inline float sum_squares(const float* v, const int size) {
    float partial = 0.0f;
    for (int i = threadIdx.x; i < size; i += blockDim.x) {
        partial += v[i] * v[i];
    }
    return partial;
}

__device__ inline void rmsnorm_block(const float partial, const float* v,
                                     const float* w, float* partials,
                                     float* shared_scale, float* out, const int size) {
    const int thread = threadIdx.x;
    const int lane = thread % 32;
    const int threads = blockDim.x;

    float warp_sum = reduce(partial, 32);
    if (lane == 0) partials[thread / 32] = warp_sum;
    __syncthreads();

    if (thread == 0) {
        float sum = 0.0f;
        for (int i = 0; i < threads / 32; i++) {
            sum += partials[i];
        }
        *shared_scale = 1.0f / sqrtf(sum / size + EPS);
    }
    __syncthreads();

    const float scale = *shared_scale;
    for (int i = thread; i < size; i += threads) {
        out[i] = v[i] * scale * w[i];
    }
}

__device__ inline void conv_single_channel(const float* x, float* hist, const float* W,
                                           const float* bias, float* out, const int c) {
    float sum = bias[c];
    for (int offset = 0; offset < 3; offset++)
        sum += hist[c * 3 + offset] * W[c * 4 + offset];
    sum += x[c] * W[c * 4 + 3];

    out[c] = silu(sum);

    hist[c * 3 + 0] = hist[c * 3 + 1];
    hist[c * 3 + 1] = hist[c * 3 + 2];
    hist[c * 3 + 2] = x[c];
}

__device__ inline float update_states(const float* x, const float* dt_raw,
                                      const float* b, const float* c, float* H,
                                      const float* a, const float* dt_bias,
                                      const int channel, const int head,
                                      const int nstates, const int offset) {
    const float dt = softplus(dt_raw[head] + dt_bias[head]);
    const float decay = expf(dt * a[head]);
    const float input = dt * x[channel];

    float sum = 0.0f;
    for (int state = offset; state < nstates; state += THREADS_PER_STATE_CHANNEL) {
        const float h = decay * H[channel * nstates + state] + input * b[state];
        H[channel * nstates + state] = h;
        sum += h * c[state];
    }
    return sum;
}
