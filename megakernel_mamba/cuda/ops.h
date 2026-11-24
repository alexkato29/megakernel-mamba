#pragma once
#include <cmath>

constexpr float EPS = 1e-5f; // Taken directly from mamba_ssm

__device__ inline float silu(const float x) { return x / (1.0f + expf(-x)); }

__device__ inline float softplus(const float x) {
    if (x > 20) return x;
    return log1pf(expf(x));
}

__device__ inline float dot_row(const float* v, const float* W, const int row,
                                const int cols) {
    float sum = 0.0f;
    for (int i = 0; i < cols; i++) {
        sum += W[row * cols + i] * v[i];
    }
    return sum;
}

__device__ inline void compute_gate(const float* y, const float* z, float* g,
                                    const int size) {
    for (int i = threadIdx.x; i < size; i += blockDim.x)
        g[i] = y[i] * silu(z[i]);
}

__device__ inline void rmsnorm_block(const float* v, const float* w, float* partials,
                                     float* shared_scale, float* out, const int size) {
    const int thread = threadIdx.x;
    const int threads = blockDim.x;

    float partial = 0.0f;
    for (int i = thread; i < size; i += threads) {
        partial += v[i] * v[i];
    }
    partials[thread] = partial;
    __syncthreads();

    if (thread == 0) {
        float sum = 0.0f;
        for (int i = 0; i < threads; i++) {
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

__device__ inline void update_single_state_channel(
    const float* x, const float* dt_raw, const float* b, const float* c, float* H,
    const float* a, const float* dt_bias, const float* d, float* out, const int channel,
    const int nheads, const int nchannels, const int nstates) {
    const int head = channel / (nchannels / nheads);

    const float dt = softplus(dt_raw[head] + dt_bias[head]);
    const float decay = expf(dt * a[head]);
    const float x_ch = x[channel];

    float sum = 0.0f;
    for (int state = 0; state < nstates; state++) {
        const float H_cs = decay * H[channel * nstates + state] + dt * x_ch * b[state];
        H[channel * nstates + state] = H_cs;
        sum += H_cs * c[state];
    }

    out[channel] = sum + d[head] * x_ch;
}
