#pragma once
#include <cmath>

constexpr float EPS = 1e-5f; // Taken directly from mamba_ssm
constexpr int THREADS_PER_GEMV_IN_ROW = 32;
constexpr int THREADS_PER_GEMV_OUT_ROW = 128;
constexpr int THREADS_PER_STATE_CHANNEL = 32;
constexpr int THREADS_PER_NORM = 1024;
constexpr int SPIN_CAP = 1 << 26;
constexpr int STATE_CHANNELS_PER_BLOCK = 16;
// These kernels rely on reduces that only work within one warp
static_assert(THREADS_PER_GEMV_IN_ROW <= 32 && THREADS_PER_STATE_CHANNEL <= 32);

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

__device__ inline void warp_sums(float val, float* slots) {
    const int lane = threadIdx.x % 32;
    const int warp = threadIdx.x / 32;
    const float warp_sum = reduce(val, 32);
    if (lane == 0) slots[warp] = warp_sum;
    __syncthreads();
}

__device__ inline void grid_sync(unsigned long long* counter,
                                 const unsigned long long expected) {
    __syncthreads();
    if (threadIdx.x == 0) {
        __threadfence();
        atomicAdd(counter, 1ull);
        unsigned long long seen = 0;
        for (int spins = 0; seen < expected; spins++) {
            asm volatile("ld.acquire.gpu.global.u64 %0, [%1];"
                         : "=l"(seen)
                         : "l"(counter)
                         : "memory");
            if (spins == SPIN_CAP) asm volatile("trap;");
        }
    }
    __syncthreads();
}

__device__ inline float dot_row_normed(const float* v, const float* W_folded,
                                       float* dots, float* squares, const int rows,
                                       const int row, const int cols, const int offset,
                                       const int threads_per_row) {
    float partial_dot = 0.0f;
    float partial_sq = 0.0f;
    if (row < rows) {
        #pragma unroll 3
        for (int i = 4 * offset; i < cols; i += 4 * threads_per_row) {
            const float4 w =
                *reinterpret_cast<const float4*>(&W_folded[row * cols + i]);
            const float4 x = *reinterpret_cast<const float4*>(&v[i]);
            partial_dot += w.x * x.x + w.y * x.y + w.z * x.z + w.w * x.w;
            partial_sq += x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w;
        }
    }
    float dot = 0.0f;
    float sq = 0.0f;
    if (threads_per_row <= 32) {
        dot = reduce(partial_dot, threads_per_row);
        sq = reduce(partial_sq, threads_per_row);
    } else {
        warp_sums(partial_dot, dots);
        warp_sums(partial_sq, squares);
        if (offset == 0) {
            for (int i = 0; i < threads_per_row / 32; i++) {
                dot += dots[threadIdx.x / 32 + i];
                sq += squares[threadIdx.x / 32 + i];
            }
        }
    }
    const float scale = 1.0f / sqrtf(sq / cols + EPS);
    return dot * scale;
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
    const int threads = blockDim.x;

    warp_sums(partial, partials);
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

__device__ inline void conv_single_channel(const float x, const float* hist,
                                           const float* W, const float* bias,
                                           float* out, const int c) {
    float sum = bias[c];
    for (int offset = 0; offset < 3; offset++)
        sum += hist[c * 3 + offset] * W[c * 4 + offset];
    sum += x * W[c * 4 + 3];

    out[c] = silu(sum);
}

__device__ inline void shift_history(const float* x, float* hist, const int c) {
    const float h1 = hist[c * 3 + 1];
    const float h2 = hist[c * 3 + 2];
    hist[c * 3 + 0] = h1;
    hist[c * 3 + 1] = h2;
    hist[c * 3 + 2] = x[c];
}

__device__ inline float update_states(const float x, const float dt, const float decay,
                                      const float* b, const float* c, float* H,
                                      const int channel, const int nstates,
                                      const int offset) {
    const float input = dt * x;

    float sum = 0.0f;
    for (int i = 4 * offset; i < nstates; i += 4 * THREADS_PER_STATE_CHANNEL) {
        float4* states = reinterpret_cast<float4*>(&H[channel * nstates + i]);
        const float4 old = *states;
        const float4 in = *reinterpret_cast<const float4*>(&b[i]);
        const float4 read = *reinterpret_cast<const float4*>(&c[i]);
        const float4 h =
            make_float4(decay * old.x + input * in.x, decay * old.y + input * in.y,
                        decay * old.z + input * in.z, decay * old.w + input * in.w);
        *states = h;
        sum += h.x * read.x + h.y * read.y + h.z * read.z + h.w * read.w;
    }
    return sum;
}
