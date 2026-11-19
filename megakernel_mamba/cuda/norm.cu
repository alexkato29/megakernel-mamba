#include "api.h"
#include "helpers.h"

constexpr int THREADS = 256;
constexpr float EPS = 1e-5f; // Taken directly from mamba_ssm

__device__ void compute_gate(const float* y, const float* z, float* g, const int size) {
    for (int i = threadIdx.x; i < size; i += blockDim.x)
        g[i] = y[i] * silu(z[i]);
}

__device__ void rmsnorm_block(const float* v, const float* w, float* partials,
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

__global__ void rmsnorm_kernel(const float* v, const float* w, float* out,
                               const int size) {
    __shared__ float partials[THREADS];
    __shared__ float scale;
    rmsnorm_block(v, w, partials, &scale, out, size);
}

__global__ void gated_rmsnorm_kernel(const float* y, const float* z, const float* w,
                                     float* out, const int size) {
    __shared__ float partials[THREADS];
    __shared__ float scale;
    extern __shared__ float g[];
    compute_gate(y, z, g, size);
    rmsnorm_block(g, w, partials, &scale, out, size);
}

void rmsnorm(torch::Tensor v, torch::Tensor w, torch::Tensor out) {
    rmsnorm_kernel<<<1, THREADS>>>(v.data_ptr<float>(), w.data_ptr<float>(),
                                   out.data_ptr<float>(), v.size(0));
}

void gated_rmsnorm(torch::Tensor y, torch::Tensor z, torch::Tensor w,
                   torch::Tensor out) {
    const int size = y.size(0);
    gated_rmsnorm_kernel<<<1, THREADS, size * sizeof(float)>>>(
        y.data_ptr<float>(), z.data_ptr<float>(), w.data_ptr<float>(),
        out.data_ptr<float>(), size);
}
