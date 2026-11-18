#include "api.h"

constexpr int THREADS = 256;
constexpr float EPS = 1e-5f; // Taken directly from mamba_ssm

__device__ void rmsnorm_block(const float* v, const float* w, float* out, int size,
                              float* partials, float* shared_scale) {
    int thread = threadIdx.x;
    int threads = blockDim.x;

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

    float scale = *shared_scale;
    for (int i = thread; i < size; i += threads) {
        out[i] = v[i] * scale * w[i];
    }
}

__global__ void rmsnorm_kernel(const float* v, const float* w, float* out, int size) {
    __shared__ float partials[THREADS];
    __shared__ float scale;
    rmsnorm_block(v, w, out, size, partials, &scale);
}

void rmsnorm(torch::Tensor v, torch::Tensor w, torch::Tensor out) {
    rmsnorm_kernel<<<1, THREADS>>>(v.data_ptr<float>(), w.data_ptr<float>(),
                                   out.data_ptr<float>(), v.size(0));
}
