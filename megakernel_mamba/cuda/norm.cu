#include "api.h"
#include "ops.h"

constexpr int THREADS = 256;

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
