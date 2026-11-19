#include "api.h"

constexpr int THREADS = 256;

__global__ void add_kernel(const float* x, const float* y, float* out, const int size) {
    const int i = blockIdx.x * blockDim.x + threadIdx.x;
    if (i < size) out[i] = x[i] + y[i];
}

void add(torch::Tensor x, torch::Tensor y, torch::Tensor out) {
    const int size = out.size(0);
    add_kernel<<<(size + THREADS - 1) / THREADS, THREADS>>>(
        x.data_ptr<float>(), y.data_ptr<float>(), out.data_ptr<float>(), size);
}
