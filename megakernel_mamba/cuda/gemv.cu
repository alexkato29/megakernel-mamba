#include "api.h"

constexpr int THREADS = 256;

__device__ float dot_row(const float* v, const float* W, const int row,
                         const int cols) {
    float sum = 0.0f;
    for (int i = 0; i < cols; i++) {
        sum += W[row * cols + i] * v[i];
    }
    return sum;
}

__global__ void gemv_kernel(const float* v, const float* W, float* out, const int rows,
                            const int cols) {
    const int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < rows) out[row] = dot_row(v, W, row, cols);
}

void gemv(torch::Tensor v, torch::Tensor W, torch::Tensor out) {
    const int rows = W.size(0);
    const int cols = W.size(1);
    gemv_kernel<<<(rows + THREADS - 1) / THREADS, THREADS>>>(
        v.data_ptr<float>(), W.data_ptr<float>(), out.data_ptr<float>(), rows, cols);
}
