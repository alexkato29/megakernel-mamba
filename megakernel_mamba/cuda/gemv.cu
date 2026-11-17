#include "api.h"

constexpr int THREADS = 256;

__device__ float dot_row(const float* W, const float* v, int row, int cols) {
    float sum = 0.0f;
    for (int i = 0; i < cols; i++) {
        sum += W[row * cols + i] * v[i];
    }
    return sum;
}

__global__ void gemv_kernel(const float* W, const float* v, float* out, int rows,
                            int cols) {
    int row = blockIdx.x * blockDim.x + threadIdx.x;
    if (row < rows) out[row] = dot_row(W, v, row, cols);
}

void gemv(torch::Tensor W, torch::Tensor v, torch::Tensor out) {
    int rows = W.size(0);
    int cols = W.size(1);
    gemv_kernel<<<(rows + THREADS - 1) / THREADS, THREADS>>>(
        W.data_ptr<float>(), v.data_ptr<float>(), out.data_ptr<float>(), rows, cols);
}
