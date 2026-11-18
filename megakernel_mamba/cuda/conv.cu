#include "api.h"

constexpr int THREADS = 256;

__device__ float silu(float x) { return x / (1.0f + expf(-x)); }

__device__ void conv_single_channel(const float* x, float* hist, const float* W,
                                    const float* bias, float* out, int c) {
    float sum = bias[c];
    for (int offset = 0; offset < 3; offset++)
        sum += hist[c * 3 + offset] * W[c * 4 + offset];
    sum += x[c] * W[c * 4 + 3];

    out[c] = silu(sum);

    hist[c * 3 + 0] = hist[c * 3 + 1];
    hist[c * 3 + 1] = hist[c * 3 + 2];
    hist[c * 3 + 2] = x[c];
}

__global__ void conv_step_kernel(const float* x, float* hist, const float* W,
                                 const float* bias, float* out, int channels) {
    int channel = blockIdx.x * blockDim.x + threadIdx.x;
    if (channel < channels) conv_single_channel(x, hist, W, bias, out, channel);
}

void conv_step(torch::Tensor x, torch::Tensor hist, torch::Tensor W, torch::Tensor bias,
               torch::Tensor out) {
    int channels = out.size(0);
    conv_step_kernel<<<(channels + THREADS - 1) / THREADS, THREADS>>>(
        x.data_ptr<float>(), hist.data_ptr<float>(), W.data_ptr<float>(),
        bias.data_ptr<float>(), out.data_ptr<float>(), channels);
}
