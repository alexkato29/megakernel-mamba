#include "api.h"
#include "ops.h"

constexpr int THREADS = 256;

__global__ void conv_step_kernel(const float* x, float* hist, const float* W,
                                 const float* bias, float* out, const int channels) {
    const int channel = blockIdx.x * blockDim.x + threadIdx.x;
    if (channel < channels) conv_single_channel(x, hist, W, bias, out, channel);
}

void conv_step(torch::Tensor x, torch::Tensor hist, torch::Tensor W, torch::Tensor bias,
               torch::Tensor out) {
    const int channels = out.size(0);
    conv_step_kernel<<<(channels + THREADS - 1) / THREADS, THREADS>>>(
        x.data_ptr<float>(), hist.data_ptr<float>(), W.data_ptr<float>(),
        bias.data_ptr<float>(), out.data_ptr<float>(), channels);
}
