#include "api.h"
#include "ops.h"

constexpr int THREADS = 256;

__global__ void update_state_kernel(const float* x, const float* dt_raw, const float* b,
                                    const float* c, float* H, const float* a,
                                    const float* dt_bias, const float* d, float* out,
                                    const int nheads, const int nchannels,
                                    const int nstates) {
    const int channel = blockIdx.x * blockDim.x + threadIdx.x;
    if (channel < nchannels)
        update_single_state_channel(x, dt_raw, b, c, H, a, dt_bias, d, out, channel,
                                    nheads, nchannels, nstates);
}

void state_update(torch::Tensor x, torch::Tensor dt_raw, torch::Tensor b,
                  torch::Tensor c, torch::Tensor H, torch::Tensor a,
                  torch::Tensor dt_bias, torch::Tensor d, torch::Tensor out) {
    const int nheads = dt_raw.size(0);
    const int nchannels = x.size(0);
    const int nstates = H.size(1);
    update_state_kernel<<<(nchannels + THREADS - 1) / THREADS, THREADS>>>(
        x.data_ptr<float>(), dt_raw.data_ptr<float>(), b.data_ptr<float>(),
        c.data_ptr<float>(), H.data_ptr<float>(), a.data_ptr<float>(),
        dt_bias.data_ptr<float>(), d.data_ptr<float>(), out.data_ptr<float>(), nheads,
        nchannels, nstates);
}
