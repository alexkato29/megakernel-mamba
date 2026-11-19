#include "api.h"
#include "helpers.h"

constexpr int THREADS = 256;

__device__ void update_single_state_channel(const float* x, const float* dt_raw,
                                            const float* b, const float* c, float* H,
                                            const float* a, const float* dt_bias,
                                            const float* d, float* out,
                                            const int channel, const int nheads,
                                            const int nchannels, const int nstates) {
    const int head = channel / (nchannels / nheads);

    const float dt = softplus(dt_raw[head] + dt_bias[head]);
    const float decay = expf(dt * a[head]);
    const float x_ch = x[channel];

    float sum = 0.0f;
    for (int state = 0; state < nstates; state++) {
        const float H_cs = decay * H[channel * nstates + state] + dt * x_ch * b[state];
        H[channel * nstates + state] = H_cs;
        sum += H_cs * c[state];
    }

    out[channel] = sum + d[head] * x_ch;
}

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
