#include <cooperative_groups.h>

#include "mamba.h"
#include "ops.h"

constexpr int THREADS = 256;

struct Layer {
    float* u;
    float* hist;
    float* H;
    const float* input_norm;
    const float* W_in;
    const float* W_conv;
    const float* conv_bias;
    const float* a;
    const float* dt_bias;
    const float* d;
    const float* rms_weight;
    const float* W_out;
    float* normed;
    float* projected;
    float* conv_out;
    float* y;
    float* gated;
    int d_model, d_inner, d_state, d_xbc, heads;
};

__global__ void mamba_kernel(const Layer p) {
    const int block = blockIdx.x;
    const int thread = block * blockDim.x + threadIdx.x;
    const int rows = p.d_inner + p.d_xbc + p.heads;

    __shared__ float partials[THREADS];
    __shared__ float scale;
    extern __shared__ float g[];

    if (block == 0)
        rmsnorm_block(p.u, p.input_norm, partials, &scale, p.normed, p.d_model);
    cooperative_groups::this_grid().sync();

    if (thread < rows)
        p.projected[thread] = dot_row(p.normed, p.W_in, thread, p.d_model);
    cooperative_groups::this_grid().sync();

    float* z = p.projected;
    float* xbc = z + p.d_inner;
    float* dt_raw = xbc + p.d_xbc;
    if (thread < p.d_xbc)
        conv_single_channel(xbc, p.hist, p.W_conv, p.conv_bias, p.conv_out, thread);
    cooperative_groups::this_grid().sync();

    float* x = p.conv_out;
    float* b = x + p.d_inner;
    float* c = b + p.d_state;
    if (thread < p.d_inner)
        update_single_state_channel(x, dt_raw, b, c, p.H, p.a, p.dt_bias, p.d, p.y,
                                    thread, p.heads, p.d_inner, p.d_state);
    cooperative_groups::this_grid().sync();

    if (block == 0) {
        compute_gate(p.y, z, g, p.d_inner);
        rmsnorm_block(g, p.rms_weight, partials, &scale, p.gated, p.d_inner);
    }
    cooperative_groups::this_grid().sync();

    if (thread < p.d_model)
        p.u[thread] = p.u[thread] + dot_row(p.gated, p.W_out, thread, p.d_inner);
}

void Mamba::block_step(int layer, torch::Tensor u, torch::Tensor hist,
                       torch::Tensor H) {
    Layer p;
    p.u = u.data_ptr<float>();
    p.hist = hist.data_ptr<float>();
    p.H = H.data_ptr<float>();
    p.input_norm = input_norm[layer].data_ptr<float>();
    p.W_in = W_in[layer].data_ptr<float>();
    p.W_conv = W_conv[layer].data_ptr<float>();
    p.conv_bias = conv_biases[layer].data_ptr<float>();
    p.a = a[layer].data_ptr<float>();
    p.dt_bias = dt_bias[layer].data_ptr<float>();
    p.d = d[layer].data_ptr<float>();
    p.rms_weight = rms_weight[layer].data_ptr<float>();
    p.W_out = W_out[layer].data_ptr<float>();
    p.normed = normed.data_ptr<float>();
    p.projected = projected.data_ptr<float>();
    p.conv_out = conv_out.data_ptr<float>();
    p.y = y.data_ptr<float>();
    p.gated = gated.data_ptr<float>();
    p.d_model = u.size(0);
    p.d_inner = d_inner;
    p.d_state = d_state;
    p.d_xbc = d_xbc;
    p.heads = heads;

    const int blocks = (d_inner + d_xbc + heads + THREADS - 1) / THREADS;
    void* args[] = {&p};
    const cudaError_t status = cudaLaunchCooperativeKernel(
        (void*)mamba_kernel, blocks, THREADS, args, d_inner * sizeof(float), 0);
    TORCH_CHECK(status == cudaSuccess, cudaGetErrorString(status));
}
