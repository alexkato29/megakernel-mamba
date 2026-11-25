#include <cooperative_groups.h>

#include "mamba.h"
#include "ops.h"

constexpr int THREADS = 256;

struct Model {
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
    const float* final_norm;
    float* normed;
    float* projected;
    float* conv_out;
    float* y;
    float* gated;
    float* out;
    int layers, d_model, d_inner, d_state, d_xbc, heads;
};

__global__ void mamba_kernel(const Model p) {
    const int block = blockIdx.x;
    const int thread = block * blockDim.x + threadIdx.x;
    const int rows = p.d_inner + p.d_xbc + p.heads;

    __shared__ float partials[THREADS];
    __shared__ float scale;
    extern __shared__ float g[];

    float* z = p.projected;
    float* xbc = z + p.d_inner;
    float* dt_raw = xbc + p.d_xbc;
    float* x = p.conv_out;
    float* b = x + p.d_inner;
    float* c = b + p.d_state;

    for (int layer = 0; layer < p.layers; layer++) {
        float* hist = p.hist + layer * p.d_xbc * 3;
        float* H = p.H + layer * p.d_inner * p.d_state;
        const float* input_norm = p.input_norm + layer * p.d_model;
        const float* W_in = p.W_in + layer * rows * p.d_model;
        const float* W_conv = p.W_conv + layer * p.d_xbc * 4;
        const float* conv_bias = p.conv_bias + layer * p.d_xbc;
        const float* a = p.a + layer * p.heads;
        const float* dt_bias = p.dt_bias + layer * p.heads;
        const float* d = p.d + layer * p.heads;
        const float* rms_weight = p.rms_weight + layer * p.d_inner;
        const float* W_out = p.W_out + layer * p.d_model * p.d_inner;

        if (block == 0)
            rmsnorm_block(p.u, input_norm, partials, &scale, p.normed, p.d_model);
        cooperative_groups::this_grid().sync();

        if (thread < rows)
            p.projected[thread] = dot_row(p.normed, W_in, thread, p.d_model);
        cooperative_groups::this_grid().sync();

        if (thread < p.d_xbc)
            conv_single_channel(xbc, hist, W_conv, conv_bias, p.conv_out, thread);
        cooperative_groups::this_grid().sync();

        if (thread < p.d_inner)
            update_single_state_channel(x, dt_raw, b, c, H, a, dt_bias, d, p.y, thread,
                                        p.heads, p.d_inner, p.d_state);
        cooperative_groups::this_grid().sync();

        if (block == 0) {
            compute_gate(p.y, z, g, p.d_inner);
            rmsnorm_block(g, rms_weight, partials, &scale, p.gated, p.d_inner);
        }
        cooperative_groups::this_grid().sync();

        if (thread < p.d_model)
            p.u[thread] = p.u[thread] + dot_row(p.gated, W_out, thread, p.d_inner);
        cooperative_groups::this_grid().sync();
    }

    if (block == 0)
        rmsnorm_block(p.u, p.final_norm, partials, &scale, p.out, p.d_model);
}

void Mamba::forward(torch::Tensor u, torch::Tensor hist, torch::Tensor H,
                    torch::Tensor out) {
    running.copy_(u);

    Model p;
    p.u = running.data_ptr<float>();
    p.hist = hist.data_ptr<float>();
    p.H = H.data_ptr<float>();
    p.input_norm = input_norm.data_ptr<float>();
    p.W_in = W_in.data_ptr<float>();
    p.W_conv = W_conv.data_ptr<float>();
    p.conv_bias = conv_biases.data_ptr<float>();
    p.a = a.data_ptr<float>();
    p.dt_bias = dt_bias.data_ptr<float>();
    p.d = d.data_ptr<float>();
    p.rms_weight = rms_weight.data_ptr<float>();
    p.W_out = W_out.data_ptr<float>();
    p.final_norm = final_norm_weight.data_ptr<float>();
    p.normed = normed.data_ptr<float>();
    p.projected = projected.data_ptr<float>();
    p.conv_out = conv_out.data_ptr<float>();
    p.y = y.data_ptr<float>();
    p.gated = gated.data_ptr<float>();
    p.out = out.data_ptr<float>();
    p.layers = layers;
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
