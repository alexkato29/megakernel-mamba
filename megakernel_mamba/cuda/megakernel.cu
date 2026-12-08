#include "mamba.h"
#include "ops.h"

constexpr int THREADS = THREADS_PER_NORM;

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
    int* counter;
    int layers, d_model, d_inner, d_state, d_xbc, heads;
};

__global__ void __launch_bounds__(THREADS, 1) mamba_kernel(const Model p) {
    const int block = blockIdx.x;
    const int thread = block * blockDim.x + threadIdx.x;
    const int rows = p.d_inner + p.d_xbc + p.heads;
    int sync = 0;

    __shared__ float partials[THREADS / 32];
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

        if (block == 0) {
            rmsnorm_block(sum_squares(p.u, p.d_model), p.u, input_norm, partials,
                          &scale, p.normed, p.d_model);
        }
        grid_sync(p.counter, ++sync * gridDim.x);

        {
            const int row = thread / THREADS_PER_GEMV_IN_ROW;
            const int offset = thread % THREADS_PER_GEMV_IN_ROW;
            const bool valid = row < rows;

            const float partial = valid ? dot_row(p.normed, W_in, row, p.d_model,
                                                  offset, THREADS_PER_GEMV_IN_ROW)
                                        : 0.0f;
            const float sum = reduce(partial, THREADS_PER_GEMV_IN_ROW);
            if (valid && offset == 0) p.projected[row] = sum;
        }
        grid_sync(p.counter, ++sync * gridDim.x);

        if (thread < p.d_xbc) {
            conv_single_channel(xbc, hist, W_conv, conv_bias, p.conv_out, thread);
        }
        grid_sync(p.counter, ++sync * gridDim.x);

        {
            const int channel = thread / THREADS_PER_STATE_CHANNEL;
            const int offset = thread % THREADS_PER_STATE_CHANNEL;
            const int head = channel / (p.d_inner / p.heads);
            const bool valid = channel < p.d_inner;

            const float partial = valid
                                      ? update_states(x, dt_raw, b, c, H, a, dt_bias,
                                                      channel, head, p.d_state, offset)
                                      : 0.0f;
            const float sum = reduce(partial, THREADS_PER_STATE_CHANNEL);
            if (valid && offset == 0) p.y[channel] = sum + d[head] * x[channel];
        }
        grid_sync(p.counter, ++sync * gridDim.x);

        if (block == 0) {
            rmsnorm_block(compute_gate(p.y, z, g, p.d_inner), g, rms_weight, partials,
                          &scale, p.gated, p.d_inner);
        }
        grid_sync(p.counter, ++sync * gridDim.x);

        {
            const int row = thread / THREADS_PER_GEMV_OUT_ROW;
            const int offset = thread % THREADS_PER_GEMV_OUT_ROW;
            const bool valid = row < p.d_model;

            const float partial = valid ? dot_row(p.gated, W_out, row, p.d_inner,
                                                  offset, THREADS_PER_GEMV_OUT_ROW)
                                        : 0.0f;
            warp_sums(partial, partials);
            if (valid && offset == 0) {
                float sum = 0.0f;
                for (int i = 0; i < THREADS_PER_GEMV_OUT_ROW / 32; i++) {
                    sum += partials[threadIdx.x / 32 + i];
                }
                p.u[row] += sum;
            }
        }
        grid_sync(p.counter, ++sync * gridDim.x);
    }

    if (block == 0) {
        rmsnorm_block(sum_squares(p.u, p.d_model), p.u, p.final_norm, partials, &scale,
                      p.out, p.d_model);
    }
}

void Mamba::forward(torch::Tensor u, torch::Tensor hist, torch::Tensor H,
                    torch::Tensor out) {
    running.copy_(u);
    counter.zero_();

    Model p{
        .u = running.data_ptr<float>(),
        .hist = hist.data_ptr<float>(),
        .H = H.data_ptr<float>(),
        .input_norm = input_norm.data_ptr<float>(),
        .W_in = W_in.data_ptr<float>(),
        .W_conv = W_conv.data_ptr<float>(),
        .conv_bias = conv_biases.data_ptr<float>(),
        .a = a.data_ptr<float>(),
        .dt_bias = dt_bias.data_ptr<float>(),
        .d = d.data_ptr<float>(),
        .rms_weight = rms_weight.data_ptr<float>(),
        .W_out = W_out.data_ptr<float>(),
        .final_norm = final_norm_weight.data_ptr<float>(),
        .normed = normed.data_ptr<float>(),
        .projected = projected.data_ptr<float>(),
        .conv_out = conv_out.data_ptr<float>(),
        .y = y.data_ptr<float>(),
        .gated = gated.data_ptr<float>(),
        .out = out.data_ptr<float>(),
        .counter = counter.data_ptr<int>(),
        .layers = layers,
        .d_model = static_cast<int>(u.size(0)),
        .d_inner = d_inner,
        .d_state = d_state,
        .d_xbc = d_xbc,
        .heads = heads,
    };

    TORCH_CHECK(p.d_model % 4 == 0 && d_inner % 4 == 0,
                "forward needs d_model and d_inner to be multiples of 4");
    const int rows = d_inner + d_xbc + heads;
    const int threads =
        std::max(rows * THREADS_PER_GEMV_IN_ROW, p.d_model * THREADS_PER_GEMV_OUT_ROW);
    const int blocks = (threads + THREADS - 1) / THREADS;
    void* args[] = {&p};
    const cudaError_t status = cudaLaunchCooperativeKernel(
        (void*)mamba_kernel, blocks, THREADS, args, d_inner * sizeof(float), 0);
    TORCH_CHECK(status == cudaSuccess, cudaGetErrorString(status));
}
