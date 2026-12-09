#include "api.h"
#include "ops.h"

constexpr int THREADS = 256;

__global__ void normed_gemv_in_kernel(const float* u, const float* W_folded, float* out,
                                      const int rows, const int cols) {
    const int thread = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = thread / THREADS_PER_GEMV_IN_ROW;
    const int offset = thread % THREADS_PER_GEMV_IN_ROW;
    const float dot = dot_row_normed(u, W_folded, rows, row, cols, offset);
    if (row < rows && offset == 0) out[row] = dot;
}

void normed_gemv_in(torch::Tensor u, torch::Tensor W_folded, torch::Tensor out) {
    const int rows = W_folded.size(0);
    const int cols = W_folded.size(1);
    TORCH_CHECK(cols % 4 == 0, "normed_gemv_in needs a multiple of 4 columns, got ",
                cols);
    normed_gemv_in_kernel<<<(rows * THREADS_PER_GEMV_IN_ROW + THREADS - 1) / THREADS,
                            THREADS>>>(u.data_ptr<float>(), W_folded.data_ptr<float>(),
                                       out.data_ptr<float>(), rows, cols);
}

__global__ void gemv_out_kernel(const float* v, const float* W, float* out,
                                const int rows, const int cols) {
    const int thread = blockIdx.x * blockDim.x + threadIdx.x;
    const int row = thread / THREADS_PER_GEMV_OUT_ROW;
    const int offset = thread % THREADS_PER_GEMV_OUT_ROW;
    const bool valid = row < rows;
    __shared__ float slots[THREADS / 32];

    const float partial =
        valid ? dot_row(v, W, row, cols, offset, THREADS_PER_GEMV_OUT_ROW) : 0.0f;
    warp_sums(partial, slots);
    if (valid && offset == 0) {
        float sum = 0.0f;
        for (int i = 0; i < THREADS_PER_GEMV_OUT_ROW / 32; i++) {
            sum += slots[threadIdx.x / 32 + i];
        }
        out[row] += sum;
    }
}

void gemv_out(torch::Tensor v, torch::Tensor W, torch::Tensor out) {
    const int rows = W.size(0);
    const int cols = W.size(1);
    TORCH_CHECK(cols % 4 == 0, "gemv_out needs a multiple of 4 columns, got ", cols);
    gemv_out_kernel<<<(rows * THREADS_PER_GEMV_OUT_ROW + THREADS - 1) / THREADS,
                      THREADS>>>(v.data_ptr<float>(), W.data_ptr<float>(),
                                 out.data_ptr<float>(), rows, cols);
}

__global__ void rmsnorm_kernel(const float* v, const float* w, float* out,
                               const int size) {
    __shared__ float partials[THREADS_PER_NORM / 32];
    __shared__ float scale;
    rmsnorm_block(sum_squares(v, size), v, w, partials, &scale, out, size);
}

__global__ void gated_rmsnorm_kernel(const float* y, const float* z, const float* w,
                                     float* out, const int size) {
    __shared__ float partials[THREADS_PER_NORM / 32];
    __shared__ float scale;
    extern __shared__ float g[];
    rmsnorm_block(compute_gate(y, z, g, size), g, w, partials, &scale, out, size);
}

void rmsnorm(torch::Tensor v, torch::Tensor w, torch::Tensor out) {
    rmsnorm_kernel<<<1, THREADS_PER_NORM>>>(v.data_ptr<float>(), w.data_ptr<float>(),
                                            out.data_ptr<float>(), v.size(0));
}

void gated_rmsnorm(torch::Tensor y, torch::Tensor z, torch::Tensor w,
                   torch::Tensor out) {
    const int size = y.size(0);
    gated_rmsnorm_kernel<<<1, THREADS_PER_NORM, size * sizeof(float)>>>(
        y.data_ptr<float>(), z.data_ptr<float>(), w.data_ptr<float>(),
        out.data_ptr<float>(), size);
}

__global__ void conv_step_kernel(const float* x, float* hist, const float* W,
                                 const float* bias, float* out, const int channels) {
    const int channel = blockIdx.x * blockDim.x + threadIdx.x;
    if (channel < channels) {
        conv_single_channel(x[channel], hist, W, bias, out, channel);
        shift_history(x, hist, channel);
    }
}

void conv_step(torch::Tensor x, torch::Tensor hist, torch::Tensor W, torch::Tensor bias,
               torch::Tensor out) {
    const int channels = out.size(0);
    conv_step_kernel<<<(channels + THREADS - 1) / THREADS, THREADS>>>(
        x.data_ptr<float>(), hist.data_ptr<float>(), W.data_ptr<float>(),
        bias.data_ptr<float>(), out.data_ptr<float>(), channels);
}

__global__ void update_state_kernel(const float* x, const float* dt_raw, const float* b,
                                    const float* c, float* H, const float* a,
                                    const float* dt_bias, const float* d, float* out,
                                    const int nheads, const int nchannels,
                                    const int nstates) {
    const int thread = blockIdx.x * blockDim.x + threadIdx.x;
    const int channel = thread / THREADS_PER_STATE_CHANNEL;
    const int offset = thread % THREADS_PER_STATE_CHANNEL;
    const int head = channel / (nchannels / nheads);
    const bool valid = channel < nchannels;

    const float partial = valid ? update_states(x, dt_raw, b, c, H, a, dt_bias, channel,
                                                head, nstates, offset)
                                : 0.0f;
    const float sum = reduce(partial, THREADS_PER_STATE_CHANNEL);
    if (valid && offset == 0) out[channel] = sum + d[head] * x[channel];
}

void state_update(torch::Tensor x, torch::Tensor dt_raw, torch::Tensor b,
                  torch::Tensor c, torch::Tensor H, torch::Tensor a,
                  torch::Tensor dt_bias, torch::Tensor d, torch::Tensor out) {
    const int nheads = dt_raw.size(0);
    const int nchannels = x.size(0);
    const int nstates = H.size(1);
    update_state_kernel<<<
        (nchannels * THREADS_PER_STATE_CHANNEL + THREADS - 1) / THREADS, THREADS>>>(
        x.data_ptr<float>(), dt_raw.data_ptr<float>(), b.data_ptr<float>(),
        c.data_ptr<float>(), H.data_ptr<float>(), a.data_ptr<float>(),
        dt_bias.data_ptr<float>(), d.data_ptr<float>(), out.data_ptr<float>(), nheads,
        nchannels, nstates);
}
