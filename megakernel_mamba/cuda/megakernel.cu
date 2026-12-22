#include "mamba.h"
#include "ops.h"

constexpr int THREADS = THREADS_PER_NORM;
constexpr int POLL_CAP = 1 << 22; // About 5 s at 1.2 us per PCIe read

enum Direction { TO_SHARED, TO_DEVICE };

struct Model {
    const float* inbox;
    float* u;
    float* hist;
    float* H;
    const float* W_in;
    const float* W_conv;
    const float* conv_bias;
    const float* a;
    const float* dt_bias;
    const float* d;
    const float* W_out;
    const float* final_norm;
    float* projected;
    float* conv_out;
    float* g;
    float* out;
    int* flag;
    int* decision;
    unsigned long long* counter;
    int layers, d_model, d_inner, d_state, d_xbc, heads;
};

__device__ inline int poll(const int* flag, int* seen) {
    if (threadIdx.x == 0) {
        int answer = EXIT;
        for (int i = 0; i < POLL_CAP; i++) {
            int value;
            asm volatile("ld.acquire.sys.global.s32 %0, [%1];"
                         : "=r"(value)
                         : "l"(flag)
                         : "memory");
            if (value != WAIT) {
                answer = value;
                break;
            }
        }
        *seen = answer;
    }
    __syncthreads();
    return *seen;
}

__device__ inline void copy_state(const Model& p, float* H_shared,
                                  const Direction direction) {
    const int slot = threadIdx.x / THREADS_PER_STATE_CHANNEL;
    const int channel = blockIdx.x * STATE_CHANNELS_PER_BLOCK + slot;
    const int offset = threadIdx.x % THREADS_PER_STATE_CHANNEL;
    if (slot >= STATE_CHANNELS_PER_BLOCK || channel >= p.d_inner) return;

    for (int layer = 0; layer < p.layers; layer++) {
        float* device = p.H + (layer * p.d_inner + channel) * p.d_state;
        float* shared =
            H_shared + (layer * STATE_CHANNELS_PER_BLOCK + slot) * p.d_state;
        float* to = direction == TO_SHARED ? shared : device;
        const float* from = direction == TO_SHARED ? device : shared;
        for (int i = 4 * offset; i < p.d_state; i += 4 * THREADS_PER_STATE_CHANNEL)
            *reinterpret_cast<float4*>(&to[i]) =
                *reinterpret_cast<const float4*>(&from[i]);
    }
}

__device__ inline void layer_step(const Model& p, const int layer, const int thread,
                                  float* partials, float* squares, float* H_shared,
                                  unsigned long long& sync) {
    const int rows = p.d_inner + p.d_xbc + p.heads;
    float* silu_z = p.projected;
    float* xbc = silu_z + p.d_inner;
    float* dt = xbc + p.d_xbc;
    float* decay = dt + p.heads;
    float* x = p.conv_out;
    float* b = x + p.d_inner;
    float* c = b + p.d_state;

    float* hist = p.hist + layer * p.d_xbc * 3;
    float* H = H_shared + layer * STATE_CHANNELS_PER_BLOCK * p.d_state;
    const float* W_in = p.W_in + layer * rows * p.d_model;
    const float* W_conv = p.W_conv + layer * p.d_xbc * 4;
    const float* conv_bias = p.conv_bias + layer * p.d_xbc;
    const float* a = p.a + layer * p.heads;
    const float* dt_bias = p.dt_bias + layer * p.heads;
    const float* d = p.d + layer * p.heads;
    const float* W_out = p.W_out + layer * p.d_model * p.d_inner;

    {
        const int row = thread / THREADS_PER_GEMV_IN_ROW;
        const int offset = thread % THREADS_PER_GEMV_IN_ROW;
        const float dot_scale =
            dot_row_normed(p.u, W_in, partials, squares, rows, row, p.d_model, offset,
                           THREADS_PER_GEMV_IN_ROW);

        if (row < rows && offset == 0) {
            if (row < p.d_inner) {
                silu_z[row] = silu(dot_scale);
            } else if (row < p.d_inner + p.d_xbc) {
                conv_single_channel(dot_scale, hist, W_conv, conv_bias, p.conv_out,
                                    row - p.d_inner);
                p.projected[row] = dot_scale;
            } else {
                const int head = row - p.d_inner - p.d_xbc;
                const float step = softplus(dot_scale + dt_bias[head]);
                dt[head] = step;
                decay[head] = expf(step * a[head]);
            }
        }
    }
    grid_sync(p.counter, ++sync * gridDim.x);

    {
        // Delayed history update due to an unexplained jump in runtime when
        // performed during the convolution step
        const int channel = gridDim.x * THREADS - 1 - thread;
        if (channel < p.d_xbc) shift_history(xbc, hist, channel);
    }
    {
        const int slot = threadIdx.x / THREADS_PER_STATE_CHANNEL;
        const int channel = blockIdx.x * STATE_CHANNELS_PER_BLOCK + slot;
        const int offset = threadIdx.x % THREADS_PER_STATE_CHANNEL;
        const int head = channel / (p.d_inner / p.heads);
        const bool valid = slot < STATE_CHANNELS_PER_BLOCK && channel < p.d_inner;

        const float partial = valid ? update_states(x[channel], dt[head], decay[head],
                                                    b, c, H, slot, p.d_state, offset)
                                    : 0.0f;
        const float sum = reduce(partial, THREADS_PER_STATE_CHANNEL);
        if (valid && offset == 0)
            p.g[channel] = (sum + d[head] * x[channel]) * silu_z[channel];
    }
    grid_sync(p.counter, ++sync * gridDim.x);

    {
        const int row = thread / THREADS_PER_GEMV_OUT_ROW;
        const int offset = thread % THREADS_PER_GEMV_OUT_ROW;
        const float dot_scale =
            dot_row_normed(p.g, W_out, partials, squares, p.d_model, row, p.d_inner,
                           offset, THREADS_PER_GEMV_OUT_ROW);
        if (row < p.d_model && offset == 0) p.u[row] += dot_scale;
    }
    grid_sync(p.counter, ++sync * gridDim.x);
}

__global__ void __launch_bounds__(THREADS, 1) mamba_kernel(const Model p) {
    const int block = blockIdx.x;
    const int thread = block * blockDim.x + threadIdx.x;
    unsigned long long sync = 0;

    __shared__ float partials[THREADS / 32];
    __shared__ float squares[THREADS / 32];
    __shared__ float scale;
    __shared__ int seen;
    extern __shared__ __align__(sizeof(float4)) float H_shared[];

    copy_state(p, H_shared, TO_SHARED);

    while (true) {
        if (block == 0) {
            int answer = poll(p.flag, &seen);
            if (answer == WORK) {
                for (int i = threadIdx.x; i < p.d_model; i += THREADS) {
                    p.u[i] = p.inbox[i];
                }
            } else if (answer == EXIT) {
                if (threadIdx.x == 0) *p.flag = EXIT;
            }
            *p.decision = answer;
        }
        grid_sync(p.counter, ++sync * gridDim.x);

        if (*p.decision == EXIT) {
            copy_state(p, H_shared, TO_DEVICE);
            return;
        }

        for (int layer = 0; layer < p.layers; layer++)
            layer_step(p, layer, thread, partials, squares, H_shared, sync);

        if (block == 0) {
            rmsnorm_block(sum_squares(p.u, p.d_model), p.u, p.final_norm, partials,
                          &scale, p.out, p.d_model);
            __threadfence_system();
            __syncthreads();

            if (threadIdx.x == 0) *p.flag = WAIT;
            __threadfence_system();
        }
        grid_sync(p.counter, ++sync * gridDim.x);
    }
}

void Mamba::start(torch::Tensor hist, torch::Tensor H) {
    TORCH_CHECK(!stream, "the kernel is already running");
    Model p{
        .inbox = inbox.data_ptr<float>(),
        .u = running.data_ptr<float>(),
        .hist = hist.data_ptr<float>(),
        .H = H.data_ptr<float>(),
        .W_in = W_in.data_ptr<float>(),
        .W_conv = W_conv.data_ptr<float>(),
        .conv_bias = conv_biases.data_ptr<float>(),
        .a = a.data_ptr<float>(),
        .dt_bias = dt_bias.data_ptr<float>(),
        .d = d.data_ptr<float>(),
        .W_out = W_out.data_ptr<float>(),
        .final_norm = final_norm_weight.data_ptr<float>(),
        .projected = projected.data_ptr<float>(),
        .conv_out = conv_out.data_ptr<float>(),
        .g = g.data_ptr<float>(),
        .out = outbox.data_ptr<float>(),
        .flag = flag.data_ptr<int>(),
        .decision = decision.data_ptr<int>(),
        .counter = reinterpret_cast<unsigned long long*>(counter.data_ptr<int64_t>()),
        .layers = layers,
        .d_model = static_cast<int>(inbox.size(0)),
        .d_inner = d_inner,
        .d_state = d_state,
        .d_xbc = d_xbc,
        .heads = heads,
    };

    TORCH_CHECK(p.d_model % 4 == 0 && d_inner % 4 == 0 && d_state % 4 == 0,
                "forward needs d_model, d_inner and d_state to be multiples of 4");
    const int rows = d_inner + d_xbc + heads;
    const int threads =
        std::max(rows * THREADS_PER_GEMV_IN_ROW, p.d_model * THREADS_PER_GEMV_OUT_ROW);
    const int blocks = (threads + THREADS - 1) / THREADS;
    const size_t state_bytes =
        sizeof(float) * layers * STATE_CHANNELS_PER_BLOCK * d_state;
    const auto check_fit = [&](const cudaError_t status) {
        if (status == cudaSuccess) return;
        cudaGetLastError();
        if (stream) cudaStreamDestroy(stream);
        stream = nullptr;
        TORCH_CHECK(
            false, "the kernel cannot launch with ", state_bytes,
            " bytes of shared memory per block for H: ", cudaGetErrorString(status));
    };
    check_fit(cudaFuncSetAttribute(mamba_kernel,
                                   cudaFuncAttributeMaxDynamicSharedMemorySize,
                                   static_cast<int>(state_bytes)));
    void* args[] = {&p};
    counter.zero_();
    *flag.data_ptr<int>() = WAIT;
    cudaError_t status = cudaStreamSynchronize(0);
    TORCH_CHECK(status == cudaSuccess, cudaGetErrorString(status));
    status = cudaStreamCreateWithFlags(&stream, cudaStreamNonBlocking);
    TORCH_CHECK(status == cudaSuccess, cudaGetErrorString(status));
    check_fit(cudaLaunchCooperativeKernel((void*)mamba_kernel, blocks, THREADS, args,
                                          state_bytes, stream));
    this->hist = hist;
    this->H = H;
}
