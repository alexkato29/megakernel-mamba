#include "mamba.h"
#include <chrono>

constexpr std::chrono::seconds HOST_CAP(20);

Mamba::Mamba(torch::Tensor input_norm, torch::Tensor W_in, torch::Tensor W_conv,
             torch::Tensor conv_biases, torch::Tensor a, torch::Tensor dt_bias,
             torch::Tensor d, torch::Tensor rms_weight, torch::Tensor W_out,
             torch::Tensor final_norm_weight)
    : W_in(W_in * input_norm.unsqueeze(1)), W_conv(W_conv), conv_biases(conv_biases),
      a(a), dt_bias(dt_bias), d(d), W_out(W_out * rms_weight.unsqueeze(1)),
      final_norm_weight(final_norm_weight) {
    layers = W_in.size(0);
    const int d_model = W_in.size(2);
    d_inner = W_out.size(2);
    d_xbc = W_conv.size(1);
    d_state = (d_xbc - d_inner) / 2;
    heads = a.size(1);

    const auto vector = [&](int size) { return torch::empty({size}, W_in.options()); };
    const auto mailbox = torch::dtype(torch::kFloat32).pinned_memory(true);
    inbox = torch::empty({d_model}, mailbox);
    outbox = torch::empty({d_model}, mailbox);
    running = vector(d_model);
    projected = vector(d_inner + d_xbc + 2 * heads);
    conv_out = vector(d_xbc);
    g = vector(d_inner);
    counter = torch::zeros({1}, torch::dtype(torch::kInt64).device(W_in.device()));
    decision = torch::zeros({1}, torch::dtype(torch::kInt32).device(W_in.device()));
    flag = torch::zeros({1}, torch::dtype(torch::kInt32).pinned_memory(true));
}

Mamba::~Mamba() { halt(); }

cudaError_t Mamba::halt() {
    if (!stream) return cudaSuccess;
    __atomic_store_n(flag.data_ptr<int>(), EXIT, __ATOMIC_RELEASE);
    const cudaError_t status = cudaStreamSynchronize(stream);
    cudaStreamDestroy(stream);
    stream = nullptr;
    return status;
}

void Mamba::stop() {
    const cudaError_t status = halt();
    TORCH_CHECK(status == cudaSuccess, "the kernel failed and H was not written back: ",
                cudaGetErrorString(status));
}

void Mamba::forward(torch::Tensor u, torch::Tensor out) {
    TORCH_CHECK(stream, "forward needs a running kernel, call start first");
    int* bell = flag.data_ptr<int>();
    TORCH_CHECK(*bell != EXIT, "the kernel has exited, call stop and then start");
    TORCH_CHECK(*bell == WAIT, "the kernel never answered an earlier token");
    inbox.copy_(u);
    __atomic_store_n(bell, WORK, __ATOMIC_RELEASE);
    const auto deadline = std::chrono::steady_clock::now() + HOST_CAP;
    while (__atomic_load_n(bell, __ATOMIC_ACQUIRE) != WAIT)
        TORCH_CHECK(std::chrono::steady_clock::now() < deadline,
                    "the kernel did not answer");
    out.copy_(outbox);
}
