#include "mamba.h"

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
}
