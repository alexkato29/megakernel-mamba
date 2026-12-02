#include "mamba.h"
#include "api.h"

Mamba::Mamba(torch::Tensor input_norm, torch::Tensor W_in, torch::Tensor W_conv,
             torch::Tensor conv_biases, torch::Tensor a, torch::Tensor dt_bias,
             torch::Tensor d, torch::Tensor rms_weight, torch::Tensor W_out,
             torch::Tensor final_norm_weight)
    : input_norm(input_norm), W_in(W_in), W_conv(W_conv), conv_biases(conv_biases),
      a(a), dt_bias(dt_bias), d(d), rms_weight(rms_weight), W_out(W_out),
      final_norm_weight(final_norm_weight) {
    layers = W_in.size(0);
    const int d_model = W_in.size(2);
    d_inner = W_out.size(2);
    d_xbc = W_conv.size(1);
    d_state = (d_xbc - d_inner) / 2;
    heads = a.size(1);

    const auto vector = [&](int size) { return torch::empty({size}, W_in.options()); };
    running = vector(d_model);
    normed = vector(d_model);
    projected = vector(d_inner + d_xbc + heads);
    conv_out = vector(d_xbc);
    y = vector(d_inner);
    gated = vector(d_inner);
    block_out = vector(d_model);
}

void Mamba::block_step(int layer, torch::Tensor u, torch::Tensor hist,
                       torch::Tensor H) {
    rmsnorm(u, input_norm[layer], normed);
    gemv(normed, W_in[layer], projected);
    torch::Tensor z = projected.narrow(0, 0, d_inner);
    torch::Tensor xbc = projected.narrow(0, d_inner, d_xbc);
    torch::Tensor dt_raw = projected.narrow(0, d_inner + d_xbc, heads);
    conv_step(xbc, hist, W_conv[layer], conv_biases[layer], conv_out);
    torch::Tensor x = conv_out.narrow(0, 0, d_inner);
    torch::Tensor b = conv_out.narrow(0, d_inner, d_state);
    torch::Tensor c = conv_out.narrow(0, d_inner + d_state, d_state);
    state_update(x, dt_raw, b, c, H, a[layer], dt_bias[layer], d[layer], y);
    gated_rmsnorm(y, z, rms_weight[layer], gated);
    gemv(gated, W_out[layer], block_out);
    add(u, block_out, u);
}

void Mamba::forward(torch::Tensor u, torch::Tensor hist, torch::Tensor H,
                    torch::Tensor out) {
    running.copy_(u);
    for (int layer = 0; layer < layers; layer++) {
        block_step(layer, running, hist[layer], H[layer]);
    }
    rmsnorm(running, final_norm_weight, out);
}
