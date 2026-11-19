#pragma once
#include <torch/extension.h>

struct Mamba {
    torch::Tensor input_norm, W_in, W_conv, conv_biases, a, dt_bias, d, rms_weight,
        W_out, final_norm_weight;
    torch::Tensor running, normed, projected, conv_out, y, gated, block_out;
    int layers, d_model, d_inner, d_state, d_xbc, heads;

    Mamba(torch::Tensor input_norm, torch::Tensor W_in, torch::Tensor W_conv,
          torch::Tensor conv_biases, torch::Tensor a, torch::Tensor dt_bias,
          torch::Tensor d, torch::Tensor rms_weight, torch::Tensor W_out,
          torch::Tensor final_norm_weight);
    void block_step(int layer, torch::Tensor u, torch::Tensor hist, torch::Tensor H);
    void forward(torch::Tensor u, torch::Tensor hist, torch::Tensor H,
                 torch::Tensor out);
};
