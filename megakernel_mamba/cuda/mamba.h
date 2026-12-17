#pragma once
#include <cuda_runtime.h>
#include <torch/extension.h>

enum Flag : int { WAIT, WORK, EXIT };

struct Mamba {
    torch::Tensor W_in, W_conv, conv_biases, a, dt_bias, d, W_out, final_norm_weight;
    torch::Tensor inbox, outbox, running, projected, conv_out, g, counter;
    torch::Tensor flag, decision, hist, H;
    cudaStream_t stream = nullptr;
    int layers, d_inner, d_state, d_xbc, heads;

    Mamba(torch::Tensor input_norm, torch::Tensor W_in, torch::Tensor W_conv,
          torch::Tensor conv_biases, torch::Tensor a, torch::Tensor dt_bias,
          torch::Tensor d, torch::Tensor rms_weight, torch::Tensor W_out,
          torch::Tensor final_norm_weight);
    ~Mamba();
    void launch(torch::Tensor hist, torch::Tensor H);
    void forward(torch::Tensor u, torch::Tensor hist, torch::Tensor H,
                 torch::Tensor out);
};
