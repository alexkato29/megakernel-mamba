#pragma once
#include <torch/extension.h>

void normed_gemv_in(torch::Tensor u, torch::Tensor W_folded, torch::Tensor out);
void gemv_out(torch::Tensor v, torch::Tensor W, torch::Tensor out);
void rmsnorm(torch::Tensor v, torch::Tensor w, torch::Tensor out);
void gated_rmsnorm(torch::Tensor y, torch::Tensor z, torch::Tensor w,
                   torch::Tensor out);
void conv_step(torch::Tensor x, torch::Tensor hist, torch::Tensor W, torch::Tensor bias,
               torch::Tensor out);
void state_update(torch::Tensor x, torch::Tensor dt_raw, torch::Tensor b,
                  torch::Tensor c, torch::Tensor H, torch::Tensor a,
                  torch::Tensor dt_bias, torch::Tensor d, torch::Tensor out);
