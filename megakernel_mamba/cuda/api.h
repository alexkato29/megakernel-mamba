#pragma once
#include <torch/extension.h>

void gemv(torch::Tensor W, torch::Tensor v, torch::Tensor out);
void rmsnorm(torch::Tensor v, torch::Tensor w, torch::Tensor out);
void gated_rmsnorm(torch::Tensor y, torch::Tensor z, torch::Tensor w,
                   torch::Tensor out);
void conv_step(torch::Tensor x, torch::Tensor hist, torch::Tensor W, torch::Tensor bias,
               torch::Tensor out);
