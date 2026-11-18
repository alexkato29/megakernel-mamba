#pragma once
#include <torch/extension.h>

void gemv(torch::Tensor W, torch::Tensor v, torch::Tensor out);
void rmsnorm(torch::Tensor v, torch::Tensor w, torch::Tensor out);
