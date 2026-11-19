#pragma once
#include <cmath>

__device__ inline float silu(const float x) { return x / (1.0f + expf(-x)); }

__device__ inline float softplus(const float x) {
    if (x > 20) return x;
    return log1pf(expf(x));
}
