#pragma once
#include <cmath>

__device__ inline float silu(float x) { return x / (1.0f + expf(-x)); }
