#include "api.h"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("gemv", &gemv, "out = W @ v (CUDA)", py::arg("W"), py::arg("v"),
          py::arg("out"));
    m.def("rmsnorm", &rmsnorm, "out = v / sqrt(mean(v^2) + 1e-5) * w (CUDA)",
          py::arg("v"), py::arg("w"), py::arg("out"));
    m.def("gated_rmsnorm", &gated_rmsnorm,
          "g = y * silu(z), out = g / sqrt(mean(g^2) + 1e-5) * w (CUDA)", py::arg("y"),
          py::arg("z"), py::arg("w"), py::arg("out"));
    m.def("conv_step", &conv_step,
          "out = silu(sum([hist, x] * W) + bias), hist shifted in place (CUDA)",
          py::arg("x"), py::arg("hist"), py::arg("W"), py::arg("bias"), py::arg("out"));
}
