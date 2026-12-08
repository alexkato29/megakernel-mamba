#include "api.h"
#include "mamba.h"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() = "Mamba-2 kernels. All tensors must be contiguous float32 on the GPU.";
    m.def("gemv_in", &gemv_in, "out = W @ v, columns a multiple of 4 (CUDA)",
          py::arg("v"), py::arg("W"), py::arg("out"));
    m.def("gemv_out", &gemv_out, "out += W @ v, columns a multiple of 4 (CUDA)",
          py::arg("v"), py::arg("W"), py::arg("out"));
    m.def("rmsnorm", &rmsnorm, "out = v / sqrt(mean(v^2) + 1e-5) * w (CUDA)",
          py::arg("v"), py::arg("w"), py::arg("out"));
    m.def("gated_rmsnorm", &gated_rmsnorm,
          "g = y * silu(z), out = g / sqrt(mean(g^2) + 1e-5) * w (CUDA)", py::arg("y"),
          py::arg("z"), py::arg("w"), py::arg("out"));
    m.def("conv_step", &conv_step,
          "out = silu(sum([hist, x] * W) + bias), hist shifted in place (CUDA)",
          py::arg("x"), py::arg("hist"), py::arg("W"), py::arg("bias"), py::arg("out"));
    m.def("state_update", &state_update,
          "dt = softplus(dt_raw + dt_bias), H = exp(dt * a) * H + dt * x * b in place, "
          "out = H @ c + d * x (CUDA)",
          py::arg("x"), py::arg("dt_raw"), py::arg("b"), py::arg("c"), py::arg("H"),
          py::arg("a"), py::arg("dt_bias"), py::arg("d"), py::arg("out"));
    py::class_<Mamba>(m, "Mamba")
        .def(py::init<torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
                      torch::Tensor, torch::Tensor, torch::Tensor, torch::Tensor,
                      torch::Tensor, torch::Tensor>(),
             py::arg("input_norm"), py::arg("W_in"), py::arg("W_conv"),
             py::arg("conv_biases"), py::arg("a"), py::arg("dt_bias"), py::arg("d"),
             py::arg("rms_weight"), py::arg("W_out"), py::arg("final_norm_weight"))
        .def("block_step", &Mamba::block_step,
             "u += block(u), hist and H updated in place (CUDA)", py::arg("layer"),
             py::arg("u"), py::arg("hist"), py::arg("H"))
        .def("forward", &Mamba::forward,
             "out = final_norm(all blocks(u)), hist and H updated in place (CUDA)",
             py::arg("u"), py::arg("hist"), py::arg("H"), py::arg("out"));
}
