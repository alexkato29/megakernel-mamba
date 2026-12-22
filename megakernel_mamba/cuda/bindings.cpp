#include "api.h"
#include "mamba.h"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.doc() =
        "Mamba-2 kernels. Tensors must be contiguous float32 on the GPU unless noted.";
    m.def(
        "normed_gemv_in", &normed_gemv_in,
        "out = (W_folded @ u) / sqrt(mean(u^2) + 1e-5), columns a multiple of 4 (CUDA)",
        py::arg("u"), py::arg("W_folded"), py::arg("out"));
    m.def("normed_gemv_out", &normed_gemv_out,
          "out += (W_folded @ g) / sqrt(mean(g^2) + 1e-5), columns a multiple of 4 "
          "(CUDA)",
          py::arg("g"), py::arg("W_folded"), py::arg("out"));
    m.def("rmsnorm", &rmsnorm, "out = v / sqrt(mean(v^2) + 1e-5) * w (CUDA)",
          py::arg("v"), py::arg("w"), py::arg("out"));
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
        .def(
            "start", &Mamba::start,
            "Launches the kernel. It updates hist in place, and holds H until it exits "
            "and writes it back (CUDA)",
            py::arg("hist"), py::arg("H"))
        .def("stop", &Mamba::stop,
             "Stops the kernel and waits for it to exit. Raises if the kernel failed")
        .def("forward", &Mamba::forward,
             "out = final_norm(all blocks(u)) on the running kernel. u and out may be "
             "on either device",
             py::arg("u"), py::arg("out"));
}
