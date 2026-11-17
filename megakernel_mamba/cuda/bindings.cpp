#include "api.h"

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("gemv", &gemv, "out = W @ v (CUDA)", py::arg("W"), py::arg("v"),
          py::arg("out"));
}
