from functools import cache
from pathlib import Path
from typing import Protocol, cast

import torch
from torch.utils.cpp_extension import load

from megakernel_mamba.reference import Mamba


class CudaMamba(Protocol):
    """The Mamba class in bindings.cpp described by hand for the type checker."""

    def block_step(
        self, layer: int, u: torch.Tensor, hist: torch.Tensor, H: torch.Tensor
    ) -> None: ...

    def forward(
        self, u: torch.Tensor, hist: torch.Tensor, H: torch.Tensor, out: torch.Tensor
    ) -> None: ...


class Extension(Protocol):
    """The module built from bindings.cpp described by hand for the type checker."""

    def gemv_in(self, v: torch.Tensor, W: torch.Tensor, out: torch.Tensor) -> None: ...

    def gemv_out(self, v: torch.Tensor, W: torch.Tensor, out: torch.Tensor) -> None: ...

    def rmsnorm(self, v: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> None: ...

    def gated_rmsnorm(
        self, y: torch.Tensor, z: torch.Tensor, w: torch.Tensor, out: torch.Tensor
    ) -> None: ...

    def conv_step(
        self,
        x: torch.Tensor,
        hist: torch.Tensor,
        W: torch.Tensor,
        bias: torch.Tensor,
        out: torch.Tensor,
    ) -> None: ...

    def state_update(
        self,
        x: torch.Tensor,
        dt_raw: torch.Tensor,
        b: torch.Tensor,
        c: torch.Tensor,
        H: torch.Tensor,
        a: torch.Tensor,
        dt_bias: torch.Tensor,
        d: torch.Tensor,
        out: torch.Tensor,
    ) -> None: ...

    def Mamba(
        self,
        input_norm: torch.Tensor,
        W_in: torch.Tensor,
        W_conv: torch.Tensor,
        conv_biases: torch.Tensor,
        a: torch.Tensor,
        dt_bias: torch.Tensor,
        d: torch.Tensor,
        rms_weight: torch.Tensor,
        W_out: torch.Tensor,
        final_norm_weight: torch.Tensor,
    ) -> CudaMamba: ...


@cache
def extension() -> Extension:
    cwd = Path(__file__).parent
    module = load(
        name="megakernel_mamba_cuda",
        sources=[str(p) for p in sorted((*cwd.glob("*.cu"), *cwd.glob("*.cpp")))],
        extra_cuda_cflags=["-O3", "-arch=sm_100"],
        extra_cflags=["-O3"],
    )
    return cast(Extension, module)


def mamba(reference: Mamba) -> CudaMamba:
    """Builds the CUDA model from a reference model's weights.

    Args:
        reference: The reference model, on the GPU.

    Returns:
        The extension's Mamba. Each block's weights are float32 copies, stacked
        with the layer first. final_norm_weight is not copied when it is already
        contiguous float32, so it is then shared with the reference.
    """

    def stack(name: str) -> torch.Tensor:
        return torch.stack([getattr(b, name) for b in reference.blocks]).float()

    return extension().Mamba(
        input_norm=stack("input_norm"),
        W_in=stack("W_in"),
        W_conv=stack("W_conv"),
        conv_biases=stack("conv_biases"),
        a=stack("a").flatten(1),
        dt_bias=stack("dt_bias"),
        d=stack("d").flatten(1),
        rms_weight=stack("rms_weight"),
        W_out=stack("W_out"),
        final_norm_weight=reference.final_norm_weight.float().contiguous(),
    )
