from functools import cache
from pathlib import Path
from typing import Any

import torch
from torch.utils.cpp_extension import load

from megakernel_mamba.reference import Mamba


@cache
def extension() -> Any:
    cwd = Path(__file__).parent
    return load(
        name="megakernel_mamba_cuda",
        sources=[str(p) for p in sorted((*cwd.glob("*.cu"), *cwd.glob("*.cpp")))],
        extra_cuda_cflags=["-O3", "-arch=sm_100"],
        extra_cflags=["-O3"],
    )


def mamba(reference: Mamba) -> Any:
    """Builds the CUDA model from a reference model's weights.

    Args:
        reference: The reference model, on the GPU.

    Returns:
        The extension's Mamba, holding float32 copies of the weights stacked
        with the layer first.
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
