from collections.abc import Iterator
from contextlib import contextmanager
from functools import cache
from pathlib import Path
from typing import Protocol, cast

import torch
from torch.utils.cpp_extension import load

from megakernel_mamba.reference import Mamba


class CudaMamba(Protocol):
    """The Mamba class in bindings.cpp described by hand for the type checker."""

    def start(self, hist: torch.Tensor, H: torch.Tensor) -> None:
        """Launches the kernel, which then stays on the GPU until stop.

        While it runs, the only safe GPU work in this process is forward. A
        PyTorch GPU operation used for the first time blocks until the kernel
        exits. The kernel also exits after about 5 seconds without a token.

        Args:
            hist: The conv inputs from the previous 3 tokens, oldest first, shape
                (layers, d_inner + 2 * d_state, 3). Updated in place by forward.
            H: The SSM state, shape (layers, d_inner, d_state). Copied into the
                kernel here. Stale while the kernel runs, and written back when
                it exits.

        Raises:
            RuntimeError: If the kernel is already running, or H does not fit in
                a block's shared memory.
        """
        ...

    def stop(self) -> None:
        """Stops the kernel and waits for it to exit. Does nothing if it is not up.

        The kernel writes its state back to H as it exits, so hist and H are
        current once this returns. Destroying the model stops the kernel too.

        Raises:
            RuntimeError: If the kernel failed. H then still holds what it held
                at start.
        """
        ...

    def forward(self, u: torch.Tensor, out: torch.Tensor) -> None:
        """Runs one token through the running kernel.

        Args:
            u: The input vector, shape (d_model,), on either device. Left unchanged.
            out: Receives the output vector, shape (d_model,), on either device.

        Raises:
            RuntimeError: If the kernel was not started, has exited after idling,
                or does not answer.
        """
        ...


class Extension(Protocol):
    """The module built from bindings.cpp described by hand for the type checker."""

    def normed_gemv_in(
        self, u: torch.Tensor, W_folded: torch.Tensor, out: torch.Tensor
    ) -> None: ...

    def normed_gemv_out(
        self, g: torch.Tensor, W_folded: torch.Tensor, out: torch.Tensor
    ) -> None: ...

    def rmsnorm(self, v: torch.Tensor, w: torch.Tensor, out: torch.Tensor) -> None: ...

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


@contextmanager
def running(
    model: CudaMamba, hist: torch.Tensor, H: torch.Tensor
) -> Iterator[CudaMamba]:
    """Keeps the model's kernel up for the body of a with block.

    Only call forward inside the block. Run the reference and compare tensors
    after it, when the kernel has exited and hist and H are current.

    Args:
        model: The CUDA model, with no kernel running.
        hist: The conv inputs from the previous 3 tokens, oldest first, shape
            (layers, d_inner + 2 * d_state, 3). Updated in place by forward.
        H: The SSM state, shape (layers, d_inner, d_state). Stale inside the
            block, and written back when it ends.

    Yields:
        The same model, with its kernel running.
    """
    model.start(hist, H)
    try:
        yield model
    finally:
        model.stop()
