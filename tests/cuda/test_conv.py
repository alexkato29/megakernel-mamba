import math
from types import SimpleNamespace
from typing import cast

import pytest
import torch

from megakernel_mamba.cuda import extension
from megakernel_mamba.reference import MambaBlock

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

RTOL = 1e-5
ATOL = 1e-6
HAND_RTOL = 1e-6
UNDERFLOW = 1e-30

SIZES = [1, 255, 256, 257, 1792, 100_000]


def reference(
    x: torch.Tensor, hist: torch.Tensor, W: torch.Tensor, bias: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    block = cast(MambaBlock, SimpleNamespace(W_conv=W, conv_biases=bias))
    out, new_hist = MambaBlock._conv_step(block, x[None], hist[None])
    return out[0], new_hist[0]


def run(
    x: torch.Tensor, hist: torch.Tensor, W: torch.Tensor, bias: torch.Tensor
) -> torch.Tensor:
    out = torch.empty_like(x)
    extension().conv_step(x, hist, W, bias, out)
    return out


def test_conv_step_matches_hand_computed_values() -> None:
    x = torch.tensor([4.0, 2.0, -2.0]).cuda()
    hist = torch.tensor([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]).cuda()
    W = torch.tensor(
        [[1.0, 10.0, 100.0, 1000.0], [0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]]
    ).cuda()
    bias = torch.tensor([0.5, 0.0, 0.0]).cuda()
    expected_out = torch.tensor(
        [4321.5, 2 / (1 + math.exp(-2)), -2 / (1 + math.exp(2))]
    )
    expected_hist = torch.tensor([[2.0, 3.0, 4.0], [0.0, 0.0, 2.0], [0.0, 0.0, -2.0]])

    out = run(x, hist, W, bias)

    torch.testing.assert_close(out.cpu(), expected_out, rtol=HAND_RTOL, atol=0)
    assert torch.equal(hist.cpu(), expected_hist)


@pytest.mark.parametrize("channels", SIZES)
def test_conv_step_matches_reference_over_tokens(
    channels: int, rng: torch.Generator
) -> None:
    W = torch.randn(channels, 4, generator=rng).cuda()
    bias = torch.randn(channels, generator=rng).cuda()
    hist = torch.zeros(channels, 3).cuda()

    for _ in range(5):
        x = torch.randn(channels, generator=rng).cuda()
        expected_out, expected_hist = reference(x, hist, W, bias)

        out = run(x, hist, W, bias)

        torch.testing.assert_close(out, expected_out, rtol=RTOL, atol=ATOL)
        assert torch.equal(hist, expected_hist)


def test_conv_step_silu_survives_exp_overflow() -> None:
    x = torch.tensor([-100.0, 0.0, 100.0]).cuda()
    hist = torch.zeros(3, 3).cuda()
    W = torch.tensor([[0.0, 0.0, 0.0, 1.0]] * 3).cuda()
    bias = torch.zeros(3).cuda()
    expected = torch.tensor([0.0, 0.0, 100.0])

    out = run(x, hist, W, bias)

    torch.testing.assert_close(out.cpu(), expected, rtol=0, atol=UNDERFLOW)


@pytest.mark.parametrize("channels", SIZES)
def test_conv_step_writes_only_its_channels(
    channels: int, rng: torch.Generator
) -> None:
    x = torch.randn(channels, generator=rng).cuda()
    W = torch.randn(channels, 4, generator=rng).cuda()
    bias = torch.randn(channels, generator=rng).cuda()
    out = torch.full((channels + 512,), -7.0).cuda()
    hist = torch.full((channels + 512, 3), -7.0).cuda()

    extension().conv_step(x, hist[:channels], W, bias, out[:channels])

    assert (out[channels:] == -7.0).all()
    assert (hist[channels:] == -7.0).all()


def test_conv_step_leaves_inputs_unchanged(rng: torch.Generator) -> None:
    x = torch.randn(1792, generator=rng).cuda()
    hist = torch.randn(1792, 3, generator=rng).cuda()
    W = torch.randn(1792, 4, generator=rng).cuda()
    bias = torch.randn(1792, generator=rng).cuda()
    x_before, W_before, bias_before = x.clone(), W.clone(), bias.clone()

    run(x, hist, W, bias)

    assert torch.equal(x, x_before)
    assert torch.equal(W, W_before)
    assert torch.equal(bias, bias_before)
