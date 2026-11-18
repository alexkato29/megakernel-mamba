import math
from types import SimpleNamespace
from typing import cast

import pytest
import torch

from megakernel_mamba.cuda import extension
from megakernel_mamba.reference import MambaBlock

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


def random(*shape: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(sum(shape))
    return torch.randn(*shape, generator=generator).cuda()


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


def test_conv_step_hand_table() -> None:
    x = torch.tensor([4.0, 2.0, -2.0]).cuda()
    hist = torch.tensor([[1.0, 2.0, 3.0], [0.0, 0.0, 0.0], [0.0, 0.0, 0.0]]).cuda()
    W = torch.tensor(
        [[1.0, 10.0, 100.0, 1000.0], [0.0, 0.0, 0.0, 1.0], [0.0, 0.0, 0.0, 1.0]]
    ).cuda()
    bias = torch.tensor([0.5, 0.0, 0.0]).cuda()
    out = run(x, hist, W, bias)
    expected = [4321.5, 2 / (1 + math.exp(-2)), -2 / (1 + math.exp(2))]
    assert out.tolist() == pytest.approx(expected, rel=1e-6)
    assert hist.tolist() == [[2.0, 3.0, 4.0], [0.0, 0.0, 2.0], [0.0, 0.0, -2.0]]


@pytest.mark.parametrize("channels", [1792, 300])
def test_conv_step_matches_reference_over_tokens(channels: int) -> None:
    W, bias = random(channels, 4), random(channels)
    hist = torch.zeros(channels, 3).cuda()
    for token in range(5):
        x = random(channels + token)[:channels]
        expected_out, expected_hist = reference(x, hist, W, bias)
        out = run(x, hist, W, bias)
        torch.testing.assert_close(out, expected_out, rtol=1e-5, atol=1e-6)
        assert torch.equal(hist, expected_hist)


def test_conv_step_silu_at_large_inputs() -> None:
    x = torch.tensor([-100.0, 0.0, 100.0]).cuda()
    hist = torch.zeros(3, 3).cuda()
    W = torch.tensor([[0.0, 0.0, 0.0, 1.0]] * 3).cuda()
    out = run(x, hist, W, torch.zeros(3).cuda())
    assert out.tolist() == pytest.approx([0.0, 0.0, 100.0], abs=1e-30)


def test_conv_step_writes_only_its_channels() -> None:
    channels = 300
    out = torch.full((channels + 512,), -7.0).cuda()
    hist = torch.full((channels + 512, 3), -7.0).cuda()
    extension().conv_step(
        random(channels),
        hist[:channels],
        random(channels, 4),
        random(channels + 1)[:channels],
        out[:channels],
    )
    assert (out[channels:] == -7.0).all()
    assert (hist[channels:] == -7.0).all()


def test_conv_step_leaves_inputs_unchanged() -> None:
    x, W, bias = random(300), random(300, 4), random(301)[:300]
    x_before, W_before, bias_before = x.clone(), W.clone(), bias.clone()
    run(x, random(300, 3), W, bias)
    assert torch.equal(x, x_before)
    assert torch.equal(W, W_before)
    assert torch.equal(bias, bias_before)
