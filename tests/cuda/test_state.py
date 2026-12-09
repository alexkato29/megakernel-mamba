import math
from types import SimpleNamespace
from typing import cast

import pytest
import torch

from megakernel_mamba.cuda import extension
from megakernel_mamba.reference import MambaBlock

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

RTOL = 1e-4
ATOL = 1e-5
ROUNDING = 1e-5
HAND_RTOL = 1e-6


def reference(
    x: torch.Tensor,
    dt_raw: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    H: torch.Tensor,
    a: torch.Tensor,
    dt_bias: torch.Tensor,
    d: torch.Tensor,
) -> tuple[torch.Tensor, torch.Tensor]:
    heads = a.shape[0]
    block = cast(
        MambaBlock,
        SimpleNamespace(
            nheads=heads, dt_bias=dt_bias, a=a.view(heads, 1, 1), d=d.view(heads, 1)
        ),
    )
    out, new_H = MambaBlock._update_state(
        block, x[None], dt_raw[None], b[None], H[None], c[None]
    )
    return out[0], new_H[0]


def run(
    x: torch.Tensor,
    dt_raw: torch.Tensor,
    b: torch.Tensor,
    c: torch.Tensor,
    H: torch.Tensor,
    a: torch.Tensor,
    dt_bias: torch.Tensor,
    d: torch.Tensor,
) -> torch.Tensor:
    out = torch.empty_like(x)
    extension().state_update(x, dt_raw, b, c, H, a, dt_bias, d, out)
    return out


def test_state_update_matches_hand_computed_values() -> None:
    x = torch.tensor([2.0]).cuda()
    zero = torch.zeros(1).cuda()
    b = torch.tensor([1.0, 3.0, 0.0, 0.0]).cuda()
    c = torch.tensor([10.0, 100.0, 0.0, 0.0]).cuda()
    H = torch.tensor([[4.0, 8.0, 0.0, 0.0]]).cuda()
    a = torch.tensor([-1.0]).cuda()
    d = torch.tensor([0.5]).cuda()
    ln2 = math.log(2)
    expected_H = torch.tensor([[2 + 2 * ln2, 4 + 6 * ln2, 0.0, 0.0]])
    expected_out = 10 * expected_H[0, :1] + 100 * expected_H[0, 1:2] + 1

    out = run(x, zero, b, c, H, a, zero, d)

    torch.testing.assert_close(H.cpu(), expected_H, rtol=HAND_RTOL, atol=0)
    torch.testing.assert_close(out.cpu(), expected_out, rtol=HAND_RTOL, atol=0)


@pytest.mark.parametrize(
    ("heads", "channels", "states"),
    [
        (24, 1536, 128),
        (3, 300, 132),
        (300, 600, 20),
        (1, 1, 4),
        (1, 300, 12),
        (5, 255, 4),
        (4, 256, 4),
        (257, 257, 4),
        (100, 100_000, 4),
    ],
    ids=[
        "real",
        "head-across-blocks",
        "more-heads-than-one-block",
        "one-channel",
        "one-head",
        "255-channels",
        "256-channels",
        "one-channel-per-head",
        "large",
    ],
)
def test_state_update_matches_reference_over_tokens(
    heads: int, channels: int, states: int, rng: torch.Generator
) -> None:
    a = -torch.exp(torch.randn(heads, generator=rng).cuda())
    dt_bias, d = torch.randn(2, heads, generator=rng).cuda()
    H = torch.randn(channels, states, generator=rng).cuda()

    for _ in range(5):
        x = torch.randn(channels, generator=rng).cuda()
        dt_raw = torch.randn(heads, generator=rng).cuda()
        b, c = torch.randn(2, states, generator=rng).cuda()
        expected_out, expected_H = reference(x, dt_raw, b, c, H, a, dt_bias, d)

        out = run(x, dt_raw, b, c, H, a, dt_bias, d)

        torch.testing.assert_close(H, expected_H, rtol=RTOL, atol=ATOL)
        bound = ROUNDING * (expected_H.abs() @ c.abs() + 1)
        assert ((out - expected_out).abs() <= bound).all()


def test_state_update_softplus_does_not_overflow_at_large_inputs() -> None:
    x = torch.tensor([0.0, 1.0]).cuda()
    dt_raw = torch.tensor([100.0, -100.0]).cuda()
    one = torch.tensor([1.0, 0.0, 0.0, 0.0]).cuda()
    H = torch.tensor([[2.0, 0.0, 0.0, 0.0], [2.0, 0.0, 0.0, 0.0]]).cuda()
    a = torch.tensor([-0.01, -1.0]).cuda()
    zeros = torch.zeros(2).cuda()
    expected = torch.tensor([2 * math.exp(-1), 2.0])

    out = run(x, dt_raw, one, one, H, a, zeros, zeros)

    torch.testing.assert_close(out.cpu(), expected, rtol=HAND_RTOL, atol=0)


@pytest.mark.parametrize(
    ("heads", "channels"),
    [(1, 1), (5, 255), (4, 256), (257, 257), (24, 1536), (100, 100_000)],
)
def test_state_update_writes_only_its_channels(
    heads: int, channels: int, rng: torch.Generator
) -> None:
    states = 8
    out = torch.full((channels + 512,), -7.0).cuda()
    H = torch.full((channels + 512, states), -7.0).cuda()

    extension().state_update(
        torch.randn(channels, generator=rng).cuda(),
        torch.randn(heads, generator=rng).cuda(),
        torch.randn(states, generator=rng).cuda(),
        torch.randn(states, generator=rng).cuda(),
        H[:channels],
        -torch.ones(heads, device="cuda"),
        torch.randn(heads, generator=rng).cuda(),
        torch.randn(heads, generator=rng).cuda(),
        out[:channels],
    )

    assert (out[channels:] == -7.0).all()
    assert (H[channels:] == -7.0).all()


def test_state_update_leaves_inputs_unchanged(rng: torch.Generator) -> None:
    heads, channels, states = 3, 300, 12
    x = torch.randn(channels, generator=rng).cuda()
    dt_raw, dt_bias, d = torch.randn(3, heads, generator=rng).cuda()
    b, c = torch.randn(2, states, generator=rng).cuda()
    H = torch.randn(channels, states, generator=rng).cuda()
    a = -torch.exp(torch.randn(heads, generator=rng)).cuda()
    inputs = [x, dt_raw, b, c, a, dt_bias, d]
    before = [t.clone() for t in inputs]

    run(x, dt_raw, b, c, H, a, dt_bias, d)

    for after, original in zip(inputs, before, strict=True):
        assert torch.equal(after, original)


def test_state_update_rejects_states_not_a_multiple_of_4() -> None:
    one = torch.ones(1).cuda()
    states = torch.ones(7).cuda()

    with pytest.raises(RuntimeError, match="multiple of 4"):
        run(one, one, states, states, torch.ones(1, 7).cuda(), -one, one, one)
