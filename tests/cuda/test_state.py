import math
from types import SimpleNamespace
from typing import cast

import pytest
import torch

from megakernel_mamba.cuda import extension
from megakernel_mamba.reference import MambaBlock

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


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


def test_state_update_hand_table() -> None:
    x = torch.tensor([2.0]).cuda()
    zero = torch.zeros(1).cuda()
    b = torch.tensor([1.0, 3.0]).cuda()
    c = torch.tensor([10.0, 100.0]).cuda()
    H = torch.tensor([[4.0, 8.0]]).cuda()
    a = torch.tensor([-1.0]).cuda()
    d = torch.tensor([0.5]).cuda()
    out = run(x, zero, b, c, H, a, zero, d)
    ln2 = math.log(2)
    expected_H = [2 + 2 * ln2, 4 + 6 * ln2]
    assert H[0].tolist() == pytest.approx(expected_H, rel=1e-6)
    expected_out = 10 * expected_H[0] + 100 * expected_H[1] + 1
    assert out.tolist() == pytest.approx([expected_out], rel=1e-6)


@pytest.mark.parametrize(
    ("heads", "channels", "states"),
    [(24, 1536, 128), (3, 300, 7), (300, 600, 5)],
    ids=["real", "head-across-blocks", "more-heads-than-one-block"],
)
def test_state_update_matches_reference_over_tokens(
    heads: int, channels: int, states: int
) -> None:
    torch.manual_seed(0)
    a = -torch.exp(torch.randn(heads, device="cuda"))
    dt_bias, d = torch.randn(2, heads, device="cuda")
    H = torch.randn(channels, states, device="cuda")
    for _ in range(5):
        x = torch.randn(channels, device="cuda")
        dt_raw = torch.randn(heads, device="cuda")
        b, c = torch.randn(2, states, device="cuda")
        expected_out, expected_H = reference(x, dt_raw, b, c, H, a, dt_bias, d)
        out = run(x, dt_raw, b, c, H, a, dt_bias, d)
        torch.testing.assert_close(H, expected_H, rtol=1e-4, atol=1e-5)
        bound = 1e-5 * (expected_H.abs() @ c.abs() + 1)
        assert ((out - expected_out).abs() <= bound).all()


def test_state_update_softplus_at_large_inputs() -> None:
    x = torch.tensor([0.0, 1.0]).cuda()
    dt_raw = torch.tensor([100.0, -100.0]).cuda()
    one = torch.ones(1).cuda()
    H = torch.tensor([[2.0], [2.0]]).cuda()
    a = torch.tensor([-0.01, -1.0]).cuda()
    zeros = torch.zeros(2).cuda()
    out = run(x, dt_raw, one, one, H, a, zeros, zeros)
    assert out.tolist() == pytest.approx([2 * math.exp(-1), 2.0], rel=1e-6)


def test_state_update_writes_only_its_channels() -> None:
    heads, channels, states = 3, 300, 7
    torch.manual_seed(0)
    out = torch.full((channels + 512,), -7.0).cuda()
    H = torch.full((channels + 512, states), -7.0).cuda()
    extension().state_update(
        torch.randn(channels, device="cuda"),
        torch.randn(heads, device="cuda"),
        torch.randn(states, device="cuda"),
        torch.randn(states, device="cuda"),
        H[:channels],
        -torch.ones(heads, device="cuda"),
        torch.randn(heads, device="cuda"),
        torch.randn(heads, device="cuda"),
        out[:channels],
    )
    assert (out[channels:] == -7.0).all()
    assert (H[channels:] == -7.0).all()
