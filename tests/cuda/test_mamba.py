from typing import cast

import pytest
import torch

from megakernel_mamba.cuda import mamba
from megakernel_mamba.reference import Mamba, MambaBlock

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

SHAPES = pytest.mark.parametrize(
    ("layers", "d_model", "d_inner", "d_state", "heads"),
    [(2, 37, 60, 7, 3), (24, 768, 1536, 128, 24)],
    ids=["small", "real"],
)


def random_model(
    layers: int, d_model: int, d_inner: int, d_state: int, heads: int
) -> Mamba:
    d_xbc = d_inner + 2 * d_state
    blocks = [
        MambaBlock(
            input_norm=torch.randn(d_model),
            a_log=torch.randn(heads),
            W_conv=torch.randn(d_xbc, 4) / 2,
            conv_biases=torch.randn(d_xbc),
            d=torch.randn(heads),
            dt_bias=torch.randn(heads),
            rms_weight=torch.randn(d_inner),
            W_in=torch.randn(d_inner + d_xbc + heads, d_model) / d_model**0.5,
            W_out=torch.randn(d_model, d_inner) / d_inner**0.5,
        )
        for _ in range(layers)
    ]
    return Mamba(torch.randn(d_model), blocks).cuda()


def random_state(
    layers: int, d_inner: int, d_state: int
) -> tuple[torch.Tensor, torch.Tensor]:
    hist = torch.randn(layers, d_inner + 2 * d_state, 3, device="cuda")
    H = torch.randn(layers, d_inner, d_state, device="cuda")
    return hist, H


@SHAPES
def test_block_step_matches_reference_over_tokens(
    layers: int, d_model: int, d_inner: int, d_state: int, heads: int
) -> None:
    torch.manual_seed(0)
    reference = random_model(layers, d_model, d_inner, d_state, heads)
    model = mamba(reference)
    hist, H = random_state(layers, d_inner, d_state)
    layer = layers - 1
    block = cast(MambaBlock, reference.blocks[layer])
    for _ in range(3):
        u = torch.randn(d_model, device="cuda")
        block_out, expected_hist, expected_H = block.step(
            u[None], hist[layer][None], H[layer][None]
        )
        running = u.clone()
        model.block_step(layer, running, hist[layer], H[layer])
        torch.testing.assert_close(running, u + block_out[0], rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(hist[layer], expected_hist[0], rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(H[layer], expected_H[0], rtol=1e-4, atol=1e-4)


@SHAPES
def test_forward_matches_reference_over_tokens(
    layers: int, d_model: int, d_inner: int, d_state: int, heads: int
) -> None:
    torch.manual_seed(0)
    reference = random_model(layers, d_model, d_inner, d_state, heads)
    model = mamba(reference)
    hist, H = random_state(layers, d_inner, d_state)
    out = torch.empty(d_model, device="cuda")
    for _ in range(5):
        u = torch.randn(d_model, device="cuda")
        u_before = u.clone()
        expected, expected_hist, expected_H = reference(
            u[None], hist[:, None], H[:, None]
        )
        model.forward(u, hist, H, out)
        torch.testing.assert_close(out, expected[0], rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(hist, expected_hist[:, 0], rtol=1e-4, atol=1e-4)
        torch.testing.assert_close(H, expected_H[:, 0], rtol=1e-4, atol=1e-4)
        assert torch.equal(u, u_before)
