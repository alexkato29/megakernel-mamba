from typing import cast

import pytest
import torch

from megakernel_mamba.cuda import mamba
from megakernel_mamba.reference import Mamba, MambaBlock

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

RTOL = 1e-4
ATOL = 1e-4

SMALL = (2, 37, 60, 7, 3)
SHAPES = pytest.mark.parametrize(
    ("layers", "d_model", "d_inner", "d_state", "heads"),
    [SMALL, (24, 768, 1536, 128, 24)],
    ids=["small", "real"],
)


def random_model(
    layers: int,
    d_model: int,
    d_inner: int,
    d_state: int,
    heads: int,
    rng: torch.Generator,
) -> Mamba:
    d_xbc = d_inner + 2 * d_state
    blocks = [
        MambaBlock(
            input_norm=torch.randn(d_model, generator=rng),
            a_log=torch.randn(heads, generator=rng),
            W_conv=torch.randn(d_xbc, 4, generator=rng) / 2,
            conv_biases=torch.randn(d_xbc, generator=rng),
            d=torch.randn(heads, generator=rng),
            dt_bias=torch.randn(heads, generator=rng),
            rms_weight=torch.randn(d_inner, generator=rng),
            W_in=torch.randn(d_inner + d_xbc + heads, d_model, generator=rng)
            / d_model**0.5,
            W_out=torch.randn(d_model, d_inner, generator=rng) / d_inner**0.5,
        )
        for _ in range(layers)
    ]
    return Mamba(torch.randn(d_model, generator=rng), blocks).cuda()


def random_state(
    layers: int, d_inner: int, d_state: int, rng: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    hist = torch.randn(layers, d_inner + 2 * d_state, 3, generator=rng).cuda()
    H = torch.randn(layers, d_inner, d_state, generator=rng).cuda()
    return hist, H


@SHAPES
@pytest.mark.parametrize("position", ["first", "middle", "last"])
def test_block_step_matches_reference_over_tokens(
    position: str,
    layers: int,
    d_model: int,
    d_inner: int,
    d_state: int,
    heads: int,
    rng: torch.Generator,
) -> None:
    reference = random_model(layers, d_model, d_inner, d_state, heads, rng)
    model = mamba(reference)
    hist, H = random_state(layers, d_inner, d_state, rng)
    layer = {"first": 0, "middle": layers // 2, "last": layers - 1}[position]
    block = cast(MambaBlock, reference.blocks[layer])

    for _ in range(3):
        u = torch.randn(d_model, generator=rng).cuda()
        block_out, expected_hist, expected_H = block.step(
            u[None], hist[layer][None], H[layer][None]
        )
        running = u.clone()

        model.block_step(layer, running, hist[layer], H[layer])

        torch.testing.assert_close(running, u + block_out[0], rtol=RTOL, atol=ATOL)
        torch.testing.assert_close(hist[layer], expected_hist[0], rtol=RTOL, atol=ATOL)
        torch.testing.assert_close(H[layer], expected_H[0], rtol=RTOL, atol=ATOL)


@SHAPES
def test_forward_matches_reference_over_tokens(
    layers: int,
    d_model: int,
    d_inner: int,
    d_state: int,
    heads: int,
    rng: torch.Generator,
) -> None:
    reference = random_model(layers, d_model, d_inner, d_state, heads, rng)
    model = mamba(reference)
    hist, H = random_state(layers, d_inner, d_state, rng)
    out = torch.empty(d_model, device="cuda")

    for _ in range(5):
        u = torch.randn(d_model, generator=rng).cuda()
        expected, expected_hist, expected_H = reference(
            u[None], hist[:, None], H[:, None]
        )

        model.forward(u, hist, H, out)

        torch.testing.assert_close(out, expected[0], rtol=RTOL, atol=ATOL)
        torch.testing.assert_close(hist, expected_hist[:, 0], rtol=RTOL, atol=ATOL)
        torch.testing.assert_close(H, expected_H[:, 0], rtol=RTOL, atol=ATOL)


def test_forward_leaves_input_unchanged(rng: torch.Generator) -> None:
    layers, d_model, d_inner, d_state, _ = SMALL
    model = mamba(random_model(*SMALL, rng))
    hist, H = random_state(layers, d_inner, d_state, rng)
    u = torch.randn(d_model, generator=rng).cuda()
    u_before = u.clone()

    model.forward(u, hist, H, torch.empty(d_model, device="cuda"))

    assert torch.equal(u, u_before)


def test_forward_matches_reference_over_200_tokens_with_a_slow_head(
    rng: torch.Generator,
) -> None:
    layers, d_model, d_inner, d_state, _ = SMALL
    reference = random_model(*SMALL, rng)
    for block in reference.blocks:
        cast(MambaBlock, block).a[0] = -1e-4
    model = mamba(reference)
    hist, H = random_state(layers, d_inner, d_state, rng)
    out = torch.empty(d_model, device="cuda")

    for _ in range(200):
        u = torch.randn(d_model, generator=rng).cuda()
        expected, expected_hist, expected_H = reference(
            u[None], hist[:, None], H[:, None]
        )

        model.forward(u, hist, H, out)

        torch.testing.assert_close(out, expected[0], rtol=RTOL, atol=ATOL)
        torch.testing.assert_close(H, expected_H[:, 0], rtol=RTOL, atol=ATOL)
