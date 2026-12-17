from time import perf_counter, sleep
from typing import cast

import pytest
import torch

from megakernel_mamba.cuda import mamba
from megakernel_mamba.reference import Mamba, MambaBlock

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

RTOL = 1e-4
ATOL = 1e-4
STOP_SECONDS = 2

SMALL = (2, 36, 60, 8, 3)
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


def test_forward_on_cpu_tensors_matches_gpu_tensors(rng: torch.Generator) -> None:
    layers, d_model, d_inner, d_state, _ = SMALL
    reference = random_model(*SMALL, rng)
    hist, H = random_state(layers, d_inner, d_state, rng)
    u = torch.randn(d_model, generator=rng)
    on_gpu, on_cpu = torch.empty(d_model, device="cuda"), torch.empty(d_model)

    mamba(reference).forward(u.cuda(), hist.clone(), H.clone(), on_gpu)
    mamba(reference).forward(u, hist.clone(), H.clone(), on_cpu)

    assert torch.equal(on_cpu, on_gpu.cpu())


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


def test_forward_matches_reference_after_an_idle_second(rng: torch.Generator) -> None:
    layers, d_model, d_inner, d_state, _ = SMALL
    reference = random_model(*SMALL, rng)
    model = mamba(reference)
    hist, H = random_state(layers, d_inner, d_state, rng)
    out = torch.empty(d_model, device="cuda")

    model.forward(torch.randn(d_model, generator=rng), hist, H, out)
    sleep(1)
    u = torch.randn(d_model, generator=rng).cuda()
    expected, _, _ = reference(u[None], hist[:, None], H[:, None])
    model.forward(u, hist, H, out)

    torch.testing.assert_close(out, expected[0], rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize("tokens", [0, 1])
def test_destroying_a_model_stops_its_kernel(tokens: int, rng: torch.Generator) -> None:
    layers, d_model, d_inner, d_state, _ = SMALL
    model = mamba(random_model(*SMALL, rng))
    hist, H = random_state(layers, d_inner, d_state, rng)
    for _ in range(tokens):
        model.forward(torch.zeros(d_model), hist, H, torch.empty(d_model))

    start = perf_counter()
    del model
    torch.cuda.synchronize()

    assert perf_counter() - start < STOP_SECONDS


def test_forward_rejects_a_different_state(rng: torch.Generator) -> None:
    layers, d_model, d_inner, d_state, _ = SMALL
    model = mamba(random_model(*SMALL, rng))
    hist, H = random_state(layers, d_inner, d_state, rng)
    u, out = torch.zeros(d_model), torch.empty(d_model)
    model.forward(u, hist, H, out)

    with pytest.raises(RuntimeError, match="same hist and H"):
        model.forward(u, hist.clone(), H, out)


def test_forward_raises_after_the_idle_kernel_exits(rng: torch.Generator) -> None:
    layers, d_model, d_inner, d_state, _ = SMALL
    model = mamba(random_model(*SMALL, rng))
    hist, H = random_state(layers, d_inner, d_state, rng)
    u, out = torch.zeros(d_model), torch.empty(d_model)

    model.forward(u, hist, H, out)
    torch.cuda.synchronize()

    with pytest.raises(RuntimeError, match="kernel has exited"):
        model.forward(u, hist, H, out)
