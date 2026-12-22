from time import perf_counter, sleep
from typing import cast

import pytest
import torch

from megakernel_mamba.cuda import mamba, running
from megakernel_mamba.reference import Mamba, MambaBlock

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

RTOL = 1e-4
ATOL = 1e-4
STOP_SECONDS = 2
B200_SHARED_MEMORY_BYTES = 232_448
STATE_CHANNELS_PER_BLOCK = 16
FLOAT_BYTES = 4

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
def test_forward_matches_reference_over_restarts(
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

        with running(model, hist, H):
            model.forward(u, out)

        torch.testing.assert_close(out, expected[0], rtol=RTOL, atol=ATOL)
        torch.testing.assert_close(hist, expected_hist[:, 0], rtol=RTOL, atol=ATOL)
        torch.testing.assert_close(H, expected_H[:, 0], rtol=RTOL, atol=ATOL)


def test_forward_leaves_input_unchanged(rng: torch.Generator) -> None:
    layers, d_model, d_inner, d_state, _ = SMALL
    model = mamba(random_model(*SMALL, rng))
    hist, H = random_state(layers, d_inner, d_state, rng)
    u = torch.randn(d_model, generator=rng).cuda()
    u_before = u.clone()

    with running(model, hist, H):
        model.forward(u, torch.empty(d_model, device="cuda"))

    assert torch.equal(u, u_before)


def test_forward_on_cpu_tensors_matches_gpu_tensors(rng: torch.Generator) -> None:
    layers, d_model, d_inner, d_state, _ = SMALL
    reference = random_model(*SMALL, rng)
    hist, H = random_state(layers, d_inner, d_state, rng)
    u = torch.randn(d_model, generator=rng)
    on_gpu, on_cpu = torch.empty(d_model, device="cuda"), torch.empty(d_model)

    with running(mamba(reference), hist.clone(), H.clone()) as model:
        model.forward(u.cuda(), on_gpu)
    with running(mamba(reference), hist.clone(), H.clone()) as model:
        model.forward(u, on_cpu)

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
    inputs = torch.randn(200, d_model, generator=rng).cuda()
    outs = torch.empty_like(inputs)
    expected = []
    expected_hist, expected_H = hist[:, None], H[:, None]
    for u in inputs:
        expected_out, expected_hist, expected_H = reference(
            u[None], expected_hist, expected_H
        )
        expected.append(expected_out)

    with running(model, hist, H):
        for u, out in zip(inputs, outs, strict=True):
            model.forward(u, out)

    torch.testing.assert_close(outs, torch.cat(expected), rtol=RTOL, atol=ATOL)
    torch.testing.assert_close(H, expected_H[:, 0], rtol=RTOL, atol=ATOL)


def test_forward_matches_reference_after_an_idle_second(rng: torch.Generator) -> None:
    layers, d_model, d_inner, d_state, _ = SMALL
    reference = random_model(*SMALL, rng)
    model = mamba(reference)
    hist, H = random_state(layers, d_inner, d_state, rng)
    first, second = torch.randn(2, d_model, generator=rng).cuda()
    out = torch.empty(d_model, device="cuda")
    _, later_hist, later_H = reference(first[None], hist[:, None], H[:, None])
    expected, _, _ = reference(second[None], later_hist, later_H)

    with running(model, hist, H):
        model.forward(first, out)
        sleep(1)
        model.forward(second, out)

    torch.testing.assert_close(out, expected[0], rtol=RTOL, atol=ATOL)


def test_start_serves_a_different_state_after_stop(rng: torch.Generator) -> None:
    layers, d_model, d_inner, d_state, _ = SMALL
    reference = random_model(*SMALL, rng)
    model = mamba(reference)
    hist, H = random_state(layers, d_inner, d_state, rng)
    other_hist, other_H = random_state(layers, d_inner, d_state, rng)
    u = torch.randn(d_model, generator=rng).cuda()
    out = torch.empty(d_model, device="cuda")
    expected, _, expected_H = reference(u[None], other_hist[:, None], other_H[:, None])

    with running(model, hist, H):
        model.forward(u, out)
    with running(model, other_hist, other_H):
        model.forward(u, out)

    torch.testing.assert_close(out, expected[0], rtol=RTOL, atol=ATOL)
    torch.testing.assert_close(other_H, expected_H[:, 0], rtol=RTOL, atol=ATOL)


def test_stopping_before_any_token_leaves_the_state_unchanged(
    rng: torch.Generator,
) -> None:
    layers, _, d_inner, d_state, _ = SMALL
    model = mamba(random_model(*SMALL, rng))
    hist, H = random_state(layers, d_inner, d_state, rng)
    H_before = H.clone()

    model.start(hist, H)
    model.stop()

    assert torch.equal(H, H_before)


def test_stop_overwrites_the_tensor_with_the_state_the_kernel_holds(
    rng: torch.Generator,
) -> None:
    layers, d_model, d_inner, d_state, _ = SMALL
    reference = random_model(*SMALL, rng)
    model = mamba(reference)
    hist, H = random_state(layers, d_inner, d_state, rng)
    u = torch.randn(d_model, generator=rng).cuda()
    _, _, expected_H = reference(u[None], hist[:, None], H[:, None])

    with running(model, hist, H):
        model.forward(u, torch.empty(d_model))
        H.copy_(torch.zeros(H.shape))

    torch.testing.assert_close(H, expected_H[:, 0], rtol=RTOL, atol=ATOL)


def test_state_matches_reference_after_the_idle_kernel_exits(
    rng: torch.Generator,
) -> None:
    layers, d_model, d_inner, d_state, _ = SMALL
    reference = random_model(*SMALL, rng)
    model = mamba(reference)
    hist, H = random_state(layers, d_inner, d_state, rng)
    u = torch.randn(d_model, generator=rng).cuda()
    _, _, expected_H = reference(u[None], hist[:, None], H[:, None])

    with running(model, hist, H):
        model.forward(u, torch.empty(d_model))
        torch.cuda.synchronize()

    torch.testing.assert_close(H, expected_H[:, 0], rtol=RTOL, atol=ATOL)


@pytest.mark.parametrize("tokens", [0, 1])
def test_destroying_a_model_stops_its_kernel(tokens: int, rng: torch.Generator) -> None:
    layers, d_model, d_inner, d_state, _ = SMALL
    model = mamba(random_model(*SMALL, rng))
    hist, H = random_state(layers, d_inner, d_state, rng)
    model.start(hist, H)
    for _ in range(tokens):
        model.forward(torch.zeros(d_model), torch.empty(d_model))

    start = perf_counter()
    del model
    torch.cuda.synchronize()

    assert perf_counter() - start < STOP_SECONDS


def test_forward_raises_before_start(rng: torch.Generator) -> None:
    _, d_model, _, _, _ = SMALL
    model = mamba(random_model(*SMALL, rng))

    with pytest.raises(RuntimeError, match="call start first"):
        model.forward(torch.zeros(d_model), torch.empty(d_model))


def test_start_raises_while_the_kernel_runs(rng: torch.Generator) -> None:
    layers, _, d_inner, d_state, _ = SMALL
    model = mamba(random_model(*SMALL, rng))
    hist, H = random_state(layers, d_inner, d_state, rng)

    with (
        running(model, hist, H),
        pytest.raises(RuntimeError, match="already running"),
    ):
        model.start(hist, H)


@pytest.mark.parametrize(
    ("layers", "d_state"),
    [
        (2, 2048),
        (B200_SHARED_MEMORY_BYTES // (FLOAT_BYTES * STATE_CHANNELS_PER_BLOCK * 16), 16),
    ],
    ids=["far-over", "exactly-the-limit"],
)
def test_start_raises_when_the_state_does_not_fit_in_shared_memory(
    layers: int, d_state: int, rng: torch.Generator
) -> None:
    _, d_model, d_inner, _, heads = SMALL
    model = mamba(random_model(layers, d_model, d_inner, d_state, heads, rng))
    hist, H = random_state(layers, d_inner, d_state, rng)

    with pytest.raises(RuntimeError, match="bytes of shared memory"):
        model.start(hist, H)


def test_forward_raises_after_the_idle_kernel_exits(rng: torch.Generator) -> None:
    layers, d_model, d_inner, d_state, _ = SMALL
    model = mamba(random_model(*SMALL, rng))
    hist, H = random_state(layers, d_inner, d_state, rng)
    u, out = torch.zeros(d_model), torch.empty(d_model)

    with running(model, hist, H):
        model.forward(u, out)
        torch.cuda.synchronize()

        with pytest.raises(RuntimeError, match="has exited"):
            model.forward(u, out)
