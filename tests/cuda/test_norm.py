import math

import pytest
import torch

from megakernel_mamba.cuda import extension
from megakernel_mamba.reference import rmsnorm

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

RTOL = 1e-5

SIZES = [1, 255, 256, 257, 768, 1536]


def run(v: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(v)
    extension().rmsnorm(v, w, out)
    return out


@pytest.mark.parametrize(
    ("v", "w", "expected"),
    [
        (
            [3.0, 4.0],
            [2.0, 0.5],
            [3 / math.sqrt(12.5 + 1e-5) * 2, 4 / math.sqrt(12.5 + 1e-5) * 0.5],
        ),
        ([0.001, 0.001], [1.0, 1.0], [0.001 / math.sqrt(1e-6 + 1e-5)] * 2),
    ],
)
def test_rmsnorm_matches_hand_computed_values(
    v: list[float], w: list[float], expected: list[float]
) -> None:
    out = run(torch.tensor(v).cuda(), torch.tensor(w).cuda())

    torch.testing.assert_close(out.cpu(), torch.tensor(expected), rtol=RTOL, atol=0)


@pytest.mark.parametrize("n", SIZES)
def test_rmsnorm_matches_reference(n: int, rng: torch.Generator) -> None:
    v, w = torch.randn(2, n, generator=rng).cuda()

    out = run(v, w)

    torch.testing.assert_close(out, rmsnorm(v) * w, rtol=RTOL, atol=0)


def test_rmsnorm_zero_vector_gives_zeros(rng: torch.Generator) -> None:
    w = torch.randn(768, generator=rng).cuda()

    out = run(torch.zeros(768).cuda(), w)

    assert (out == 0).all()


def test_rmsnorm_overflowing_square_gives_zeros() -> None:
    out = run(torch.tensor([1e20, 1.0]).cuda(), torch.ones(2).cuda())

    assert out.tolist() == [0.0, 0.0]


def test_rmsnorm_twice_is_bit_identical(rng: torch.Generator) -> None:
    v, w = torch.randn(2, 768, generator=rng).cuda()

    first, second = run(v, w), run(v, w)

    assert torch.equal(first, second)


@pytest.mark.parametrize("n", SIZES)
def test_rmsnorm_writes_only_its_outputs(n: int, rng: torch.Generator) -> None:
    v, w = torch.randn(2, n, generator=rng).cuda()
    buffer = torch.full((n + 512,), -7.0).cuda()

    extension().rmsnorm(v, w, buffer[:n])

    assert (buffer[n:] == -7.0).all()


def test_rmsnorm_leaves_inputs_unchanged(rng: torch.Generator) -> None:
    v, w = torch.randn(2, 768, generator=rng).cuda()
    v_before, w_before = v.clone(), w.clone()

    run(v, w)

    assert torch.equal(v, v_before)
    assert torch.equal(w, w_before)
