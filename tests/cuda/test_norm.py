import math

import pytest
import torch

from megakernel_mamba.cuda import extension
from megakernel_mamba.reference import rmsnorm

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

RTOL = 1e-5


def random(n: int) -> torch.Tensor:
    return torch.randn(n, generator=torch.Generator().manual_seed(n)).cuda()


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
def test_rmsnorm_hand_table(
    v: list[float], w: list[float], expected: list[float]
) -> None:
    out = run(torch.tensor(v).cuda(), torch.tensor(w).cuda())
    assert out.tolist() == pytest.approx(expected, rel=RTOL)


@pytest.mark.parametrize("n", [768, 1536, 777, 5])
def test_rmsnorm_matches_reference(n: int) -> None:
    v, w = random(n), random(n + 1)[:n]
    torch.testing.assert_close(run(v, w), rmsnorm(v) * w, rtol=RTOL, atol=0)


def test_rmsnorm_zero_vector_gives_zeros() -> None:
    out = run(torch.zeros(777).cuda(), random(777))
    assert (out == 0).all()


def test_rmsnorm_overflowing_square_gives_zeros() -> None:
    out = run(torch.tensor([1e20, 1.0]).cuda(), torch.ones(2).cuda())
    assert out.tolist() == [0.0, 0.0]


def test_rmsnorm_twice_is_bit_identical() -> None:
    v, w = random(777), random(778)[:777]
    assert torch.equal(run(v, w), run(v, w))


def test_rmsnorm_writes_only_its_outputs() -> None:
    n = 777
    buffer = torch.full((n + 512,), -7.0).cuda()
    extension().rmsnorm(random(n), random(n), buffer[:n])
    assert (buffer[n:] == -7.0).all()


def test_rmsnorm_leaves_inputs_unchanged() -> None:
    v, w = random(777), random(778)[:777]
    v_before, w_before = v.clone(), w.clone()
    run(v, w)
    assert torch.equal(v, v_before)
    assert torch.equal(w, w_before)
