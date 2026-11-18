import math

import pytest
import torch
from torch.nn.functional import silu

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


def run_gated(y: torch.Tensor, z: torch.Tensor, w: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(y)
    extension().gated_rmsnorm(y, z, w, out)
    return out


def test_gated_rmsnorm_hand_table() -> None:
    y = torch.tensor([3.0, 4.0]).cuda()
    z = torch.tensor([100.0, -100.0]).cuda()
    w = torch.tensor([2.0, 0.5]).cuda()
    expected = [300 / math.sqrt(45000 + 1e-5) * 2, 0.0]
    assert run_gated(y, z, w).tolist() == pytest.approx(expected, rel=RTOL, abs=1e-30)


@pytest.mark.parametrize("n", [1536, 777, 5])
def test_gated_rmsnorm_matches_reference(n: int) -> None:
    y, z, w = random(n), random(n + 1)[:n], random(n + 2)[:n]
    expected = rmsnorm(y * silu(z)) * w
    torch.testing.assert_close(run_gated(y, z, w), expected, rtol=RTOL, atol=1e-7)


def test_gated_rmsnorm_closed_gate_gives_zeros() -> None:
    out = run_gated(random(777), torch.full((777,), -100.0).cuda(), random(778)[:777])
    assert out.abs().max() < 1e-30


def test_gated_rmsnorm_writes_only_its_outputs() -> None:
    n = 777
    buffer = torch.full((n + 512,), -7.0).cuda()
    extension().gated_rmsnorm(random(n), random(n), random(n), buffer[:n])
    assert (buffer[n:] == -7.0).all()


def test_gated_rmsnorm_leaves_inputs_unchanged() -> None:
    y, z, w = random(777), random(778)[:777], random(779)[:777]
    before = y.clone(), z.clone(), w.clone()
    run_gated(y, z, w)
    assert torch.equal(y, before[0])
    assert torch.equal(z, before[1])
    assert torch.equal(w, before[2])
