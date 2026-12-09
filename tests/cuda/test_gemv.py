import math
from collections.abc import Callable

import pytest
import torch

from megakernel_mamba.cuda import extension
from megakernel_mamba.reference import rmsnorm

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

ROUNDING = 1e-6
RTOL = 1e-6

ROWS = [1, 255, 256, 257, 3352, 100_000]

NormedGemv = Callable[[torch.Tensor, torch.Tensor, torch.Tensor], None]


def normed_gemv_in(u: torch.Tensor, W_folded: torch.Tensor, out: torch.Tensor) -> None:
    extension().normed_gemv_in(u, W_folded, out)


def normed_gemv_out_from_zero(
    g: torch.Tensor, W_folded: torch.Tensor, out: torch.Tensor
) -> None:
    out.zero_()
    extension().normed_gemv_out(g, W_folded, out)


BOTH = pytest.mark.parametrize(
    "normed_gemv", [normed_gemv_in, normed_gemv_out_from_zero]
)


def assert_gemv_close(W: torch.Tensor, v: torch.Tensor, out: torch.Tensor) -> None:
    allowed = ROUNDING * (W.abs() @ v.abs())
    assert ((out - W @ v).abs() <= allowed).all()


@BOTH
def test_normed_gemv_matches_hand_computed_value(normed_gemv: NormedGemv) -> None:
    u = torch.tensor([3.0, 4.0, 0.0, 0.0]).cuda()
    w = torch.tensor([2.0, 0.5, 1.0, 1.0]).cuda()
    W = torch.tensor([[1.0, 10.0, 0.0, 0.0]]).cuda()
    out = torch.empty(1).cuda()
    expected = torch.tensor([26 / math.sqrt(6.25 + 1e-5)])

    normed_gemv(u, W * w, out)

    torch.testing.assert_close(out.cpu(), expected, rtol=RTOL, atol=0)


@BOTH
@pytest.mark.parametrize(
    ("rows", "cols"),
    [*((rows, 768) for rows in ROWS), (768, 1536), (5, 36), (7, 12), (3, 4)],
)
def test_normed_gemv_matches_reference(
    normed_gemv: NormedGemv, rows: int, cols: int, rng: torch.Generator
) -> None:
    W = torch.randn(rows, cols, generator=rng).cuda()
    u, w = torch.randn(2, cols, generator=rng).cuda()
    out = torch.empty(rows).cuda()

    normed_gemv(u, W * w, out)

    assert_gemv_close(W, rmsnorm(u) * w, out)


@BOTH
@pytest.mark.parametrize("rows", ROWS)
def test_normed_gemv_writes_only_its_outputs(
    normed_gemv: NormedGemv, rows: int, rng: torch.Generator
) -> None:
    cols = 8
    W = torch.randn(rows, cols, generator=rng).cuda()
    u = torch.randn(cols, generator=rng).cuda()
    buffer = torch.full((rows + 512,), -7.0).cuda()

    normed_gemv(u, W, buffer[:rows])

    assert (buffer[rows:] == -7.0).all()


@BOTH
def test_normed_gemv_zero_vector_gives_zeros(
    normed_gemv: NormedGemv, rng: torch.Generator
) -> None:
    W = torch.randn(5, 768, generator=rng).cuda()
    out = torch.empty(5).cuda()

    normed_gemv(torch.zeros(768).cuda(), W, out)

    assert (out == 0).all()


@BOTH
def test_normed_gemv_overflowing_square_gives_zeros(normed_gemv: NormedGemv) -> None:
    u = torch.tensor([1e20, 1.0, 0.0, 0.0]).cuda()
    out = torch.empty(2).cuda()

    normed_gemv(u, torch.ones(2, 4).cuda(), out)

    assert out.tolist() == [0.0, 0.0]


@BOTH
def test_normed_gemv_leaves_inputs_unchanged(
    normed_gemv: NormedGemv, rng: torch.Generator
) -> None:
    W = torch.randn(5, 4, generator=rng).cuda()
    u = torch.randn(4, generator=rng).cuda()
    W_before, u_before = W.clone(), u.clone()

    normed_gemv(u, W, torch.empty(5).cuda())

    assert torch.equal(W, W_before)
    assert torch.equal(u, u_before)


@BOTH
def test_normed_gemv_rejects_columns_not_a_multiple_of_4(
    normed_gemv: NormedGemv,
) -> None:
    W = torch.ones(2, 7).cuda()
    u = torch.ones(7).cuda()

    with pytest.raises(RuntimeError, match="multiple of 4"):
        normed_gemv(u, W, torch.empty(2).cuda())


@pytest.mark.parametrize(("rows", "cols"), [(768, 1536), (5, 4), (7, 12)])
def test_normed_gemv_out_adds_to_out(
    rows: int, cols: int, rng: torch.Generator
) -> None:
    W = torch.randn(rows, cols, generator=rng).cuda()
    g, w = torch.randn(2, cols, generator=rng).cuda()
    u = torch.randn(rows, generator=rng).cuda()
    out = u.clone()
    v = rmsnorm(g) * w

    extension().normed_gemv_out(g, W * w, out)

    allowed = ROUNDING * (W.abs() @ v.abs() + u.abs())
    assert ((out - (u + W @ v)).abs() <= allowed).all()
