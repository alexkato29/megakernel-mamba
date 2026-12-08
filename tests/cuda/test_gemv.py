import math

import pytest
import torch

from megakernel_mamba.cuda import extension
from megakernel_mamba.reference import rmsnorm

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

ROUNDING = 1e-6
RTOL = 1e-6

ROWS = [1, 255, 256, 257, 3352, 100_000]


def gemv_out_from_zero(v: torch.Tensor, W: torch.Tensor, out: torch.Tensor) -> None:
    out.zero_()
    extension().gemv_out(v, W, out)


def assert_gemv_close(W: torch.Tensor, v: torch.Tensor, out: torch.Tensor) -> None:
    allowed = ROUNDING * (W.abs() @ v.abs())
    assert ((out - W @ v).abs() <= allowed).all()


def test_gemv_small_integer_product_is_exact() -> None:
    W = torch.tensor([[1.0, 2.0, 3.0, 0.0], [4.0, 5.0, 6.0, 1.0]]).cuda()
    v = torch.tensor([1.0, 0.0, 2.0, 3.0]).cuda()
    out = torch.empty(2).cuda()

    gemv_out_from_zero(v, W, out)

    assert out.tolist() == [7.0, 19.0]


@pytest.mark.parametrize(
    ("rows", "cols"),
    [*((rows, 768) for rows in ROWS), (768, 1536), (5, 4), (7, 12)],
)
def test_gemv_matches_torch(rows: int, cols: int, rng: torch.Generator) -> None:
    W = torch.randn(rows, cols, generator=rng).cuda()
    v = torch.randn(cols, generator=rng).cuda()
    out = torch.empty(rows).cuda()

    gemv_out_from_zero(v, W, out)

    assert_gemv_close(W, v, out)


@pytest.mark.parametrize("rows", ROWS)
def test_gemv_writes_only_its_outputs(rows: int, rng: torch.Generator) -> None:
    cols = 8
    W = torch.randn(rows, cols, generator=rng).cuda()
    v = torch.randn(cols, generator=rng).cuda()
    buffer = torch.full((rows + 512,), -7.0).cuda()

    gemv_out_from_zero(v, W, buffer[:rows])

    assert (buffer[rows:] == -7.0).all()


def test_gemv_cancellation_is_within_scaled_rounding() -> None:
    W = torch.tensor([[1e8, 1.0, -1e8, 0.0]]).cuda()
    v = torch.ones(4).cuda()
    out = torch.empty(1).cuda()

    gemv_out_from_zero(v, W, out)

    assert out.item() in (0.0, 1.0)
    assert_gemv_close(W, v, out)


def test_gemv_leaves_inputs_unchanged(rng: torch.Generator) -> None:
    W = torch.randn(5, 4, generator=rng).cuda()
    v = torch.randn(4, generator=rng).cuda()
    W_before, v_before = W.clone(), v.clone()

    gemv_out_from_zero(v, W, torch.empty(5).cuda())

    assert torch.equal(W, W_before)
    assert torch.equal(v, v_before)


@pytest.mark.parametrize(("rows", "cols"), [(768, 1536), (5, 4), (7, 12)])
def test_gemv_out_adds_to_out(rows: int, cols: int, rng: torch.Generator) -> None:
    W = torch.randn(rows, cols, generator=rng).cuda()
    v = torch.randn(cols, generator=rng).cuda()
    u = torch.randn(rows, generator=rng).cuda()
    out = u.clone()

    extension().gemv_out(v, W, out)

    allowed = ROUNDING * (W.abs() @ v.abs() + u.abs())
    assert ((out - (u + W @ v)).abs() <= allowed).all()


def test_gemv_rejects_columns_not_a_multiple_of_4() -> None:
    W = torch.ones(2, 7).cuda()
    v = torch.ones(7).cuda()

    with pytest.raises(RuntimeError, match="multiple of 4"):
        gemv_out_from_zero(v, W, torch.empty(2).cuda())


def normed_gemv_in(u: torch.Tensor, w: torch.Tensor, W: torch.Tensor) -> torch.Tensor:
    out = torch.empty(W.size(0), device="cuda")
    extension().normed_gemv_in(u, W * w, out)
    return out


def test_normed_gemv_in_matches_hand_computed_value() -> None:
    u = torch.tensor([3.0, 4.0, 0.0, 0.0]).cuda()
    w = torch.tensor([2.0, 0.5, 1.0, 1.0]).cuda()
    W = torch.tensor([[1.0, 10.0, 0.0, 0.0]]).cuda()
    expected = torch.tensor([26 / math.sqrt(6.25 + 1e-5)])

    out = normed_gemv_in(u, w, W)

    torch.testing.assert_close(out.cpu(), expected, rtol=RTOL, atol=0)


@pytest.mark.parametrize(
    ("rows", "cols"),
    [*((rows, 768) for rows in ROWS), (5, 36), (7, 12), (3, 4)],
)
def test_normed_gemv_in_matches_reference(
    rows: int, cols: int, rng: torch.Generator
) -> None:
    W = torch.randn(rows, cols, generator=rng).cuda()
    u, w = torch.randn(2, cols, generator=rng).cuda()

    out = normed_gemv_in(u, w, W)

    assert_gemv_close(W, rmsnorm(u) * w, out)


@pytest.mark.parametrize("rows", ROWS)
def test_normed_gemv_in_writes_only_its_outputs(
    rows: int, rng: torch.Generator
) -> None:
    cols = 8
    W = torch.randn(rows, cols, generator=rng).cuda()
    u = torch.randn(cols, generator=rng).cuda()
    buffer = torch.full((rows + 512,), -7.0).cuda()

    extension().normed_gemv_in(u, W, buffer[:rows])

    assert (buffer[rows:] == -7.0).all()


def test_normed_gemv_in_zero_vector_gives_zeros(rng: torch.Generator) -> None:
    W = torch.randn(5, 768, generator=rng).cuda()
    w = torch.randn(768, generator=rng).cuda()

    out = normed_gemv_in(torch.zeros(768).cuda(), w, W)

    assert (out == 0).all()


def test_normed_gemv_in_overflowing_square_gives_zeros() -> None:
    u = torch.tensor([1e20, 1.0, 0.0, 0.0]).cuda()

    out = normed_gemv_in(u, torch.ones(4).cuda(), torch.ones(2, 4).cuda())

    assert out.tolist() == [0.0, 0.0]


def test_normed_gemv_in_leaves_inputs_unchanged(rng: torch.Generator) -> None:
    W = torch.randn(5, 4, generator=rng).cuda()
    u = torch.randn(4, generator=rng).cuda()
    W_before, u_before = W.clone(), u.clone()

    extension().normed_gemv_in(u, W, torch.empty(5).cuda())

    assert torch.equal(W, W_before)
    assert torch.equal(u, u_before)


def test_normed_gemv_in_rejects_columns_not_a_multiple_of_4() -> None:
    W = torch.ones(2, 7).cuda()
    u = torch.ones(7).cuda()

    with pytest.raises(RuntimeError, match="multiple of 4"):
        extension().normed_gemv_in(u, W, torch.empty(2).cuda())
