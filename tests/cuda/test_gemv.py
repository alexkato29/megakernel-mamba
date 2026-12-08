from collections.abc import Callable

import pytest
import torch

from megakernel_mamba.cuda import extension

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

ROUNDING = 1e-6

ROWS = [1, 255, 256, 257, 3352, 100_000]

Gemv = Callable[[torch.Tensor, torch.Tensor, torch.Tensor], None]


def gemv_in(v: torch.Tensor, W: torch.Tensor, out: torch.Tensor) -> None:
    extension().gemv_in(v, W, out)


def gemv_out_from_zero(v: torch.Tensor, W: torch.Tensor, out: torch.Tensor) -> None:
    out.zero_()
    extension().gemv_out(v, W, out)


BOTH = pytest.mark.parametrize("gemv", [gemv_in, gemv_out_from_zero])


def assert_gemv_close(W: torch.Tensor, v: torch.Tensor, out: torch.Tensor) -> None:
    allowed = ROUNDING * (W.abs() @ v.abs())
    assert ((out - W @ v).abs() <= allowed).all()


@BOTH
def test_gemv_small_integer_product_is_exact(gemv: Gemv) -> None:
    W = torch.tensor([[1.0, 2.0, 3.0, 0.0], [4.0, 5.0, 6.0, 1.0]]).cuda()
    v = torch.tensor([1.0, 0.0, 2.0, 3.0]).cuda()
    out = torch.empty(2).cuda()

    gemv(v, W, out)

    assert out.tolist() == [7.0, 19.0]


@BOTH
@pytest.mark.parametrize(
    ("rows", "cols"),
    [*((rows, 768) for rows in ROWS), (768, 1536), (5, 4), (7, 12)],
)
def test_gemv_matches_torch(
    gemv: Gemv, rows: int, cols: int, rng: torch.Generator
) -> None:
    W = torch.randn(rows, cols, generator=rng).cuda()
    v = torch.randn(cols, generator=rng).cuda()
    out = torch.empty(rows).cuda()

    gemv(v, W, out)

    assert_gemv_close(W, v, out)


@BOTH
@pytest.mark.parametrize("rows", ROWS)
def test_gemv_writes_only_its_outputs(
    gemv: Gemv, rows: int, rng: torch.Generator
) -> None:
    cols = 8
    W = torch.randn(rows, cols, generator=rng).cuda()
    v = torch.randn(cols, generator=rng).cuda()
    buffer = torch.full((rows + 512,), -7.0).cuda()

    gemv(v, W, buffer[:rows])

    assert (buffer[rows:] == -7.0).all()


@BOTH
def test_gemv_cancellation_is_within_scaled_rounding(gemv: Gemv) -> None:
    W = torch.tensor([[1e8, 1.0, -1e8, 0.0]]).cuda()
    v = torch.ones(4).cuda()
    out = torch.empty(1).cuda()

    gemv(v, W, out)

    assert out.item() in (0.0, 1.0)
    assert_gemv_close(W, v, out)


@BOTH
def test_gemv_leaves_inputs_unchanged(gemv: Gemv, rng: torch.Generator) -> None:
    W = torch.randn(5, 4, generator=rng).cuda()
    v = torch.randn(4, generator=rng).cuda()
    W_before, v_before = W.clone(), v.clone()

    gemv(v, W, torch.empty(5).cuda())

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


@BOTH
def test_gemv_rejects_columns_not_a_multiple_of_4(gemv: Gemv) -> None:
    W = torch.ones(2, 7).cuda()
    v = torch.ones(7).cuda()

    with pytest.raises(RuntimeError, match="multiple of 4"):
        gemv(v, W, torch.empty(2).cuda())
