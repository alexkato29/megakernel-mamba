import pytest
import torch

from megakernel_mamba.cuda import extension

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

ROUNDING = 1e-6

ROWS = [1, 255, 256, 257, 3352, 100_000]


def assert_gemv_close(W: torch.Tensor, v: torch.Tensor, out: torch.Tensor) -> None:
    allowed = ROUNDING * (W.abs() @ v.abs())
    assert ((out - W @ v).abs() <= allowed).all()


def test_gemv_small_integer_product_is_exact() -> None:
    W = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]).cuda()
    v = torch.tensor([1.0, 0.0, 2.0]).cuda()
    out = torch.empty(2).cuda()

    extension().gemv(v, W, out)

    assert out.tolist() == [7.0, 16.0]


@pytest.mark.parametrize(
    ("rows", "cols"),
    [*((rows, 768) for rows in ROWS), (768, 1536), (5, 1), (7, 13)],
)
def test_gemv_matches_torch(rows: int, cols: int, rng: torch.Generator) -> None:
    W = torch.randn(rows, cols, generator=rng).cuda()
    v = torch.randn(cols, generator=rng).cuda()
    out = torch.empty(rows).cuda()

    extension().gemv(v, W, out)

    assert_gemv_close(W, v, out)


@pytest.mark.parametrize("rows", ROWS)
def test_gemv_writes_only_its_outputs(rows: int, rng: torch.Generator) -> None:
    cols = 7
    W = torch.randn(rows, cols, generator=rng).cuda()
    v = torch.randn(cols, generator=rng).cuda()
    buffer = torch.full((rows + 512,), -7.0).cuda()

    extension().gemv(v, W, buffer[:rows])

    assert (buffer[rows:] == -7.0).all()


def test_gemv_cancellation_is_within_scaled_rounding() -> None:
    W = torch.tensor([[1e8, 1.0, -1e8]]).cuda()
    v = torch.ones(3).cuda()
    out = torch.empty(1).cuda()

    extension().gemv(v, W, out)

    assert out.item() in (0.0, 1.0)
    assert_gemv_close(W, v, out)


def test_gemv_leaves_inputs_unchanged(rng: torch.Generator) -> None:
    W = torch.randn(5, 3, generator=rng).cuda()
    v = torch.randn(3, generator=rng).cuda()
    W_before, v_before = W.clone(), v.clone()

    extension().gemv(v, W, torch.empty(5).cuda())

    assert torch.equal(W, W_before)
    assert torch.equal(v, v_before)
