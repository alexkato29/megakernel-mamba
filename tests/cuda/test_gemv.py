import pytest
import torch

from megakernel_mamba.cuda import extension

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

ROUNDING = 1e-6


def random(*shape: int) -> torch.Tensor:
    generator = torch.Generator().manual_seed(sum(shape))
    return torch.randn(*shape, generator=generator).cuda()


def assert_gemv_close(W: torch.Tensor, v: torch.Tensor, out: torch.Tensor) -> None:
    allowed = ROUNDING * (W.abs() @ v.abs())
    assert ((out - W @ v).abs() <= allowed).all()


def test_gemv_hand_table() -> None:
    W = torch.tensor([[1.0, 2.0, 3.0], [4.0, 5.0, 6.0]]).cuda()
    v = torch.tensor([1.0, 0.0, 2.0]).cuda()
    out = torch.empty(2).cuda()
    extension().gemv(v, W, out)
    assert out.tolist() == [7.0, 16.0]


@pytest.mark.parametrize(("rows", "cols"), [(3352, 768), (768, 1536)])
def test_gemv_real_sizes(rows: int, cols: int) -> None:
    W = random(rows, cols)
    v = random(cols)
    out = torch.empty(rows).cuda()
    extension().gemv(v, W, out)
    assert_gemv_close(W, v, out)


def test_gemv_writes_only_its_outputs() -> None:
    rows, cols = 3352, 768
    buffer = torch.full((rows + 512,), -7.0).cuda()
    extension().gemv(random(cols), random(rows, cols), buffer[:rows])
    assert (buffer[rows:] == -7.0).all()


def test_gemv_cancellation_is_within_scaled_rounding() -> None:
    W = torch.tensor([[1e8, 1.0, -1e8]]).cuda()
    v = torch.ones(3).cuda()
    out = torch.empty(1).cuda()
    extension().gemv(v, W, out)
    assert out.item() in (0.0, 1.0)
    assert_gemv_close(W, v, out)


def test_gemv_leaves_inputs_unchanged() -> None:
    W = random(5, 3)
    v = random(3)
    W_before, v_before = W.clone(), v.clone()
    extension().gemv(v, W, torch.empty(5).cuda())
    assert torch.equal(W, W_before)
    assert torch.equal(v, v_before)
