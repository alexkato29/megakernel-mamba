import pytest
import torch

from megakernel_mamba.cuda import extension

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")


def test_add_matches_torch_and_writes_only_its_elements() -> None:
    size = 777
    torch.manual_seed(0)
    x, y = torch.randn(2, size, device="cuda")
    out = torch.full((size + 512,), -7.0).cuda()
    extension().add(x, y, out[:size])
    assert torch.equal(out[:size], x + y)
    assert (out[size:] == -7.0).all()


def test_add_in_place() -> None:
    torch.manual_seed(0)
    x, y = torch.randn(2, 777, device="cuda")
    expected = x + y
    extension().add(x, y, x)
    assert torch.equal(x, expected)
