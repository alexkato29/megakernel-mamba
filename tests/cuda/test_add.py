import pytest
import torch

from megakernel_mamba.cuda import extension

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

SIZES = [1, 255, 256, 257, 768, 100_000]


@pytest.mark.parametrize("size", SIZES)
def test_add_matches_torch(size: int, rng: torch.Generator) -> None:
    x, y = torch.randn(2, size, generator=rng).cuda()
    out = torch.empty(size).cuda()

    extension().add(x, y, out)

    assert torch.equal(out, x + y)


@pytest.mark.parametrize("size", SIZES)
def test_add_writes_only_its_elements(size: int, rng: torch.Generator) -> None:
    x, y = torch.randn(2, size, generator=rng).cuda()
    buffer = torch.full((size + 512,), -7.0).cuda()

    extension().add(x, y, buffer[:size])

    assert (buffer[size:] == -7.0).all()


def test_add_allows_out_to_be_x(rng: torch.Generator) -> None:
    x, y = torch.randn(2, 768, generator=rng).cuda()
    expected = x + y

    extension().add(x, y, x)

    assert torch.equal(x, expected)


def test_add_allows_out_to_be_y(rng: torch.Generator) -> None:
    x, y = torch.randn(2, 768, generator=rng).cuda()
    expected = x + y

    extension().add(x, y, y)

    assert torch.equal(y, expected)
