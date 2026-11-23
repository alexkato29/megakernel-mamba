import pytest
import torch


@pytest.fixture
def rng() -> torch.Generator:
    """A CPU generator seeded the same way for every test.

    torch.randn draws that use this have mean 0 and standard deviation 1. Won't cover
    large magnitude nor edge case inputs.
    """
    return torch.Generator().manual_seed(256)
