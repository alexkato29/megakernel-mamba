import torch

from megakernel_mamba.oracle import single_block


def test_oracle() -> None:
    x = torch.tensor([1, 2, 3, 4])
    B = torch.tensor([1, 0, -1])
    a = torch.tensor([0.5, 0.9])
    h = torch.ones(4, 3)
    c = torch.Tensor([1, 1, 0])

    y = single_block(x, a, B, h, c)
    expected = torch.Tensor([2.0, 3.0, 4.8, 5.8])
    torch.testing.assert_close(y, expected)
