import math

import torch

from megakernel_mamba.oracle import mamba_block

# 4 channels, 2 heads, d_state 3. Two tokens.
A = torch.tensor([-math.log(2), -math.log(4)])
D = torch.tensor([1.0, -2.0])
B = torch.tensor([1.0, 0.0, -1.0])
C = torch.tensor([1.0, 1.0, 0.0])
X = torch.tensor([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]])
DT = torch.tensor([[2.0, 0.5], [1.0, 2.0]])  # a = [0.25, 0.5], then [0.5, 0.0625]
H0 = torch.ones(4, 3)

Y1 = torch.tensor([3.5, 6.5, -3.5, -5.0])
H1 = torch.tensor(
    [
        [2.25, 0.25, -1.75],
        [4.25, 0.25, -3.75],
        [2.0, 0.5, -1.0],
        [2.5, 0.5, -1.5],
    ]
)
Y2 = torch.tensor([11.25, 14.25, 0.15625, 0.1875])
H2 = torch.tensor(
    [
        [6.125, 0.125, -5.875],
        [8.125, 0.125, -7.875],
        [14.125, 0.03125, -14.0625],
        [16.15625, 0.03125, -16.09375],
    ]
)


def test_mamba_block() -> None:
    y1, h1 = mamba_block(X[0], A, DT[0], B, H0, C, D)

    torch.testing.assert_close(y1, Y1)
    torch.testing.assert_close(h1, H1)


def test_multi_stage_mamba_block() -> None:
    _, h1 = mamba_block(X[0], A, DT[0], B, H0, C, D)
    y2, h2 = mamba_block(X[1], A, DT[1], B, h1, C, D)

    torch.testing.assert_close(y2, Y2)
    torch.testing.assert_close(h2, H2)
