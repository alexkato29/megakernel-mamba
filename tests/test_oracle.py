import math

import torch

from megakernel_mamba.oracle import gate_rmsnorm, mamba_block

# 4 channels, 2 heads, d_state 3. Two tokens.
A_LOG = torch.log(torch.tensor([math.log(2), math.log(4)]))  # A = [-ln 2, -ln 4]
D = torch.tensor([1.0, -2.0])
B = torch.tensor([1.0, 0.0, -1.0])
C = torch.tensor([1.0, 1.0, 0.0])
X = torch.tensor([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]])
DT = torch.tensor([[2.0, 0.5], [1.0, 2.0]])  # a = [0.25, 0.5], then [0.5, 0.0625]
DT_BIAS = torch.tensor([0.5, -1.0])
DT_RAW = torch.log(torch.expm1(DT)) - DT_BIAS  # softplus(DT_RAW + DT_BIAS) == DT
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
    y1, h1 = mamba_block(X[0], A_LOG, DT_RAW[0], DT_BIAS, B, H0, C, D)

    torch.testing.assert_close(y1, Y1)
    torch.testing.assert_close(h1, H1)


def test_multi_stage_mamba_block() -> None:
    _, h1 = mamba_block(X[0], A_LOG, DT_RAW[0], DT_BIAS, B, H0, C, D)
    y2, h2 = mamba_block(X[1], A_LOG, DT_RAW[1], DT_BIAS, B, h1, C, D)

    torch.testing.assert_close(y2, Y2)
    torch.testing.assert_close(h2, H2)


EPS = 1e-5


def test_gate_rmsnorm_hand_computed() -> None:
    y = torch.tensor([0.15, -0.2, 7.0, 9.0])
    z = torch.tensor([20.0, 20.0, 0.0, 0.0])
    weight = torch.tensor([10.0, 0.5, 3.0, 4.0])

    rms = math.sqrt((9 + 16 + 0 + 0) / 4 + EPS)  # 2.5, plus eps
    expected = torch.tensor([3 / rms * 10.0, -4 / rms * 0.5, 0.0, 0.0])

    torch.testing.assert_close(gate_rmsnorm(y, z, weight), expected)


def test_gate_rmsnorm_matches_scalar_math() -> None:
    y = [0.004, -0.002, 0.001, 0.003]
    z = [1.0, -1.0, 0.5, 2.0]
    weight = [1.0, 2.0, -1.0, 0.5]

    gated = [y_i * z_i / (1 + math.exp(-z_i)) for y_i, z_i in zip(y, z)]
    rms = math.sqrt(sum(g * g for g in gated) / len(gated) + EPS)
    expected = torch.tensor([g / rms * w for g, w in zip(gated, weight)])

    result = gate_rmsnorm(torch.tensor(y), torch.tensor(z), torch.tensor(weight))

    torch.testing.assert_close(result, expected, rtol=1e-5, atol=1e-8)
