import math

import torch
from torch.nn.functional import silu

from megakernel_mamba.reference import MambaBlock

A_LOG = torch.log(torch.tensor([math.log(2), math.log(4)]))
D = torch.tensor([1.0, -2.0])
B = torch.tensor([1.0, 0.0, -1.0])
C = torch.tensor([1.0, 1.0, 0.0])
X = torch.tensor([[1.0, 2.0, 3.0, 4.0], [5.0, 6.0, 7.0, 8.0]])
DT = torch.tensor([[2.0, 0.5], [1.0, 2.0]])
DT_BIAS = torch.tensor([0.5, -1.0])
DT_RAW = torch.log(torch.expm1(DT)) - DT_BIAS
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

EPS = 1e-5


CONV_WEIGHTS = torch.zeros(1, 4)
CONV_BIASES = torch.zeros(1)
RMS_WEIGHT = torch.ones(4)


def make_block(
    conv_weights: torch.Tensor = CONV_WEIGHTS,
    conv_biases: torch.Tensor = CONV_BIASES,
    rms_weight: torch.Tensor = RMS_WEIGHT,
) -> MambaBlock:
    return MambaBlock(
        A_LOG,
        conv_weights,
        conv_biases,
        D,
        DT_BIAS,
        rms_weight,
        W_in=torch.zeros(16, 2),
        W_out=torch.zeros(2, 4),
    )


def test_update_state() -> None:
    block = make_block()

    y1, h1 = block._update_state(X[:1], DT_RAW[:1], B[None], H0[None], C[None])

    torch.testing.assert_close(y1, Y1[None])
    torch.testing.assert_close(h1, H1[None])


def test_update_state_two_tokens() -> None:
    block = make_block()

    _, h1 = block._update_state(X[:1], DT_RAW[:1], B[None], H0[None], C[None])
    y2, h2 = block._update_state(X[1:], DT_RAW[1:], B[None], h1, C[None])

    torch.testing.assert_close(y2, Y2[None])
    torch.testing.assert_close(h2, H2[None])


def test_gate_rmsnorm_hand_computed() -> None:
    y = torch.tensor([0.15, -0.2, 7.0, 9.0])
    z = torch.tensor([20.0, 20.0, 0.0, 0.0])
    block = make_block(rms_weight=torch.tensor([10.0, 0.5, 3.0, 4.0]))

    rms = math.sqrt((9 + 16 + 0 + 0) / 4 + EPS)
    expected = torch.tensor([3 / rms * 10.0, -4 / rms * 0.5, 0.0, 0.0])

    torch.testing.assert_close(block._gated_rmsnorm(y, z), expected)


def test_gate_rmsnorm_matches_scalar_math() -> None:
    y = [0.004, -0.002, 0.001, 0.003]
    z = [1.0, -1.0, 0.5, 2.0]
    weight = [1.0, 2.0, -1.0, 0.5]
    block = make_block(rms_weight=torch.tensor(weight))

    gated = [y_i * z_i / (1 + math.exp(-z_i)) for y_i, z_i in zip(y, z)]
    rms = math.sqrt(sum(g * g for g in gated) / len(gated) + EPS)
    expected = torch.tensor([g / rms * w for g, w in zip(gated, weight)])

    result = block._gated_rmsnorm(torch.tensor(y), torch.tensor(z))

    torch.testing.assert_close(result, expected, rtol=1e-5, atol=1e-8)


def test_conv_step_ordering_and_depthwise() -> None:
    history = torch.tensor(
        [
            [2.0, 3.0, 4.0],
            [3.0, 2.0, 1.0],
            [1.0, 1.0, 1.0],
        ]
    )
    xbc_t = torch.tensor([5.0, 7.0, 2.0])
    block = make_block(
        conv_weights=torch.tensor(
            [
                [1000.0, 100.0, 10.0, 1.0],
                [1.0, 10.0, 100.0, 1000.0],
                [-1.0, -1.0, -1.0, -1.0],
            ]
        ),
        conv_biases=torch.tensor([0.5, 0.25, 4.0]),
    )

    out, new_history = block._conv_step(xbc_t, history)

    expected_out = silu(torch.tensor([2345.5, 7123.25, -1.0]))
    expected_history = torch.tensor(
        [
            [3.0, 4.0, 5.0],
            [2.0, 1.0, 7.0],
            [1.0, 1.0, 2.0],
        ]
    )
    torch.testing.assert_close(out, expected_out)
    torch.testing.assert_close(new_history, expected_history)


def test_conv_step_from_zero_state() -> None:
    history = torch.zeros(1, 3)
    block = make_block(conv_weights=torch.tensor([[1000.0, 100.0, 10.0, 1.0]]))

    outs = []
    for token in [1.0, 2.0, 3.0, 4.0, 5.0]:
        out, history = block._conv_step(torch.tensor([token]), history)
        outs.append(out)

    expected = silu(torch.tensor([1.0, 12.0, 123.0, 1234.0, 2345.0]))
    torch.testing.assert_close(torch.cat(outs), expected)
    torch.testing.assert_close(history, torch.tensor([[3.0, 4.0, 5.0]]))


def pattern(shape: tuple[int, ...], freq: float) -> torch.Tensor:
    return torch.sin(torch.arange(math.prod(shape)) * freq + 0.3).view(shape)


D_MODEL, D_INNER, D_STATE, NHEADS = 2, 4, 3, 2
CONV_DIM = D_INNER + 2 * D_STATE


def make_pattern_block() -> MambaBlock:
    return MambaBlock(
        a_log=pattern((NHEADS,), 1.3),
        W_conv=pattern((CONV_DIM, 4), 0.9),
        conv_biases=pattern((CONV_DIM,), 1.1),
        d=pattern((NHEADS,), 1.9),
        dt_bias=pattern((NHEADS,), 1.7),
        rms_weight=pattern((D_INNER,), 2.3),
        W_in=pattern((2 * D_INNER + 2 * D_STATE + NHEADS, D_MODEL), 0.7),
        W_out=pattern((D_MODEL, D_INNER), 0.5),
    )


def test_step_matches_reference_values() -> None:
    block = make_pattern_block()
    u = pattern((2, D_MODEL), 2.9)
    history = torch.zeros(1, CONV_DIM, 3)
    h = torch.zeros(1, D_INNER, D_STATE)

    out1, history, h = block.step(u[:1], history, h)
    out2, history, h = block.step(u[1:], history, h)

    expected_out1 = torch.tensor([[0.98353288, -0.50336299]])
    expected_out2 = torch.tensor([[2.23379202, -0.6472685]])
    expected_h = torch.tensor(
        [
            [
                [-0.03946223, -0.01604017, 0.02985626],
                [-0.22316542, -0.08794931, 0.16523452],
                [-0.14210343, -0.04605918, 0.09222034],
                [0.07430831, 0.02438715, -0.04861827],
            ]
        ]
    )
    torch.testing.assert_close(out1, expected_out1, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(out2, expected_out2, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(h, expected_h, rtol=1e-4, atol=1e-5)


def test_step_two_sequences() -> None:
    block = make_pattern_block()
    u = torch.stack([pattern((2, D_MODEL), 2.9), pattern((2, D_MODEL), 3.7)])
    history = torch.zeros(2, CONV_DIM, 3)
    h = torch.zeros(2, D_INNER, D_STATE)

    out1, history, h = block.step(u[:, 0], history, h)
    out2, history, h = block.step(u[:, 1], history, h)

    expected_out1 = torch.tensor(
        [
            [0.98353288, -0.50336299],
            [-1.76798543, 0.09693004],
        ]
    )
    expected_out2 = torch.tensor(
        [
            [2.23379202, -0.6472685],
            [-1.14414076, 0.47389918],
        ]
    )
    expected_h = torch.tensor(
        [
            [
                [-0.03946223, -0.01604017, 0.02985626],
                [-0.22316542, -0.08794931, 0.16523452],
                [-0.14210343, -0.04605918, 0.09222034],
                [0.07430831, 0.02438715, -0.04861827],
            ],
            [
                [-0.00053264, 0.00322676, -0.00175864],
                [-0.17556487, -0.24977523, 0.34953106],
                [-0.03176251, -0.04771029, 0.06502007],
                [-0.00145756, -0.00213488, 0.00294516],
            ],
        ]
    )
    torch.testing.assert_close(out1, expected_out1, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(out2, expected_out2, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(h, expected_h, rtol=1e-4, atol=1e-5)
