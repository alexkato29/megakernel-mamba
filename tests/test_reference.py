import math

import torch
from torch.nn.functional import silu

from megakernel_mamba.reference import Mamba, MambaBlock, mamba_from_state_dict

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
        torch.ones(2),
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


def make_pattern_block(
    offset: float = 0.0, W_out: torch.Tensor | None = None
) -> MambaBlock:
    return MambaBlock(
        input_norm=pattern((D_MODEL,), 3.1 + offset),
        a_log=pattern((NHEADS,), 1.3 + offset),
        W_conv=pattern((CONV_DIM, 4), 0.9 + offset),
        conv_biases=pattern((CONV_DIM,), 1.1 + offset),
        d=pattern((NHEADS,), 1.9 + offset),
        dt_bias=pattern((NHEADS,), 1.7 + offset),
        rms_weight=pattern((D_INNER,), 2.3 + offset),
        W_in=pattern((2 * D_INNER + 2 * D_STATE + NHEADS, D_MODEL), 0.7 + offset),
        W_out=pattern((D_MODEL, D_INNER), 0.5 + offset) if W_out is None else W_out,
    )


def test_step_matches_reference_values() -> None:
    block = make_pattern_block()
    u = pattern((2, D_MODEL), 2.9)
    history = torch.zeros(1, CONV_DIM, 3)
    h = torch.zeros(1, D_INNER, D_STATE)

    out1, history, h = block.step(u[:1], history, h)
    out2, history, h = block.step(u[1:], history, h)

    expected_out1 = torch.tensor([[1.76352484, -0.60609033]])
    expected_out2 = torch.tensor([[-1.63819513, 0.68680759]])
    expected_h = torch.tensor(
        [
            [
                [-0.03248979, -0.02191339, 0.02701151],
                [-0.15406499, -0.10222323, 0.13047989],
                [-0.15481307, -0.11748290, 0.11020005],
                [0.02404425, 0.01780508, -0.01774056],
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
            [1.76352484, -0.60609033],
            [2.38093357, -0.84762543],
        ]
    )
    expected_out2 = torch.tensor(
        [
            [-1.63819513, 0.68680759],
            [2.14492366, -0.61493941],
        ]
    )
    expected_h = torch.tensor(
        [
            [
                [-0.03248979, -0.02191339, 0.02701151],
                [-0.15406499, -0.10222323, 0.13047989],
                [-0.15481307, -0.11748290, 0.11020005],
                [0.02404425, 0.01780508, -0.01774056],
            ],
            [
                [-0.05056422, 0.01076594, 0.00715437],
                [-0.18101544, 0.02948148, 0.03913718],
                [-0.07379086, 0.02400427, -0.00193994],
                [0.06876869, -0.02262919, 0.00219403],
            ],
        ]
    )
    torch.testing.assert_close(out1, expected_out1, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(out2, expected_out2, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(h, expected_h, rtol=1e-4, atol=1e-5)


def test_step_small_and_zero_input() -> None:
    block = make_pattern_block()
    u = torch.stack([1e-3 * pattern((D_MODEL,), 2.9), torch.zeros(D_MODEL)])
    history = torch.zeros(2, CONV_DIM, 3)
    h = torch.zeros(2, D_INNER, D_STATE)

    out, history, h = block.step(u, history, h)

    expected_out = torch.tensor(
        [
            [0.35636473, -0.16119262],
            [0.0, 0.0],
        ]
    )
    expected_h = torch.tensor(
        [
            [
                [-0.03908971, -0.02580466, 0.05252887],
                [-0.16821805, -0.11104739, 0.22605194],
                [-0.12657135, -0.08355475, 0.17008697],
                [0.06018929, 0.03973333, -0.08088256],
            ],
            [
                [-0.03881353, -0.02587524, 0.05348757],
                [-0.16438285, -0.10958667, 0.22653028],
                [-0.12959681, -0.08639639, 0.17859286],
                [0.05808318, 0.03872145, -0.08004242],
            ],
        ]
    )
    torch.testing.assert_close(out, expected_out, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(h, expected_h, rtol=1e-4, atol=1e-5)


def test_model_dead_blocks_leave_input_for_final_norm() -> None:
    dead = torch.zeros(D_MODEL, D_INNER)
    blocks = [make_pattern_block(W_out=dead), make_pattern_block(0.4, dead)]
    model = Mamba(torch.tensor([10.0, 0.5]), blocks)
    u = torch.tensor([[3.0, 4.0], [6.0, 8.0], [0.0, -2.0]])
    history = torch.zeros(2, 3, CONV_DIM, 3)
    h = torch.zeros(2, 3, D_INNER, D_STATE)

    out, history, h = model(u, history, h)

    rms = [math.sqrt(12.5 + EPS), math.sqrt(50 + EPS), math.sqrt(2 + EPS)]
    expected = torch.tensor(
        [
            [3 / rms[0] * 10.0, 4 / rms[0] * 0.5],
            [6 / rms[1] * 10.0, 8 / rms[1] * 0.5],
            [0.0, -2 / rms[2] * 0.5],
        ]
    )
    torch.testing.assert_close(out, expected)
    assert history.shape == (2, 3, CONV_DIM, 3)
    assert h.shape == (2, 3, D_INNER, D_STATE)


def test_model_two_blocks_three_sequences() -> None:
    blocks = [make_pattern_block(), make_pattern_block(0.4)]
    model = Mamba(pattern((D_MODEL,), 4.3), blocks)
    u = torch.stack([pattern((2, D_MODEL), freq) for freq in [2.9, 3.7, 5.3]])
    u0 = u.clone()
    history0 = torch.zeros(2, 3, CONV_DIM, 3)
    h0 = torch.zeros(2, 3, D_INNER, D_STATE)

    out1, history, h = model(u[:, 0], history0, h0)
    out2, history, h = model(u[:, 1], history, h)

    expected_out1 = torch.tensor(
        [
            [0.34986835, 0.76865696],
            [0.32053646, 0.90175922],
            [0.32675905, 0.87614419],
        ]
    )
    expected_out2 = torch.tensor(
        [
            [-0.29607339, -0.99182272],
            [0.35007787, 0.76757962],
            [-0.34251208, -0.80522870],
        ]
    )
    expected_h = torch.tensor(
        [
            [
                [
                    [-0.03248979, -0.02191339, 0.02701151],
                    [-0.15406499, -0.10222323, 0.13047989],
                    [-0.15481307, -0.11748290, 0.11020005],
                    [0.02404425, 0.01780508, -0.01774056],
                ],
                [
                    [-0.05056422, 0.01076594, 0.00715437],
                    [-0.18101544, 0.02948148, 0.03913718],
                    [-0.07379086, 0.02400427, -0.00193994],
                    [0.06876869, -0.02262919, 0.00219403],
                ],
                [
                    [-0.05997536, -0.01576653, 0.04666672],
                    [-0.17683924, -0.05052373, 0.14614761],
                    [-0.16532001, -0.03856361, 0.11826255],
                    [0.06048378, 0.01437789, -0.04383738],
                ],
            ],
            [
                [
                    [0.00826775, 0.06156803, 0.00905934],
                    [0.04760566, 0.33852117, 0.00867478],
                    [-0.01936811, -0.12457637, 0.03223926],
                    [-0.02818004, -0.19141382, 0.01927323],
                ],
                [
                    [0.03434893, 0.02072863, 0.05573779],
                    [0.05648256, 0.04802647, 0.11110716],
                    [0.13244467, 0.01417504, 0.12316600],
                    [-0.05925091, -0.00788484, -0.05725372],
                ],
                [
                    [0.02929302, 0.18192949, 0.00757776],
                    [0.04433633, 0.28187787, 0.03639277],
                    [0.00414433, 0.02878838, 0.01272981],
                    [-0.02615343, -0.16085990, -0.00076103],
                ],
            ],
        ]
    )
    torch.testing.assert_close(out1, expected_out1, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(out2, expected_out2, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(h, expected_h, rtol=1e-4, atol=1e-5)
    torch.testing.assert_close(history0, torch.zeros(2, 3, CONV_DIM, 3))
    torch.testing.assert_close(h0, torch.zeros(2, 3, D_INNER, D_STATE))
    torch.testing.assert_close(u, u0)


def test_mamba_from_state_dict_matches_direct_construction() -> None:
    state_dict = {"backbone.norm_f.weight": pattern((D_MODEL,), 4.3)}
    for i, offset in enumerate([0.0, 0.4]):
        layer = f"backbone.layers.{i}."
        state_dict |= {
            layer + "norm.weight": pattern((D_MODEL,), 3.1 + offset),
            layer + "mixer.A_log": pattern((NHEADS,), 1.3 + offset),
            layer + "mixer.conv1d.weight": pattern((CONV_DIM, 1, 4), 0.9 + offset),
            layer + "mixer.conv1d.bias": pattern((CONV_DIM,), 1.1 + offset),
            layer + "mixer.D": pattern((NHEADS,), 1.9 + offset),
            layer + "mixer.dt_bias": pattern((NHEADS,), 1.7 + offset),
            layer + "mixer.norm.weight": pattern((D_INNER,), 2.3 + offset),
            layer + "mixer.in_proj.weight": pattern(
                (2 * D_INNER + 2 * D_STATE + NHEADS, D_MODEL), 0.7 + offset
            ),
            layer + "mixer.out_proj.weight": pattern((D_MODEL, D_INNER), 0.5 + offset),
        }
    direct = Mamba(pattern((D_MODEL,), 4.3), [make_pattern_block(), make_pattern_block(0.4)])
    u = pattern((3, D_MODEL), 2.9)
    history = torch.zeros(2, 3, CONV_DIM, 3)
    h = torch.zeros(2, 3, D_INNER, D_STATE)

    loaded = mamba_from_state_dict(state_dict)

    assert len(loaded.blocks) == 2
    for got, expected in zip(loaded(u, history, h), direct(u, history, h)):
        torch.testing.assert_close(got, expected)
