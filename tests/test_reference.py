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
RTOL = 1e-5
ATOL = 1e-8
BATCH_ATOL = 1e-6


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


def test_update_state_matches_hand_computed_values() -> None:
    block = make_block()

    y1, h1 = block._update_state(X[:1], DT_RAW[:1], B[None], H0[None], C[None])

    torch.testing.assert_close(y1, Y1[None], rtol=RTOL, atol=ATOL)
    torch.testing.assert_close(h1, H1[None], rtol=RTOL, atol=ATOL)


def test_update_state_carries_state_to_second_token() -> None:
    block = make_block()

    _, h1 = block._update_state(X[:1], DT_RAW[:1], B[None], H0[None], C[None])
    y2, h2 = block._update_state(X[1:], DT_RAW[1:], B[None], h1, C[None])

    torch.testing.assert_close(y2, Y2[None], rtol=RTOL, atol=ATOL)
    torch.testing.assert_close(h2, H2[None], rtol=RTOL, atol=ATOL)


def test_gated_rmsnorm_matches_hand_computed_values() -> None:
    y = torch.tensor([0.15, -0.2, 7.0, 9.0])
    z = torch.tensor([20.0, 20.0, 0.0, 0.0])
    block = make_block(rms_weight=torch.tensor([10.0, 0.5, 3.0, 4.0]))

    rms = math.sqrt((9 + 16 + 0 + 0) / 4 + EPS)
    expected = torch.tensor([3 / rms * 10.0, -4 / rms * 0.5, 0.0, 0.0])

    result = block._gated_rmsnorm(y, z)

    torch.testing.assert_close(result, expected, rtol=RTOL, atol=ATOL)


def test_gated_rmsnorm_matches_scalar_math() -> None:
    y = [0.004, -0.002, 0.001, 0.003]
    z = [1.0, -1.0, 0.5, 2.0]
    weight = [1.0, 2.0, -1.0, 0.5]
    block = make_block(rms_weight=torch.tensor(weight))

    gated = [y_i * z_i / (1 + math.exp(-z_i)) for y_i, z_i in zip(y, z, strict=True)]
    rms = math.sqrt(sum(g * g for g in gated) / len(gated) + EPS)
    expected = torch.tensor([g / rms * w for g, w in zip(gated, weight, strict=True)])

    result = block._gated_rmsnorm(torch.tensor(y), torch.tensor(z))

    torch.testing.assert_close(result, expected, rtol=RTOL, atol=ATOL)


def test_conv_step_weights_oldest_first_per_channel() -> None:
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
    torch.testing.assert_close(out, expected_out, rtol=RTOL, atol=ATOL)
    assert torch.equal(new_history, expected_history)


def test_conv_step_fills_history_from_zeros() -> None:
    history = torch.zeros(1, 3)
    block = make_block(conv_weights=torch.tensor([[1000.0, 100.0, 10.0, 1.0]]))

    outs = []
    for token in [1.0, 2.0, 3.0, 4.0, 5.0]:
        out, history = block._conv_step(torch.tensor([token]), history)
        outs.append(out)

    expected = silu(torch.tensor([1.0, 12.0, 123.0, 1234.0, 2345.0]))
    torch.testing.assert_close(torch.cat(outs), expected, rtol=RTOL, atol=ATOL)
    assert torch.equal(history, torch.tensor([[3.0, 4.0, 5.0]]))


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
    torch.testing.assert_close(out, expected, rtol=RTOL, atol=ATOL)
    assert history.shape == (2, 3, CONV_DIM, 3)
    assert h.shape == (2, 3, D_INNER, D_STATE)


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
    direct = Mamba(
        pattern((D_MODEL,), 4.3), [make_pattern_block(), make_pattern_block(0.4)]
    )
    u = pattern((3, D_MODEL), 2.9)
    history = torch.zeros(2, 3, CONV_DIM, 3)
    h = torch.zeros(2, 3, D_INNER, D_STATE)

    loaded = mamba_from_state_dict(state_dict)

    assert len(loaded.blocks) == 2
    for got, expected in zip(loaded(u, history, h), direct(u, history, h), strict=True):
        assert torch.equal(got, expected)


def make_model() -> Mamba:
    return Mamba(
        pattern((D_MODEL,), 4.3), [make_pattern_block(), make_pattern_block(0.4)]
    )


def random_inputs(
    rng: torch.Generator, *leading: int
) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
    u = torch.randn(leading[-1], D_MODEL, generator=rng)
    history = torch.randn(*leading, CONV_DIM, 3, generator=rng)
    h = torch.randn(*leading, D_INNER, D_STATE, generator=rng)
    return u, history, h


def test_step_zero_input_gives_zero_output(rng: torch.Generator) -> None:
    block = make_pattern_block()
    _, history, h = random_inputs(rng, 1)

    out, _, _ = block.step(torch.zeros(1, D_MODEL), history, h)

    assert torch.equal(out, torch.zeros(1, D_MODEL))


def test_step_sequences_in_a_batch_do_not_affect_each_other(
    rng: torch.Generator,
) -> None:
    block = make_pattern_block()
    u, history, h = random_inputs(rng, 3)

    batched = block.step(u, history, h)

    for n in range(3):
        alone = block.step(u[n : n + 1], history[n : n + 1], h[n : n + 1])
        for got, expected in zip(batched, alone, strict=True):
            torch.testing.assert_close(
                got[n : n + 1], expected, rtol=RTOL, atol=BATCH_ATOL
            )


def test_step_leaves_arguments_unchanged(rng: torch.Generator) -> None:
    block = make_pattern_block()
    u, history, h = random_inputs(rng, 3)
    before = u.clone(), history.clone(), h.clone()

    block.step(u, history, h)

    for after, original in zip((u, history, h), before, strict=True):
        assert torch.equal(after, original)


def test_model_sequences_in_a_batch_do_not_affect_each_other(
    rng: torch.Generator,
) -> None:
    model = make_model()
    u, history, h = random_inputs(rng, 2, 3)

    out, new_history, new_h = model(u, history, h)

    for n in range(3):
        alone = model(u[n : n + 1], history[:, n : n + 1], h[:, n : n + 1])
        batched = out[n : n + 1], new_history[:, n : n + 1], new_h[:, n : n + 1]
        for got, expected in zip(batched, alone, strict=True):
            torch.testing.assert_close(got, expected, rtol=RTOL, atol=BATCH_ATOL)


def test_model_leaves_arguments_unchanged(rng: torch.Generator) -> None:
    model = make_model()
    u, history, h = random_inputs(rng, 2, 3)
    before = u.clone(), history.clone(), h.clone()

    model(u, history, h)

    for after, original in zip((u, history, h), before, strict=True):
        assert torch.equal(after, original)
