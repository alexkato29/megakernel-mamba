import torch
from torch.nn.functional import silu

from megakernel_mamba.reference import conv_step


def test_conv_step_ordering_and_depthwise() -> None:
    conv_state = torch.tensor(
        [
            [1.0, 2.0, 3.0, 4.0],
            [4.0, 3.0, 2.0, 1.0],
            [1.0, 1.0, 1.0, 1.0],
        ]
    )
    xbc_t = torch.tensor([5.0, 7.0, 2.0])
    weight = torch.tensor(
        [
            [1000.0, 100.0, 10.0, 1.0],
            [1.0, 10.0, 100.0, 1000.0],
            [-1.0, -1.0, -1.0, -1.0],
        ]
    )
    bias = torch.tensor([0.5, 0.25, 4.0])

    out, new_state = conv_step(xbc_t, conv_state, weight, bias)

    expected_out = silu(torch.tensor([2345.5, 7123.25, -1.0]))
    expected_state = torch.tensor(
        [
            [2.0, 3.0, 4.0, 5.0],
            [3.0, 2.0, 1.0, 7.0],
            [1.0, 1.0, 1.0, 2.0],
        ]
    )
    torch.testing.assert_close(out, expected_out)
    torch.testing.assert_close(new_state, expected_state)


def test_conv_step_from_zero_state() -> None:
    conv_state = torch.zeros(1, 4)
    weight = torch.tensor([[1000.0, 100.0, 10.0, 1.0]])
    bias = torch.zeros(1)

    outs = []
    for token in [1.0, 2.0, 3.0, 4.0, 5.0]:
        out, conv_state = conv_step(torch.tensor([token]), conv_state, weight, bias)
        outs.append(out)

    expected = silu(torch.tensor([1.0, 12.0, 123.0, 1234.0, 2345.0]))
    torch.testing.assert_close(torch.cat(outs), expected)
    torch.testing.assert_close(conv_state, torch.tensor([[2.0, 3.0, 4.0, 5.0]]))
