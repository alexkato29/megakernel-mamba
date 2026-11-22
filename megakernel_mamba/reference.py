from typing import cast

import torch
from torch import nn
from torch.nn.functional import silu, softplus

_EPS = 1e-5  # This is taken directly from `mamba_ssm`


def rmsnorm(v: torch.Tensor) -> torch.Tensor:
    return v / torch.sqrt(torch.mean(v**2, dim=-1, keepdim=True) + _EPS)


class MambaBlock(nn.Module):
    input_norm: torch.Tensor
    a: torch.Tensor
    W_conv: torch.Tensor
    conv_biases: torch.Tensor
    dt_bias: torch.Tensor
    d: torch.Tensor
    rms_weight: torch.Tensor
    W_in: torch.Tensor
    W_out: torch.Tensor

    def __init__(
        self,
        input_norm: torch.Tensor,
        a_log: torch.Tensor,
        W_conv: torch.Tensor,
        conv_biases: torch.Tensor,
        d: torch.Tensor,
        dt_bias: torch.Tensor,
        rms_weight: torch.Tensor,
        W_in: torch.Tensor,
        W_out: torch.Tensor,
    ) -> None:
        """Stores one block's weights as buffers.

        Sizes are read from the weights: nheads from a_log, d_inner from W_out,
        d_state from W_conv. The tensors are kept without copying, except a_log.

        Args:
            input_norm: Scale of the norm on the block's input, shape (d_model,).
            a_log: Log of each head's decay rate, shape (nheads,). Kept as
                a = -exp(a_log).
            W_conv: Depthwise conv taps, oldest token first, shape
                (d_inner + 2 * d_state, 4).
            conv_biases: Conv bias per channel, shape (d_inner + 2 * d_state,).
            d: Each head's skip weight on x, shape (nheads,).
            dt_bias: Each head's bias on the step size, shape (nheads,).
            rms_weight: Scale of the gated norm, shape (d_inner,).
            W_in: Input projection, shape
                (2 * d_inner + 2 * d_state + nheads, d_model). Rows are ordered
                z, then x, b, c, then dt.
            W_out: Output projection, shape (d_model, d_inner).
        """
        super().__init__()

        self.nheads = a_log.shape[0]
        self.d_inner = W_out.shape[1]
        self.d_state = (W_conv.shape[0] - self.d_inner) // 2

        self.register_buffer("input_norm", input_norm)
        self.register_buffer("a", -torch.exp(a_log).view(self.nheads, 1, 1))
        self.register_buffer("W_conv", W_conv)
        self.register_buffer("conv_biases", conv_biases)
        self.register_buffer("dt_bias", dt_bias)
        self.register_buffer("d", d.view(self.nheads, 1))
        self.register_buffer("rms_weight", rms_weight)
        self.register_buffer("W_in", W_in)
        self.register_buffer("W_out", W_out)

    def _conv_step(
        self, xbc_t: torch.Tensor, XBC_hist: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor]:
        XBC_window = torch.concat([XBC_hist, xbc_t[..., None]], dim=-1)
        conv = (XBC_window * self.W_conv).sum(dim=-1)
        return silu(conv + self.conv_biases), XBC_window[..., 1:]

    def _update_state(
        self,
        x_t: torch.Tensor,
        dt_raw: torch.Tensor,
        b_t: torch.Tensor,
        H_prev: torch.Tensor,
        c_t: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor]:
        n = x_t.shape[0]
        dt_t = softplus(dt_raw + self.dt_bias)

        x_t = x_t.view(n, self.nheads, -1)
        dt_t = dt_t.view(n, self.nheads, 1, 1)
        H = H_prev.view(n, self.nheads, x_t.shape[2], -1)
        a_t = torch.exp(dt_t * self.a)

        H = a_t * H + dt_t * x_t.unsqueeze(-1) * b_t[:, None, None, :]
        y_t = (H * c_t[:, None, None, :]).sum(dim=-1) + self.d * x_t

        return y_t.flatten(1), H.view(H_prev.shape)

    def _gated_rmsnorm(self, y_t: torch.Tensor, z_t: torch.Tensor) -> torch.Tensor:
        g = y_t * silu(z_t)
        return rmsnorm(g) * self.rms_weight

    def step(
        self,
        u_t: torch.Tensor,
        XBC_hist: torch.Tensor,
        H: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Runs one token of each of N sequences through a Mamba-2 block.

        Args:
            u_t: Each sequence's vector entering the block, shape (N, d_model).
            XBC_hist: The conv inputs from the previous 3 tokens, oldest first,
                shape (N, d_inner + 2 * d_state, 3). These are the raw values
                out of W_in, before the conv.
            H: The SSM state after the previous token, shape
                (N, d_inner, d_state).

        Returns:
            A tuple of three tensors. Each sequence's block output, shape
            (N, d_model), which the caller adds to u_t to get the next block's
            input. The history with this token's conv input appended and the
            oldest dropped. The updated SSM state. All three are new tensors,
            u_t, XBC_hist and H are left unchanged.
        """
        u_t = rmsnorm(u_t) * self.input_norm
        v = u_t @ self.W_in.T
        z_t, xbc_t, dt_raw = torch.split(
            v, [self.d_inner, self.d_inner + 2 * self.d_state, self.nheads], dim=-1
        )
        xbc_t, XBC_hist = self._conv_step(xbc_t, XBC_hist)
        x_t, b_t, c_t = torch.split(
            xbc_t, [self.d_inner, self.d_state, self.d_state], dim=-1
        )
        y_t, H_new = self._update_state(x_t, dt_raw, b_t, H, c_t)
        y_normed = self._gated_rmsnorm(y_t, z_t)
        out_t = y_normed @ self.W_out.T
        return out_t, XBC_hist, H_new


class Mamba(nn.Module):
    final_norm_weight: torch.Tensor

    def __init__(
        self, final_norm_weight: torch.Tensor, blocks: list[MambaBlock]
    ) -> None:
        super().__init__()
        self.register_buffer("final_norm_weight", final_norm_weight)
        self.blocks = nn.ModuleList(blocks)

    def forward(
        self, u_t: torch.Tensor, XBC_hist: torch.Tensor, H: torch.Tensor
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        """Runs one token of each of N sequences through every block.

        Each block's output is added to the vector passed up to the next
        block. The final norm is applied once after the last block.

        Args:
            u_t: Each sequence's input vector, shape (N, d_model). Left
                unchanged.
            XBC_hist: Every block's conv inputs from the previous 3 tokens,
                shape (n_blocks, N, d_inner + 2 * d_state, 3). The block
                axis comes first.
            H: Every block's SSM state after the previous token, shape
                (n_blocks, N, d_inner, d_state).

        Returns:
            A tuple of three tensors. Each sequence's output vector after the
            final norm, shape (N, d_model). The updated histories and the
            updated SSM states, as new tensors with the same shapes as the
            arguments.
        """
        histories, states = [], []
        prev_out: torch.Tensor = u_t.clone()

        for idx, block in enumerate(self.blocks):
            block = cast(MambaBlock, block)
            residual, hist_b, h_b = block.step(prev_out, XBC_hist[idx], H[idx])
            prev_out += residual
            histories.append(hist_b)
            states.append(h_b)

        out = rmsnorm(prev_out) * self.final_norm_weight
        return (out, torch.stack(histories), torch.stack(states))


def mamba_from_state_dict(state_dict: dict[str, torch.Tensor]) -> Mamba:
    """Builds a Mamba from a mamba_ssm Mamba-2 checkpoint.

    Uses every block in the checkpoint. The embedding and the vocabulary
    head are ignored.

    Args:
        state_dict: The checkpoint's tensors under mamba_ssm's names, such as
            backbone.layers.0.mixer.in_proj.weight.

    Returns:
        The model, with its weights on the device and dtype of the
        checkpoint's tensors.
    """
    blocks = []
    while f"backbone.layers.{len(blocks)}.norm.weight" in state_dict:
        layer = f"backbone.layers.{len(blocks)}."
        blocks.append(
            MambaBlock(
                input_norm=state_dict[layer + "norm.weight"],
                a_log=state_dict[layer + "mixer.A_log"],
                W_conv=state_dict[layer + "mixer.conv1d.weight"].squeeze(1),
                conv_biases=state_dict[layer + "mixer.conv1d.bias"],
                d=state_dict[layer + "mixer.D"],
                dt_bias=state_dict[layer + "mixer.dt_bias"],
                rms_weight=state_dict[layer + "mixer.norm.weight"],
                W_in=state_dict[layer + "mixer.in_proj.weight"],
                W_out=state_dict[layer + "mixer.out_proj.weight"],
            )
        )
    return Mamba(state_dict["backbone.norm_f.weight"], blocks)
