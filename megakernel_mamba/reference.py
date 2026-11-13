import torch
from torch.nn.functional import silu, softplus


def conv_step(
    xbc_t: torch.Tensor, state: torch.Tensor, weight: torch.Tensor, bias: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    batch = torch.concat([state[..., 1:], xbc_t[..., None]], dim=-1)
    conv = (batch * weight).sum(dim=-1)
    return silu(conv + bias), batch

def mamba_block(
    x_t: torch.Tensor,
    A_log: torch.Tensor,
    dt_raw: torch.Tensor,
    dt_bias: torch.Tensor,
    b_t: torch.Tensor,
    h_prev: torch.Tensor,
    c_t: torch.Tensor,
    D: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:
    dt_t = softplus(dt_raw + dt_bias)
    A = -torch.exp(A_log)

    nheads = A.shape[0]

    x_t = x_t.view(nheads, -1)
    dt_t = dt_t.view(nheads, 1, 1)
    h = h_prev.view(nheads, x_t.shape[1], -1)
    a_t = torch.exp(dt_t * A.view(nheads, 1, 1))

    h = a_t * h + dt_t * x_t.unsqueeze(-1) * b_t
    y_t = h @ c_t + D.view(nheads, 1) * x_t

    return y_t.flatten(), h.view(h_prev.shape)

def gate_rmsnorm(
    y_t: torch.Tensor, z_t: torch.Tensor, weight: torch.Tensor
) -> torch.Tensor:
    g = y_t * silu(z_t)
    return g / torch.sqrt(torch.mean(torch.pow(g, 2)) + 1e-5) * weight
