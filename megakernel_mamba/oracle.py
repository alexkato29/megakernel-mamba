import torch


def mamba_block(
    x_t: torch.Tensor,
    A: torch.Tensor,
    dt_t: torch.Tensor,
    b_t: torch.Tensor,
    h_prev: torch.Tensor,
    c_t: torch.Tensor,
    D: torch.Tensor
) -> tuple[torch.Tensor, torch.Tensor]:

    nheads = A.shape[0]

    x_t = x_t.view(nheads, -1)
    dt_t = dt_t.view(nheads, 1, 1)
    h = h_prev.view(nheads, x_t.shape[1], -1)
    a_t = torch.exp(dt_t * A.view(nheads, 1, 1))

    h = a_t * h + dt_t * x_t.unsqueeze(-1) * b_t
    y_t = h @ c_t + D.view(nheads, 1) * x_t

    return y_t.flatten(), h.view(h_prev.shape)
