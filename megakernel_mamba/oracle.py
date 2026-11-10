import torch


def single_block(
    x_t: torch.Tensor,
    a_t: torch.Tensor,
    b_t: torch.Tensor,
    h_prev: torch.Tensor,
    c_t: torch.Tensor
) -> torch.Tensor:

    nheads = a_t.shape[0]
    headdim = h_prev.shape[0] // nheads

    h_prev = h_prev.view(nheads, headdim, -1)
    a_t = a_t.view(nheads, 1, 1)
    h_new = (a_t * h_prev).view(x_t.shape[0], b_t.shape[0]) + torch.outer(x_t, b_t )

    # Ignore skip connection for now
    return h_new @ c_t
