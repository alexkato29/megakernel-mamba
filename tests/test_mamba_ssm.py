from typing import Protocol, cast

import pytest
import torch

from megakernel_mamba.cuda import mamba, running
from megakernel_mamba.reference import Mamba, mamba_from_state_dict

pytestmark = pytest.mark.skipif(not torch.cuda.is_available(), reason="needs a GPU")

mamba_ssm = pytest.importorskip("mamba_ssm")
generation = pytest.importorskip("mamba_ssm.utils.generation")

RTOL = 1e-4
ATOL = 1e-4

TOKENS = 20
VOCAB = 16
EXPAND = 2

CHECKPOINT = "state-spaces/mamba2-130m"
CHECKPOINT_LAYERS = 24
CHECKPOINT_D_MODEL = 768
CHECKPOINT_D_STATE = 128

SHAPES = pytest.mark.parametrize(
    ("layers", "d_model", "d_state", "headdim"),
    [(2, 20, 8, 5), (3, 128, 16, 1), (2, 132, 12, 264), (24, 768, 128, 64)],
    ids=["small", "one-channel-per-head", "one-head", "real"],
)


class MambaSSM(Protocol):
    """The parts of mamba_ssm's MambaLMHeadModel used here, for the type checker."""

    def backbone(
        self, input_ids: torch.Tensor, inference_params: object
    ) -> torch.Tensor: ...

    def allocate_inference_cache(
        self, batch_size: int, max_seqlen: int
    ) -> dict[int, tuple[torch.Tensor, torch.Tensor]]: ...

    def state_dict(self) -> dict[str, torch.Tensor]: ...


def random_mamba_ssm(
    layers: int, d_model: int, d_state: int, headdim: int, rng: torch.Generator
) -> MambaSSM:
    """Builds a mamba_ssm Mamba-2 model with every weight redrawn from rng.

    Vectors are drawn with unit scale, because mamba_ssm starts its norm
    weights and D at one. Matrices keep the scale mamba_ssm gave them.
    """
    config = mamba_ssm.models.config_mamba.MambaConfig(
        d_model=d_model,
        n_layer=layers,
        vocab_size=VOCAB,
        ssm_cfg={"layer": "Mamba2", "d_state": d_state, "headdim": headdim},
    )
    mamba_ssm_model = mamba_ssm.MambaLMHeadModel(config).eval()
    with torch.no_grad():
        for weight in mamba_ssm_model.parameters():
            scale = 1.0 if weight.ndim == 1 else weight.std()
            weight.copy_(scale * torch.randn(weight.shape, generator=rng))
    return cast(MambaSSM, mamba_ssm_model.cuda())


def random_state(
    layers: int, d_model: int, d_state: int, rng: torch.Generator
) -> tuple[torch.Tensor, torch.Tensor]:
    d_inner = EXPAND * d_model
    hist = torch.randn(layers, d_inner + 2 * d_state, 3, generator=rng).cuda()
    H = torch.randn(layers, d_inner, d_state, generator=rng).cuda()
    return hist, H


def zero_checkpoint_state() -> tuple[torch.Tensor, torch.Tensor]:
    d_inner = EXPAND * CHECKPOINT_D_MODEL
    conv_dim = d_inner + 2 * CHECKPOINT_D_STATE
    hist = torch.zeros(CHECKPOINT_LAYERS, conv_dim, 3, device="cuda")
    H = torch.zeros(CHECKPOINT_LAYERS, d_inner, CHECKPOINT_D_STATE, device="cuda")
    return hist, H


@pytest.fixture(scope="module")
def checkpoint() -> MambaSSM:
    """Downloads mamba2-130m once and loads it into mamba_ssm on the GPU."""
    mamba_ssm_model = mamba_ssm.MambaLMHeadModel.from_pretrained(
        CHECKPOINT, device="cuda"
    )
    return cast(MambaSSM, mamba_ssm_model.eval())


def mamba_ssm_outputs(
    mamba_ssm_model: MambaSSM, ids: torch.Tensor, hist: torch.Tensor, H: torch.Tensor
) -> torch.Tensor:
    """Steps mamba_ssm over ids from the given state, one output row per token."""
    cache = mamba_ssm_model.allocate_inference_cache(1, len(ids))
    for layer, (conv_state, ssm_state) in cache.items():
        conv_state[0, :, 1:] = hist[layer]
        ssm_state[0] = H[layer].view(ssm_state.shape[1:])
    params = generation.InferenceParams(
        max_seqlen=len(ids),
        max_batch_size=1,
        seqlen_offset=1,
        key_value_memory_dict=cache,
    )
    with torch.inference_mode():
        outs = [
            mamba_ssm_model.backbone(i.view(1, 1), inference_params=params) for i in ids
        ]
    return torch.cat(outs).flatten(0, 1)


def reference_and_embedding(mamba_ssm_model: MambaSSM) -> tuple[Mamba, torch.Tensor]:
    state_dict = mamba_ssm_model.state_dict()
    return mamba_from_state_dict(state_dict), state_dict["backbone.embedding.weight"]


@SHAPES
def test_reference_matches_mamba_ssm_over_tokens(
    layers: int, d_model: int, d_state: int, headdim: int, rng: torch.Generator
) -> None:
    mamba_ssm_model = random_mamba_ssm(layers, d_model, d_state, headdim, rng)
    reference, embedding = reference_and_embedding(mamba_ssm_model)
    hist, H = random_state(layers, d_model, d_state, rng)
    ids = torch.randint(VOCAB, (TOKENS,), generator=rng).cuda()
    expected = mamba_ssm_outputs(mamba_ssm_model, ids, hist, H)
    hist, H = hist[:, None], H[:, None]

    outs = []
    for i in ids:
        out, hist, H = reference(embedding[i][None], hist, H)
        outs.append(out)

    torch.testing.assert_close(torch.cat(outs), expected, rtol=RTOL, atol=ATOL)


@SHAPES
def test_cuda_matches_mamba_ssm_over_tokens(
    layers: int, d_model: int, d_state: int, headdim: int, rng: torch.Generator
) -> None:
    mamba_ssm_model = random_mamba_ssm(layers, d_model, d_state, headdim, rng)
    reference, embedding = reference_and_embedding(mamba_ssm_model)
    model = mamba(reference)
    hist, H = random_state(layers, d_model, d_state, rng)
    ids = torch.randint(VOCAB, (TOKENS,), generator=rng).cuda()
    expected = mamba_ssm_outputs(mamba_ssm_model, ids, hist, H)
    inputs = embedding[ids]
    outs = torch.empty(TOKENS, d_model, device="cuda")

    with running(model, hist, H):
        for u, out in zip(inputs, outs, strict=True):
            model.forward(u, out)

    torch.testing.assert_close(outs, expected, rtol=RTOL, atol=ATOL)


def test_reference_matches_mamba_ssm_on_checkpoint(
    checkpoint: MambaSSM, rng: torch.Generator
) -> None:
    reference, embedding = reference_and_embedding(checkpoint)
    hist, H = zero_checkpoint_state()
    ids = torch.randint(len(embedding), (TOKENS,), generator=rng).cuda()
    expected = mamba_ssm_outputs(checkpoint, ids, hist, H)
    hist, H = hist[:, None], H[:, None]

    outs = []
    for i in ids:
        out, hist, H = reference(embedding[i][None], hist, H)
        outs.append(out)

    torch.testing.assert_close(torch.cat(outs), expected, rtol=RTOL, atol=ATOL)


def test_cuda_matches_mamba_ssm_on_checkpoint(
    checkpoint: MambaSSM, rng: torch.Generator
) -> None:
    reference, embedding = reference_and_embedding(checkpoint)
    model = mamba(reference)
    hist, H = zero_checkpoint_state()
    ids = torch.randint(len(embedding), (TOKENS,), generator=rng).cuda()
    expected = mamba_ssm_outputs(checkpoint, ids, hist, H)
    inputs = embedding[ids]
    outs = torch.empty(TOKENS, CHECKPOINT_D_MODEL, device="cuda")

    with running(model, hist, H):
        for u, out in zip(inputs, outs, strict=True):
            model.forward(u, out)

    torch.testing.assert_close(outs, expected, rtol=RTOL, atol=ATOL)
