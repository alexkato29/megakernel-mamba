from pathlib import Path

import modal

REPO = Path(__file__).parent.parent
MAMBA_SSM = (
    "git+https://github.com/state-spaces/mamba@e9594ce1c732d97440f0332fdc43170a2294dbfa"
)
CHECKPOINT = "state-spaces/mamba2-130m"

image = (
    modal.Image.from_registry("nvidia/cuda:13.2.1-devel-ubuntu24.04", add_python="3.12")
    .apt_install("git")
    .pip_install("torch==2.15.0", "setuptools", "ninja")
    .run_commands(
        f"pip install --no-build-isolation {MAMBA_SSM}",
        "pip uninstall -y tilelang",
    )
    .add_local_dir(REPO / "megakernel_mamba", remote_path="/root/megakernel_mamba")
)
app = modal.App("mamba-oracle", image=image)


@app.function(gpu="B200", timeout=900)
def compare(prompt: str, new_tokens: int) -> None:
    """Compares the reference and the CUDA model against mamba_ssm on one decode.

    Greedy-decodes with the reference, replays the same tokens through mamba_ssm
    and the CUDA model, and prints the differences.

    Args:
        prompt: Text to start from.
        new_tokens: How many tokens the reference generates after the prompt.
    """
    # The four ignored imports are installed only in the Modal image.
    import torch
    from mamba_ssm import MambaLMHeadModel  # pyright: ignore[reportMissingImports]
    from mamba_ssm.utils.generation import InferenceParams  # pyright: ignore[reportMissingImports]
    from mamba_ssm.utils.hf import load_state_dict_hf  # pyright: ignore[reportMissingImports]
    from transformers import AutoTokenizer  # pyright: ignore[reportMissingImports]

    from megakernel_mamba.cuda import mamba
    from megakernel_mamba.reference import mamba_from_state_dict

    with torch.inference_mode():
        official = MambaLMHeadModel.from_pretrained(CHECKPOINT, device="cuda").eval()
        stored = load_state_dict_hf(CHECKPOINT, device="cuda")
        state_dict = {name: weight.float() for name, weight in stored.items()}
        ours = mamba_from_state_dict(state_dict)
        embedding = state_dict["backbone.embedding.weight"]
        head = state_dict["lm_head.weight"]
        tokenizer = AutoTokenizer.from_pretrained("EleutherAI/gpt-neox-20b")

        n_blocks = len(ours.blocks)
        conv_dim = state_dict["backbone.layers.0.mixer.conv1d.weight"].shape[0]
        d_inner = state_dict["backbone.layers.0.mixer.out_proj.weight"].shape[1]
        history = torch.zeros(n_blocks, 1, conv_dim, 3, device="cuda")
        h = torch.zeros(n_blocks, 1, d_inner, (conv_dim - d_inner) // 2, device="cuda")

        ids = tokenizer(prompt).input_ids
        n_fed = len(ids) + new_tokens
        outs = []
        for t in range(n_fed):
            out, history, h = ours(embedding[ids[t]][None], history, h)
            outs.append(out)
            if t + 1 == len(ids) and len(ids) < n_fed:
                ids.append(int((out @ head.T).argmax()))
        ours_out = torch.cat(outs)
        fed = torch.tensor([ids], device="cuda")

        params = InferenceParams(
            max_seqlen=n_fed,
            max_batch_size=1,
            seqlen_offset=1,
            key_value_memory_dict=official.allocate_inference_cache(1, n_fed),
        )
        stepped = torch.cat(
            [
                official.backbone(fed[:, t : t + 1], inference_params=params)[0]
                for t in range(n_fed)
            ]
        )

        cuda_model = mamba(ours)
        cuda_history = torch.zeros(n_blocks, conv_dim, 3, device="cuda")
        cuda_h = torch.zeros(h.shape[0], h.shape[2], h.shape[3], device="cuda")
        cuda_out = torch.empty_like(ours_out)
        for t in range(n_fed):
            cuda_model.forward(embedding[ids[t]], cuda_history, cuda_h, cuda_out[t])

        def report(name: str, a: torch.Tensor, b: torch.Tensor) -> None:
            diff = (a - b).abs()
            same = ((a @ head.T).argmax(-1) == (b @ head.T).argmax(-1)).sum()
            print(f"{name}")
            print(f"\tmax abs diff  {diff.max():.3e}")
            print(f"\tmean abs diff {diff.mean():.3e}")
            print(f"\tsame next-token choice at {same}/{n_fed} positions")

        print(f"device: {torch.cuda.get_device_name(0)}, torch {torch.__version__}")
        print(f"model: {CHECKPOINT}, {n_blocks} blocks, d_model {ours_out.shape[1]}")
        n_prompt = n_fed - new_tokens
        scale = stepped.abs()
        print(f"tokens fed: {n_fed} ({n_prompt} prompt, {new_tokens} generated)")
        print(f"output scale: max abs {scale.max():.3e}, mean abs {scale.mean():.3e}\n")
        print(f"reference greedy decode:\n{tokenizer.decode(ids)}\n")
        report("reference vs mamba_ssm step", ours_out, stepped)
        report("cuda vs reference", cuda_out, ours_out)
        report("cuda vs mamba_ssm step", cuda_out, stepped)


@app.local_entrypoint()
def main(prompt: str = "The capital of France is", new_tokens: int = 20) -> None:
    compare.remote(prompt, new_tokens)
