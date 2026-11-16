# pyright: reportMissingImports=false
import modal

MAMBA_SSM = (
    "git+https://github.com/state-spaces/mamba@e9594ce1c732d97440f0332fdc43170a2294dbfa"
)
CHECKPOINT = "state-spaces/mamba2-130m"

image = (
    modal.Image.debian_slim(python_version="3.12")
    .apt_install("git", "build-essential")
    .pip_install("torch==2.15.0", "setuptools", "wheel", "packaging", "ninja")
    .run_commands(
        f"pip install --no-build-isolation {MAMBA_SSM}",
        "pip uninstall -y tilelang",
    )
    .add_local_python_source("megakernel_mamba")
)
app = modal.App("mamba-oracle", image=image)


@app.function(gpu="B200", timeout=900)
def compare(prompt: str, new_tokens: int) -> None:
    """Greedy-decodes with the reference, then replays the tokens through mamba_ssm.

    Args:
        prompt: Text to start from.
        new_tokens: How many tokens the reference generates after the prompt.
    """
    import torch
    from mamba_ssm import MambaLMHeadModel
    from mamba_ssm.utils.generation import InferenceParams
    from mamba_ssm.utils.hf import load_state_dict_hf
    from transformers import AutoTokenizer

    from megakernel_mamba.reference import mamba_from_state_dict

    with torch.inference_mode():
        official = MambaLMHeadModel.from_pretrained(CHECKPOINT, device="cuda").eval()
        for layer in official.backbone.layers:
            layer.mixer.use_mem_eff_path = False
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
            if t + 1 == len(ids):
                ids.append(int((out @ head.T).argmax()))
        ours_out = torch.cat(outs)
        fed = torch.tensor([ids[:n_fed]], device="cuda")

        full = official.backbone(fed)[0]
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

        def report(name: str, a: torch.Tensor, b: torch.Tensor) -> None:
            diff = (a - b).abs()
            same = ((a @ head.T).argmax(-1) == (b @ head.T).argmax(-1)).sum()
            print(f"{name}")
            print(f"\tmax abs diff  {diff.max():.3e}")
            print(f"\tmean abs diff {diff.mean():.3e}")
            print(f"\tsame next-token choice at {same}/{n_fed} positions")

        print(f"device: {torch.cuda.get_device_name(0)}, torch {torch.__version__}")
        print(f"model: {CHECKPOINT}, {n_blocks} blocks, d_model {ours_out.shape[1]}")
        dtypes = sorted({str(w.dtype) for w in stored.values()})
        n_prompt = n_fed - new_tokens
        scale = full.abs()
        print(f"checkpoint dtypes on disk: {dtypes}")
        print(f"tokens fed: {n_fed} ({n_prompt} prompt, {new_tokens} generated)")
        print(f"output scale: max abs {scale.max():.3e}, mean abs {scale.mean():.3e}")
        print()
        print(f"reference greedy decode:\n{tokenizer.decode(ids)}")
        print()
        report("reference vs mamba_ssm full-sequence forward", ours_out, full)
        report("reference vs mamba_ssm step", ours_out, stepped)
        report("mamba_ssm step vs mamba_ssm full-sequence forward", stepped, full)


@app.local_entrypoint()
def main(prompt: str = "The capital of France is", new_tokens: int = 20) -> None:
    compare.remote(prompt, new_tokens)
