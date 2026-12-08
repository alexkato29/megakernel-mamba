import sys
from datetime import datetime
from pathlib import Path
from time import perf_counter_ns

import modal

REPO = Path(__file__).parent.parent

image = (
    modal.Image.from_registry("nvidia/cuda:13.2.1-devel-ubuntu24.04", add_python="3.12")
    .apt_install("nsight-systems-2025.6.3", "cuda-nsight-compute-13-2")
    .pip_install("torch==2.15.0", "ninja")
    .add_local_dir(REPO / "megakernel_mamba", remote_path="/root/megakernel_mamba")
)
app = modal.App("mamba-profile", image=image)

KERNELS_PER_TOKEN = 24 * 6 + 1
KERNEL_NAMES = (
    "regex:^(gemv_in|gemv_out|rmsnorm|gated_rmsnorm|conv_step|update_state)_kernel"
)


def run_tokens(tokens: int, warmup: int) -> None:
    """Times decode tokens through the CUDA model and prints the spread.

    A sample runs from the call with the input on the host to the 768 output
    floats held on the host. Uses random weights at mamba2-130m sizes. Only the
    timed tokens sit between the CUDA profiler start and stop calls.

    Args:
        tokens: How many timed tokens.
        warmup: How many untimed tokens run first.
    """

    import torch

    from megakernel_mamba.cuda import extension

    # mamba2-130m's shapes, so timings match the real model without downloading it
    layers, d_model, d_inner, d_state, heads = 24, 768, 1536, 128, 24
    d_xbc = d_inner + 2 * d_state

    def rand(*shape: int) -> torch.Tensor:
        return torch.randn(*shape, device="cuda") * 0.02

    model = extension().Mamba(
        input_norm=rand(layers, d_model),
        W_in=rand(layers, d_inner + d_xbc + heads, d_model),
        W_conv=rand(layers, d_xbc, 4),
        conv_biases=rand(layers, d_xbc),
        a=-torch.rand(layers, heads, device="cuda"),
        dt_bias=rand(layers, heads),
        d=rand(layers, heads),
        rms_weight=rand(layers, d_inner),
        W_out=rand(layers, d_model, d_inner),
        final_norm_weight=rand(d_model),
    )
    hist = torch.zeros(layers, d_xbc, 3, device="cuda")
    h = torch.zeros(layers, d_inner, d_state, device="cuda")
    out = torch.empty(d_model, device="cuda")
    inputs = torch.randn(warmup + tokens, d_model)

    def step(t: int) -> int:
        start = perf_counter_ns()
        model.forward(inputs[t].cuda(), hist, h, out)
        out.cpu()
        return perf_counter_ns() - start

    for t in range(warmup):
        step(t)
    torch.cuda.profiler.start()
    samples = [step(t) for t in range(warmup, warmup + tokens)]
    torch.cuda.profiler.stop()

    us = torch.tensor(samples, dtype=torch.float64) / 1e3
    quantiles = torch.tensor([0.5, 0.99, 0.999], dtype=torch.float64)
    median, p99, p999 = torch.quantile(us, quantiles).tolist()
    print(f"device: {torch.cuda.get_device_name(0)}, {tokens} tokens, {warmup} warmup")
    print("microseconds per token, host in to host out")
    print(f"{'min':>10}{'median':>10}{'p99':>10}{'p99.9':>10}{'max':>10}")
    print(f"{us.min():>10.1f}{median:>10.1f}{p99:>10.1f}{p999:>10.1f}{us.max():>10.1f}")


@app.function(gpu="B200", timeout=1800)
def run(tokens: int, warmup: int, tool: str | None) -> dict[str, bytes]:
    """Runs the timed tokens on a B200, under a profiler if asked.

    Args:
        tokens: How many timed tokens.
        warmup: How many untimed tokens run first.
        tool: "nsys" for a timeline of the timed tokens, "ncu" for counters on
            the kernels of the first timed token, None for neither.

    Returns:
        Report contents keyed by file suffix. Empty without a tool.
    """
    import subprocess

    if not tool:
        run_tokens(tokens, warmup)
        return {}

    from megakernel_mamba.cuda import extension

    extension()
    script = ["python", __file__, str(tokens), str(warmup)]

    if tool == "nsys":
        subprocess.run(
            [
                "nsys",
                "profile",
                "--output=/tmp/cuda",
                "--trace=cuda",
                "--sample=none",
                "--cpuctxsw=none",
                "--capture-range=cudaProfilerApi",
                "--capture-range-end=stop",
                *script,
            ],
            cwd="/root",
            check=True,
        )
        for report in ("cuda_gpu_kern_sum", "cuda_api_sum", "cuda_kern_exec_sum"):
            subprocess.run(
                [
                    "nsys",
                    "stats",
                    f"--report={report}",
                    "--timeunit=usec",
                    "/tmp/cuda.nsys-rep",
                ],
                check=True,
            )
        return {".nsys-rep": Path("/tmp/cuda.nsys-rep").read_bytes()}

    subprocess.run(
        [
            "ncu",
            "--set=full",
            "--clock-control=none",
            f"--kernel-name={KERNEL_NAMES}",
            f"--launch-skip={warmup * KERNELS_PER_TOKEN}",
            f"--launch-count={KERNELS_PER_TOKEN}",
            "--export=/tmp/cuda",
            *script,
        ],
        cwd="/root",
        check=True,
    )
    csv = subprocess.run(
        ["ncu", "--import=/tmp/cuda.ncu-rep", "--page=raw", "--csv"],
        capture_output=True,
        check=True,
    ).stdout
    return {".ncu-rep": Path("/tmp/cuda.ncu-rep").read_bytes(), ".ncu.csv": csv}


@app.local_entrypoint()
def main(
    tokens: int = 5000, warmup: int = 200, nsys: bool = False, ncu: bool = False
) -> None:
    reports = run.remote(tokens, warmup, "nsys" if nsys else "ncu" if ncu else None)
    stamp = f"{datetime.now():%Y%m%d-%H%M%S}"
    for suffix, contents in reports.items():
        out = REPO / "profiles" / f"cuda-{stamp}{suffix}"
        out.parent.mkdir(exist_ok=True)
        out.write_bytes(contents)
        print(f"wrote {out}")


if __name__ == "__main__":
    run_tokens(int(sys.argv[1]), int(sys.argv[2]))
