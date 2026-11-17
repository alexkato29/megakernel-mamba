from pathlib import Path

import modal

image = modal.Image.from_registry(
    "nvidia/cuda:12.8.1-devel-ubuntu24.04", add_python="3.12"
)
app = modal.App("mamba-cuda", image=image)


@app.function(gpu="B200", timeout=600)
def build_and_run(source: str) -> None:
    """Compiles CUDA C++ for the B200 and runs it, streaming its output.

    Args:
        source: Contents of one .cu file with a main().
    """
    import subprocess

    Path("/tmp/main.cu").write_text(source)
    build = ["nvcc", "-O3", "-arch=sm_100", "-o", "/tmp/main", "/tmp/main.cu"]
    subprocess.run(build, check=True)
    subprocess.run(["/tmp/main"], check=True)


@app.local_entrypoint()
def main(source: str) -> None:
    build_and_run.remote(Path(source).read_text())
