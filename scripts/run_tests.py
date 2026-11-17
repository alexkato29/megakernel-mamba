from pathlib import Path

import modal

REPO = Path(__file__).parent.parent

image = (
    modal.Image.from_registry("nvidia/cuda:13.2.1-devel-ubuntu24.04", add_python="3.12")
    .pip_install("torch==2.15.0", "ninja", "pytest")
    .add_local_dir(REPO / "megakernel_mamba", remote_path="/root/megakernel_mamba")
    .add_local_dir(REPO / "tests", remote_path="/root/tests")
)
app = modal.App("mamba-tests", image=image)


@app.function(gpu="B200", timeout=1800)
def run_pytest(args: str) -> None:
    """Runs pytest on a B200 with the package and tests mounted.

    Args:
        args: Arguments for pytest, space separated.
    """
    import subprocess

    subprocess.run(["python", "-m", "pytest", *args.split()], cwd="/root", check=True)


@app.local_entrypoint()
def main(args: str = "-q tests") -> None:
    run_pytest.remote(args)
