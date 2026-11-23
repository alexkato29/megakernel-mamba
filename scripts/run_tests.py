from pathlib import Path

import modal

REPO = Path(__file__).parent.parent
MAMBA_SSM = (
    "git+https://github.com/state-spaces/mamba@e9594ce1c732d97440f0332fdc43170a2294dbfa"
)

image = (
    modal.Image.from_registry("nvidia/cuda:13.2.1-devel-ubuntu24.04", add_python="3.12")
    .apt_install("git")
    .pip_install("torch==2.15.0", "setuptools", "ninja", "pytest")
    .run_commands(
        f"pip install --no-build-isolation {MAMBA_SSM}",
        "pip uninstall -y tilelang",
    )
    .add_local_dir(REPO / "megakernel_mamba", remote_path="/root/megakernel_mamba")
    .add_local_dir(REPO / "tests", remote_path="/root/tests")
)
app = modal.App("mamba-tests", image=image)


@app.function(gpu="B200", timeout=1800)
def run_pytest(args: list[str]) -> None:
    """Runs pytest on a B200 with the package and tests mounted.

    Args:
        args: Arguments for pytest.
    """
    import subprocess

    subprocess.run(["python", "-m", "pytest", *args], cwd="/root", check=True)


@app.local_entrypoint()
def main(args: str = "-q tests", skip_checkpoint: bool = False) -> None:
    """Runs the tests on Modal.

    Args:
        args: Arguments for pytest, space separated.
        skip_checkpoint: Leaves out any tests that download mamba weight checkpoints.
    """
    skip = ["-k", "not checkpoint"] if skip_checkpoint else []
    run_pytest.remote([*args.split(), *skip])
