from functools import cache
from pathlib import Path
from typing import Any

from torch.utils.cpp_extension import load


@cache
def extension() -> Any:
    cwd = Path(__file__).parent
    return load(
        name="megakernel_mamba_cuda",
        sources=[str(p) for p in (*sorted(cwd.glob("*.cu")), cwd / "bindings.cpp")],
        extra_cuda_cflags=["-O3", "-arch=sm_100"],
        extra_cflags=["-O3"],
    )
