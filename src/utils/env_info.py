"""Runtime environment information: library versions, hardware, CUDA.

Stored in the `metrics.json` of every run, so each metric can be traced to
the software stack that produced it.
"""

import platform
import sys

import torch


def get_environment_info() -> dict:
    """Return the versions of Python and the main libraries, plus CUDA/GPU info.

    Missing libraries or hardware give None, so the function also works on
    machines without a GPU.
    """
    info: dict = {
        "python_version": sys.version.split()[0],
        "platform": platform.platform(),
        "torch_version": torch.__version__,
    }


    from importlib.metadata import PackageNotFoundError
    from importlib.metadata import version as _pkg_version

    for lib_name in ("transformers", "datasets", "seqeval", "accelerate"):
        version: str | None = None
        try:
            module = __import__(lib_name)
            version = getattr(module, "__version__", None)
        except ImportError:
            module = None

        if version is None and module is not None:
            # The module imports but does not expose __version__
            try:
                version = _pkg_version(lib_name)
            except PackageNotFoundError:
                version = None

        info[f"{lib_name}_version"] = version

    if torch.cuda.is_available():
        props = torch.cuda.get_device_properties(0)
        info.update(
            {
                "cuda_available": True,
                "cuda_version": torch.version.cuda,
                "gpu_name": torch.cuda.get_device_name(0),
                "gpu_count": torch.cuda.device_count(),
                "gpu_vram_total_gb": round(props.total_memory / (1024 ** 3), 2),
            }
        )
    else:
        info.update(
            {
                "cuda_available": False,
                "cuda_version": None,
                "gpu_name": None,
                "gpu_count": 0,
                "gpu_vram_total_gb": 0.0,
            }
        )

    return info


def get_gpu_peak_memory_mb() -> float | None:
    """Return the peak allocated VRAM in MB, or None without CUDA.

    Assumes the run called `torch.cuda.reset_peak_memory_stats()` at start;
    otherwise the value includes earlier allocations.
    """
    if not torch.cuda.is_available():
        return None
    peak_bytes = torch.cuda.max_memory_allocated()
    return round(peak_bytes / (1024 ** 2), 1)